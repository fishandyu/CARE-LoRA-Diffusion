"""Runtime PEFT patch used by the SD3 DreamBooth CARE-LoRA experiments.

The official Diffusers SD3 DreamBooth LoRA script creates standard PEFT LoRA
layers. For ``method=lora`` this file leaves PEFT untouched. For
``method=care_lora`` it patches PEFT Linear LoRA modules so their LoRA branch
saves only ``Z = X A^T`` and the data-aware decoder
``M = (Z^T Z + lambda I)^(-1) Z^T X``. The backward pass never materializes
``X_hat = ZM`` and computes:

    dZ = dY B
    grad_B = dY^T Z
    grad_A ~= (Z^T dZ)^T M
    grad_X_lora = dZ A

This module keeps the Diffusers-based experiments independent from any local
PEFT checkout.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


log = logging.getLogger(__name__)

_ORIGINAL_LINEAR_FORWARD = None
_PATCHED_LINEAR_CLASS = None
_TORCH_SOLVE_EX = getattr(torch.linalg, "solve_ex", None)


def _canonical_method(method: str) -> str:
    value = str(method or "lora").strip().lower().replace("-", "_")
    if value in {"lora", "standard_lora"}:
        return "lora"
    if value in {"care", "care_lora", "carelora"}:
        return "care_lora"
    raise ValueError(f"Unsupported LoRA method: {method!r}. Expected 'lora' or 'care_lora'.")


def _amp_off_context(tensor: torch.Tensor):
    if not torch.is_tensor(tensor):
        return contextlib.nullcontext()
    if tensor.is_cuda:
        try:
            return torch.amp.autocast("cuda", enabled=False)
        except Exception:
            return contextlib.nullcontext()
    if tensor.device.type == "mps":
        try:
            return torch.amp.autocast("mps", enabled=False)
        except Exception:
            return contextlib.nullcontext()
    return contextlib.nullcontext()


def _cuda_autocast_enabled() -> bool:
    try:
        return bool(torch.is_autocast_enabled("cuda"))
    except TypeError:
        return bool(torch.is_autocast_enabled())
    except Exception:
        return False


def _solve_m_star(z_f: torch.Tensor, x_f: torch.Tensor, pinv_lambda: float) -> torch.Tensor:
    """Solve ``(Z^T Z + lambda I) M = Z^T X`` in fp32 without explicit inverse."""
    z_f = z_f if z_f.dtype == torch.float32 else z_f.to(torch.float32)
    x_f = x_f if x_f.dtype == torch.float32 else x_f.to(torch.float32)
    r = int(z_f.shape[1])
    h = z_f.transpose(0, 1).matmul(z_f)
    h.diagonal().add_(float(pinv_lambda))
    c = z_f.transpose(0, 1).matmul(x_f)

    try:
        if _TORCH_SOLVE_EX is not None:
            return _TORCH_SOLVE_EX(h, c, check_errors=False)[0]
        return torch.linalg.solve(h, c)
    except Exception:
        pass

    # Rare fallback for rank-deficient or numerically problematic batches.
    trace = torch.trace(h)
    trace_value = float(trace.detach().item()) if torch.isfinite(trace) else 0.0
    base_jitter = max(float(pinv_lambda), 1e-8, 1e-7 * trace_value / max(r, 1))
    jitters = [0.0]
    cur = base_jitter
    for _ in range(12):
        jitters.append(cur)
        cur *= 10.0**0.5

    for jitter in jitters:
        h_try = h.clone()
        if jitter:
            h_try.diagonal().add_(float(jitter))
        try:
            m = torch.linalg.solve(h_try, c)
            if torch.isfinite(m).all():
                return m
        except Exception:
            continue

    try:
        h_try = h.clone()
        h_try.diagonal().add_(float(jitters[-1]))
        m = torch.linalg.pinv(h_try, hermitian=True, rtol=1e-4, atol=1e-6).matmul(c)
        if torch.isfinite(m).all():
            return m
    except Exception:
        pass
    return torch.zeros((r, int(x_f.shape[1])), dtype=torch.float32, device=z_f.device)


class _CareLoraLinearFn(torch.autograd.Function):
    """Custom autograd function for one PEFT LoRA Linear branch."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scaling: float, pinv_lambda: float):
        input_shape = tuple(x.shape)
        x2 = x.reshape(-1, x.shape[-1])
        z = F.linear(x2, A)

        with _amp_off_context(z):
            z_f = z if z.dtype == torch.float32 else z.to(torch.float32)
            x_f = x2 if x2.dtype == torch.float32 else x2.to(torch.float32)
            m_star = _solve_m_star(z_f, x_f, float(pinv_lambda))

        # Saved tensors are only the low-rank activation Z and decoder M*.
        ctx.save_for_backward(z.detach(), m_star.detach())
        ctx.A = A
        ctx.B = B
        ctx.scaling = float(scaling)
        ctx.input_shape = input_shape
        ctx.x_dtype = x.dtype

        y2 = F.linear(z, B)
        return (y2 * float(scaling)).view(*input_shape[:-1], B.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z, m_star = ctx.saved_tensors
        A = ctx.A
        B = ctx.B
        grad_out2 = grad_output.reshape(-1, grad_output.shape[-1]) * ctx.scaling

        # The solve path is fp32; use fp32 for cross-dtype stability, then cast
        # parameter gradients back to the LoRA parameter dtype.
        go = grad_out2 if grad_out2.dtype == torch.float32 else grad_out2.to(torch.float32)
        zf = z if z.dtype == torch.float32 else z.to(torch.float32)
        Af = A if A.dtype == torch.float32 else A.to(torch.float32)
        Bf = B if B.dtype == torch.float32 else B.to(torch.float32)
        Mf = m_star if m_star.dtype == torch.float32 else m_star.to(torch.float32)

        need_grad_x = bool(ctx.needs_input_grad[0])
        need_grad_A = bool(ctx.needs_input_grad[1])
        need_grad_B = bool(ctx.needs_input_grad[2])
        need_grad_z = need_grad_x or need_grad_A

        grad_z = go.matmul(Bf) if need_grad_z else None
        grad_x = None
        if need_grad_x:
            grad_x2 = grad_z.matmul(Af)
            if grad_x2.dtype != ctx.x_dtype:
                grad_x2 = grad_x2.to(ctx.x_dtype)
            grad_x = grad_x2.view(*ctx.input_shape)

        grad_A = None
        if need_grad_A:
            # T = Z^T dZ. In PEFT row-weight layout A is [r, in], so
            # grad_A = T^T M has shape [r, in].
            t_zu = zf.transpose(0, 1).matmul(grad_z)
            grad_A = t_zu.transpose(0, 1).matmul(Mf)
            if grad_A.dtype != A.dtype:
                grad_A = grad_A.to(A.dtype)

        grad_B = None
        if need_grad_B:
            grad_B = go.transpose(0, 1).matmul(zf)
            if grad_B.dtype != B.dtype:
                grad_B = grad_B.to(B.dtype)

        return grad_x, grad_A, grad_B, None, None


def _adapter_method(module: nn.Module, adapter_name: str) -> str:
    methods = getattr(module, "_care_lora_methods", None)
    if isinstance(methods, dict) and adapter_name in methods:
        return _canonical_method(methods[adapter_name])
    return _canonical_method(getattr(module, "_care_lora_method", "lora"))


def _patched_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    method = _canonical_method(getattr(self, "_care_lora_method", "lora"))
    if method != "care_lora":
        return _ORIGINAL_LINEAR_FORWARD(self, x, *args, **kwargs)

    # Keep unsupported PEFT paths on the original implementation. The SD3
    # experiments use one default adapter, no mixed adapter batch, and no DoRA.
    if kwargs.get("adapter_names", None) is not None:
        return _ORIGINAL_LINEAR_FORWARD(self, x, *args, **kwargs)
    if bool(getattr(self, "disable_adapters", False)) or bool(getattr(self, "merged", False)):
        return _ORIGINAL_LINEAR_FORWARD(self, x, *args, **kwargs)

    self._check_forward_args(x, *args, **kwargs)
    result = self.base_layer(x, *args, **kwargs)
    result_dtype = result.dtype

    for active_adapter in self.active_adapters:
        if active_adapter not in self.lora_A.keys():
            continue
        if _adapter_method(self, active_adapter) != "care_lora":
            return _ORIGINAL_LINEAR_FORWARD(self, x, *args, **kwargs)
        if bool(getattr(self, "use_dora", {}).get(active_adapter, False)):
            raise ValueError("CARE-LoRA patch is only implemented for plain LoRA Linear layers, not DoRA.")

        lora_A = self.lora_A[active_adapter]
        lora_B = self.lora_B[active_adapter]
        dropout = self.lora_dropout[active_adapter]
        scaling = float(self.scaling[active_adapter])
        pinv_lambda = float(getattr(self, "_care_lora_pinv_lambda", 1e-6))

        skip_explicit_input_cast = (
            x.is_cuda
            and x.dtype != lora_A.weight.dtype
            and lora_A.weight.dtype == torch.float32
            and _cuda_autocast_enabled()
            and (isinstance(dropout, nn.Identity) or float(getattr(dropout, "p", 1.0)) == 0.0)
        )
        x_cast = x if (x.dtype == lora_A.weight.dtype or skip_explicit_input_cast) else x.to(lora_A.weight.dtype)
        x_drop = dropout(x_cast)
        needs_backward = torch.is_grad_enabled() and (
            x_drop.requires_grad or lora_A.weight.requires_grad or lora_B.weight.requires_grad
        )
        if needs_backward:
            delta = _CareLoraLinearFn.apply(
                x_drop,
                lora_A.weight,
                lora_B.weight,
                scaling,
                pinv_lambda,
            )
        else:
            delta = F.linear(F.linear(x_drop, lora_A.weight), lora_B.weight) * scaling
        result = result + delta

    if result.dtype != result_dtype:
        result = result.to(result_dtype)
    return result


def _iter_lora_linear_modules(model: nn.Module) -> Iterable[tuple[str, nn.Module]]:
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "base_layer"):
            yield name, module


def _dtype_from_name(dtype_name: str) -> Optional[torch.dtype]:
    value = str(dtype_name or "fp32").strip().lower()
    if value in {"none", "keep", "unchanged"}:
        return None
    if value in {"fp32", "float32"}:
        return torch.float32
    if value in {"fp16", "float16"}:
        return torch.float16
    if value in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported LoRA parameter dtype: {dtype_name!r}")


def _cast_lora_parameters(model: nn.Module, dtype_name: str) -> None:
    dtype = _dtype_from_name(dtype_name)
    if dtype is None:
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.is_tensor(param):
                continue
            if ("lora_A" in name) or ("lora_B" in name):
                param.data = param.data.to(dtype=dtype)


def apply_care_lora_to_model(
    model: nn.Module,
    *,
    method: str,
    care_lora_pinv_lambda: float = 1e-6,
    lora_param_dtype: str = "fp32",
) -> Dict[str, int]:
    """Configure a model that already has PEFT LoRA adapters attached."""
    method = _canonical_method(method)
    if method == "care_lora":
        apply_peft_linear_patch()

    _cast_lora_parameters(model, lora_param_dtype)

    num_lora_linear = 0
    num_care_lora = 0
    for _, module in _iter_lora_linear_modules(model):
        adapters = list(module.lora_A.keys()) if hasattr(module.lora_A, "keys") else ["default"]
        module._care_lora_method = method
        module._care_lora_methods = {adapter: method for adapter in adapters}
        module._care_lora_pinv_lambda = float(care_lora_pinv_lambda)
        num_lora_linear += 1
        if method == "care_lora":
            num_care_lora += 1
            for adapter in adapters:
                module.lora_A[adapter].weight.requires_grad_(True)
                module.lora_B[adapter].weight.requires_grad_(True)

    summary = {"lora_linear": num_lora_linear, "care_lora_linear": num_care_lora}
    log.info("[CARE-LoRA] configured method=%s summary=%s", method, summary)
    return summary


def apply_peft_linear_patch() -> None:
    """Patch the PEFT LoRA Linear class once per process."""
    global _ORIGINAL_LINEAR_FORWARD
    global _PATCHED_LINEAR_CLASS
    from peft.tuners.lora.layer import Linear as PeftLoraLinear

    if _PATCHED_LINEAR_CLASS is PeftLoraLinear:
        return
    if _ORIGINAL_LINEAR_FORWARD is None:
        _ORIGINAL_LINEAR_FORWARD = PeftLoraLinear.forward
    PeftLoraLinear.forward = _patched_linear_forward
    _PATCHED_LINEAR_CLASS = PeftLoraLinear
    log.info("[CARE-LoRA] patched peft.tuners.lora.layer.Linear.forward")


def print_trainable_parameters(model: nn.Module, logger: Optional[Any] = None) -> Dict[str, int]:
    trainable = 0
    total = 0
    lora_trainable = 0
    non_lora_trainable = 0
    for name, param in model.named_parameters():
        n = int(param.numel())
        total += n
        if param.requires_grad:
            trainable += n
            if ("lora_A" in name) or ("lora_B" in name):
                lora_trainable += n
            else:
                non_lora_trainable += n
    payload = {
        "trainable": trainable,
        "total": total,
        "lora_trainable": lora_trainable,
        "non_lora_trainable": non_lora_trainable,
    }
    msg = (
        f"[trainable parameters] trainable={trainable:,} / total={total:,} "
        f"({100.0 * trainable / max(total, 1):.6f}%), "
        f"lora_trainable={lora_trainable:,}, non_lora_trainable={non_lora_trainable:,}"
    )
    if logger is not None:
        logger.info(msg)
    else:
        log.info(msg)
    return payload

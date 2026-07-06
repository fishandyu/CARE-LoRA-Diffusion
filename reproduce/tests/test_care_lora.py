#!/usr/bin/env python
"""Toy correctness checks for CARE-LoRA autograd."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from care_lora.diffusers_peft_patch import _CareLoraLinearFn


def _clone_requires_grad(tensor):
    return tensor.detach().clone().requires_grad_(True)


def test_grad_b_and_grad_input_are_exact():
    torch.manual_seed(0)
    x0 = torch.randn(2, 3, 5)
    A0 = torch.randn(3, 5)
    B0 = torch.randn(7, 3)
    dy = torch.randn(2, 3, 7)
    scaling = 0.5

    x = _clone_requires_grad(x0)
    A = _clone_requires_grad(A0)
    B = _clone_requires_grad(B0)
    y = F.linear(F.linear(x, A), B) * scaling
    y.backward(dy)
    exact_x = x.grad.detach().clone()
    exact_b = B.grad.detach().clone()

    x = _clone_requires_grad(x0)
    A = _clone_requires_grad(A0)
    B = _clone_requires_grad(B0)
    y = _CareLoraLinearFn.apply(x, A, B, scaling, 1.0e-6)
    y.backward(dy)

    torch.testing.assert_close(x.grad, exact_x, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(B.grad, exact_b, rtol=1e-5, atol=1e-6)


def test_grad_a_matches_standard_lora_when_rank_is_full():
    torch.manual_seed(1)
    x0 = torch.randn(4, 5)
    # Full rank square A makes X A M reconstruct X up to the small ridge term.
    A0 = torch.eye(5) + 0.01 * torch.randn(5, 5)
    B0 = torch.randn(6, 5)
    dy = torch.randn(4, 6)
    scaling = 1.0

    x = _clone_requires_grad(x0)
    A = _clone_requires_grad(A0)
    B = _clone_requires_grad(B0)
    y = F.linear(F.linear(x, A), B) * scaling
    y.backward(dy)
    exact_a = A.grad.detach().clone()

    x = _clone_requires_grad(x0)
    A = _clone_requires_grad(A0)
    B = _clone_requires_grad(B0)
    y = _CareLoraLinearFn.apply(x, A, B, scaling, 1.0e-8)
    y.backward(dy)

    torch.testing.assert_close(A.grad, exact_a, rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    test_grad_b_and_grad_input_are_exact()
    test_grad_a_matches_standard_lora_when_rank_is_full()
    print("care_lora_toy_tests_ok")

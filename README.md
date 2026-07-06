# CARE-LoRA-Diffusion

This repository contains the Stable Diffusion 3 DreamBooth personalization experiments for CARE-LoRA, Compressed Activation REconstruction for Memory-Efficient LoRA. It compares standard PEFT LoRA with CARE-LoRA on SD3 Medium transformer LoRA adapters.

The training script is based on the official Hugging Face Diffusers SD3 DreamBooth LoRA example and keeps the Diffusers data loading, image preprocessing, flow-matching loss, optimizer, scheduler, Accelerate integration, and LoRA checkpoint format. CARE-LoRA changes only the LoRA Linear branch backward path.

Diffusers source: https://github.com/huggingface/diffusers/tree/main/examples/dreambooth

## Repository Layout

```text
CARE-LoRA-Diffusion/
  README.md
  LICENSE
  environment.yml
  reproduce/
    train_dreambooth_lora_sd3.py
    prepare_dreambooth_subjects.py
    evaluate_sd3_dreambooth.py
    aggregate_sd3_results.py
    care_lora/
      diffusers_peft_patch.py
      dreambooth_utils.py
    dreambooth_subjects/
      subjects.json
      prompts_and_classes.txt
    tests/
      test_care_lora.py
```

Large generated files are intentionally not included. DreamBooth images are downloaded by the preparation script, and training/evaluation outputs are written under `reproduce/outputs/`.

## Method

For a LoRA Linear branch with input activation `X`, LoRA-A weight `A`, LoRA-B weight `B`, and compressed activation `Z = X A^T`, CARE-LoRA stores `Z` and a batch-dependent decoder

```text
M = solve(Z^T Z + lambda I, Z^T X).
```

The backward pass computes

```text
dZ = dY B
grad_B = dY^T Z
grad_A ~= (Z^T dZ)^T M
grad_input_lora = dZ A
```

`grad_B` and the LoRA branch input gradient are exact for the LoRA branch. `grad_A` uses the CARE-LoRA activation reconstruction. The full activation `X` is not saved in the autograd context, and `X_hat = ZM` is not explicitly materialized in backward.

## Environment

The conda environment name is defined in `environment.yml` as `care-lora-diffusion`.

```bash
conda env create -f environment.yml
conda activate care-lora-diffusion
```

If the environment already exists, update it with:

```bash
conda env update -f environment.yml --prune
conda activate care-lora-diffusion
```

The environment pins Python 3.10, PyTorch 2.3.0 CUDA 11.8 wheels, Diffusers 0.34.0, PEFT 0.17.1, Accelerate 0.34.2, and Transformers 4.44.2. If your CUDA driver or platform requires different PyTorch wheels, update only the PyTorch and TorchVision wheel URLs while keeping the Python package versions aligned.

SD3 Medium is a gated Hugging Face model. Accept access for `stabilityai/stable-diffusion-3-medium-diffusers`, then authenticate without storing tokens in the repository:

```bash
hf auth login
```

Optional cache location:

```bash
export HF_HOME=/path/to/huggingface_cache
export HF_HUB_CACHE=/path/to/huggingface_cache/hub
export HF_DATASETS_CACHE=/path/to/huggingface_cache/datasets
```

## Data

Run commands from `reproduce/`. The paper diffusion experiments use the fixed `main` split with 10 DreamBooth subjects:

```text
dog, dog2, cat, backpack, bear_plushie, can, candle, colorful_sneaker, duck_toy, teapot
```

Download and prepare the images from `google/dreambooth`:

```bash
cd reproduce
python prepare_dreambooth_subjects.py --subjects main --output_dir data/dreambooth
```

Available subject selections are `pilot`, `main`, `full`, or a comma-separated list such as `dog,backpack`. The subject definitions are in `dreambooth_subjects/subjects.json`; class tokens and official evaluation prompts are in `dreambooth_subjects/prompts_and_classes.txt`.

## Single Run

Standard LoRA baseline for one subject and seed:

```bash
cd reproduce
python train_dreambooth_lora_sd3.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-3-medium-diffusers \
  --instance_data_dir data/dreambooth/dog \
  --instance_prompt "a photo of sks dog" \
  --output_dir outputs/sd3_dreambooth/lora/dog/seed0 \
  --method lora \
  --rank 8 \
  --lora_alpha 16 \
  --resolution 512 \
  --train_batch_size 4 \
  --gradient_accumulation_steps 1 \
  --max_train_steps 500 \
  --learning_rate 2e-4 \
  --lr_scheduler constant \
  --lr_warmup_steps 0 \
  --mixed_precision fp16 \
  --lora_param_dtype fp32 \
  --seed 0 \
  --skip_final_validation
```

CARE-LoRA for the same subject and seed:

```bash
cd reproduce
python train_dreambooth_lora_sd3.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-3-medium-diffusers \
  --instance_data_dir data/dreambooth/dog \
  --instance_prompt "a photo of sks dog" \
  --output_dir outputs/sd3_dreambooth/care_lora/dog/seed0 \
  --method care_lora \
  --rank 16 \
  --lora_alpha 32 \
  --care_lora_pinv_lambda 1e-6 \
  --resolution 512 \
  --train_batch_size 4 \
  --gradient_accumulation_steps 1 \
  --max_train_steps 500 \
  --learning_rate 2e-4 \
  --lr_scheduler constant \
  --lr_warmup_steps 0 \
  --mixed_precision fp16 \
  --lora_param_dtype fp32 \
  --seed 0 \
  --skip_final_validation
```

The default LoRA target modules are the SD3 attention projection modules used by the script:

```text
attn.add_k_proj, attn.add_q_proj, attn.add_v_proj, attn.to_add_out,
attn.to_k, attn.to_out.0, attn.to_q, attn.to_v
```

## Evaluation

Evaluate a trained adapter with the official DreamBooth prompts and DINO / CLIP-I / CLIP-T metrics:

```bash
cd reproduce
python evaluate_sd3_dreambooth.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-3-medium-diffusers \
  --adapter_dir outputs/sd3_dreambooth/care_lora/dog/seed0 \
  --instance_data_dir data/dreambooth/dog \
  --subject dog \
  --class_token dog \
  --method care_lora \
  --output_dir outputs/sd3_dreambooth/care_lora/dog/seed0/eval \
  --generation_seed 42 \
  --num_images_per_prompt 4 \
  --generation_batch_size 1 \
  --num_inference_steps 28 \
  --guidance_scale 7.0 \
  --torch_dtype fp16 \
  --metrics_jsonl outputs/sd3_dreambooth/eval_metrics.jsonl
```

Evaluate the SD3 Medium base model without any adapter:

```bash
cd reproduce
python evaluate_sd3_dreambooth.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-3-medium-diffusers \
  --instance_data_dir data/dreambooth/dog \
  --subject dog \
  --class_token dog \
  --method base \
  --output_dir outputs/sd3_dreambooth/base/dog/seed0/eval \
  --generation_seed 42 \
  --num_images_per_prompt 4 \
  --generation_batch_size 1 \
  --num_inference_steps 28 \
  --guidance_scale 7.0 \
  --torch_dtype fp16 \
  --metrics_jsonl outputs/sd3_dreambooth/eval_metrics.jsonl
```

## Paper-Scale Reproduction

The diffusion experiment uses:

```text
subjects: main
methods: lora, care_lora
seeds: 0, 21, 42
model: stabilityai/stable-diffusion-3-medium-diffusers
resolution: 512
train_batch_size: 4
gradient_accumulation_steps: 1
max_train_steps: 500
learning_rate: 2e-4
lr_scheduler: constant
mixed_precision: fp16
lora_param_dtype: fp32
prior_preservation: false
train_text_encoder: false
validation_generation_during_training: false
generation_seed: 42
num_images_per_prompt: 4
num_inference_steps: 28
guidance_scale: 7.0
```

Use these shell loops from `reproduce/` to run all methods, subjects, and seeds without storing local machine paths in the repository.

```bash
cd reproduce
python prepare_dreambooth_subjects.py --subjects main --output_dir data/dreambooth

SUBJECTS="dog dog2 cat backpack bear_plushie can candle colorful_sneaker duck_toy teapot"
SEEDS="0 21 42"
MODEL="stabilityai/stable-diffusion-3-medium-diffusers"

for subject in $SUBJECTS; do
  class_token=$(python -c "from care_lora.dreambooth_utils import load_subject_classes; print(load_subject_classes('dreambooth_subjects/prompts_and_classes.txt')['$subject'])")
  for seed in $SEEDS; do
    python train_dreambooth_lora_sd3.py \
      --pretrained_model_name_or_path "$MODEL" \
      --instance_data_dir "data/dreambooth/$subject" \
      --instance_prompt "a photo of sks $class_token" \
      --output_dir "outputs/sd3_dreambooth/lora/$subject/seed$seed" \
      --method lora \
      --rank 8 \
      --lora_alpha 16 \
      --resolution 512 \
      --train_batch_size 4 \
      --gradient_accumulation_steps 1 \
      --max_train_steps 500 \
      --learning_rate 2e-4 \
      --lr_scheduler constant \
      --lr_warmup_steps 0 \
      --mixed_precision fp16 \
      --lora_param_dtype fp32 \
      --seed "$seed" \
      --skip_final_validation

    python train_dreambooth_lora_sd3.py \
      --pretrained_model_name_or_path "$MODEL" \
      --instance_data_dir "data/dreambooth/$subject" \
      --instance_prompt "a photo of sks $class_token" \
      --output_dir "outputs/sd3_dreambooth/care_lora/$subject/seed$seed" \
      --method care_lora \
      --rank 16 \
      --lora_alpha 32 \
      --care_lora_pinv_lambda 1e-6 \
      --resolution 512 \
      --train_batch_size 4 \
      --gradient_accumulation_steps 1 \
      --max_train_steps 500 \
      --learning_rate 2e-4 \
      --lr_scheduler constant \
      --lr_warmup_steps 0 \
      --mixed_precision fp16 \
      --lora_param_dtype fp32 \
      --seed "$seed" \
      --skip_final_validation
  done
done
```

Run evaluation after training:

```bash
cd reproduce
SUBJECTS="dog dog2 cat backpack bear_plushie can candle colorful_sneaker duck_toy teapot"
SEEDS="0 21 42"
MODEL="stabilityai/stable-diffusion-3-medium-diffusers"

for subject in $SUBJECTS; do
  class_token=$(python -c "from care_lora.dreambooth_utils import load_subject_classes; print(load_subject_classes('dreambooth_subjects/prompts_and_classes.txt')['$subject'])")
  for seed in $SEEDS; do
    for method in lora care_lora; do
      python evaluate_sd3_dreambooth.py \
        --pretrained_model_name_or_path "$MODEL" \
        --adapter_dir "outputs/sd3_dreambooth/$method/$subject/seed$seed" \
        --instance_data_dir "data/dreambooth/$subject" \
        --subject "$subject" \
        --class_token "$class_token" \
        --method "$method" \
        --output_dir "outputs/sd3_dreambooth/$method/$subject/seed$seed/eval" \
        --generation_seed 42 \
        --num_images_per_prompt 4 \
        --generation_batch_size 1 \
        --num_inference_steps 28 \
        --guidance_scale 7.0 \
        --torch_dtype fp16 \
        --metrics_jsonl outputs/sd3_dreambooth/eval_metrics.jsonl
    done
  done
done
```

Aggregate results:

```bash
cd reproduce
python aggregate_sd3_results.py \
  --root_dir outputs/sd3_dreambooth \
  --subjects main \
  --methods lora,care_lora \
  --seeds 0,21,42
```

The aggregate files are written to:

```text
outputs/sd3_dreambooth/aggregate_summary.json
outputs/sd3_dreambooth/aggregate_rows.csv
```

## Outputs

Each training run writes:

```text
outputs/sd3_dreambooth/{method}/{subject}/seed{seed}/
  train_metrics.json
  loss.jsonl
  logs/
  pytorch_lora_weights.safetensors or diffusers_lora_weights.safetensors
  eval/
    metrics.json
    images/
```

Training metrics include peak CUDA allocated/reserved memory, total training time, average optimizer-step time, rank, alpha, batch size, and step count. Evaluation metrics include subject-level DINO, CLIP-I, CLIP-T, and per-prompt records.

## Correctness Check

Run the toy autograd checks:

```bash
cd reproduce
python tests/test_care_lora.py
```

The test verifies that CARE-LoRA matches standard LoRA for `grad_B` and the LoRA branch input gradient, and that `grad_A` matches standard LoRA in a full-rank reconstruction setting up to the ridge regularization tolerance.

## Notes

`train_dreambooth_lora_sd3.py` exposes only two public methods: `lora` and `care_lora`. CARE-LoRA is implemented for SD3 transformer LoRA layers in this repository; text encoder LoRA training is intentionally disabled for CARE-LoRA in these experiments so that the comparison focuses on transformer LoRA activation memory.

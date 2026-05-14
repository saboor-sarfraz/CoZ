# Chain-of-Zoom

Chain-of-Zoom is a project for image super-resolution using Stable Diffusion 3 (SD3) and Vision-Language Models (VLM) for generating prompts. It supports recursive multi-scale upscaling to enhance image quality progressively.

Based on the original repository: https://github.com/bryanswkim/Chain-of-Zoom.git

## Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   **Note for GPU users:** If you have an NVIDIA GPU, refer to the original GitHub repository's `requirements.txt` for additional CUDA libraries and dependencies. Ensure you have the appropriate NVIDIA drivers and CUDA toolkit installed.

Configure Hugging Face token:
   To download models automatically from Hugging Face, set up your access token:
   ```bash
   huggingface-cli login
   ```
   Alternatively, set the environment variable:
   ```bash
   export HF_TOKEN=your_token_here
   ```

Download required checkpoints:
   - Place SD3 model checkpoints in the appropriate directories as specified in the scripts.
   - Download VLM LoRA, SR LoRA, and VAE checkpoints as needed.
   - RAM/DAPE checkpoints are only required if using `--prompt_type dape`.

## Usage

### CPU Inference

To run inference on CPU, use the following command:

```bash
python inference_coz_full.py \
  --input_image samples \
  --output_dir inference_results/coz_full \
  --rec_type recursive_multiscale \
  --prompt_type vlm \
  --lora_path ckpt/SR_LoRA/model_20001.pkl \
  --vae_path ckpt/SR_VAE/vae_encoder_20001.pt \
  --vlm_lora_path ckpt/VLM_LoRA/checkpoint-10000 \
  --pretrained_model_name_or_path 'stabilityai/stable-diffusion-3-medium-diffusers' \
  --mixed_precision fp32
```

- `--mixed_precision fp32`: Use FP32 for CPU inference (FP16 is not supported on CPU).
- `--ram_ft_path` and `--ram_path` are not required for `--prompt_type vlm`.
- The script automatically detects CPU if no GPU is available.

### GPU Inference

For GPU inference, ensure CUDA is set up and use:

```bash
python inference_coz_full.py \
  --input_image samples \
  --output_dir inference_results/coz_full \
  --rec_type recursive_multiscale \
  --prompt_type vlm \
  --lora_path ckpt/SR_LoRA/model_20001.pkl \
  --vae_path ckpt/SR_VAE/vae_encoder_20001.pt \
  --vlm_lora_path ckpt/VLM_LoRA/checkpoint-10000 \
  --pretrained_model_name_or_path 'stabilityai/stable-diffusion-3-medium-diffusers' \
  --mixed_precision fp16
```

### One-shot 4x VLM-only Inference

To run a single 4x upscaling step with VLM-only prompts, set `--rec_num 1`, `--rec_type recursive_multiscale`, and `--prompt_type vlm`:

```bash
python inference_coz_full.py \
  --input_image samples/image.png \
  --output_dir inference_results/coz_full_1shot \
  --rec_type recursive_multiscale \
  --rec_num 1 \
  --upscale 4 \
  --prompt_type vlm \
  --lora_path ckpt/SR_LoRA/model_20001.pkl \
  --vae_path ckpt/SR_VAE/vae_encoder_20001.pt \
  --vlm_lora_path ckpt/VLM_LoRA/checkpoint-10000 \
  --pretrained_model_name_or_path 'stabilityai/stable-diffusion-3-medium-diffusers' \
  --mixed_precision fp32
```

If using GPU, replace `--mixed_precision fp32` with `--mixed_precision fp16`.

## Changes Made for CPU Inference

- **Device Handling:** Modified `inference_coz_full.py` to pass the detected device (CPU or GPU) to the `SD3Euler` model initialization. Previously, `SD3Euler()` defaulted to CUDA, causing errors on CPU-only systems.
- **Model Path:** Ensured the `--pretrained_model_name_or_path` argument is used correctly in model loading.
- **Precision Warning:** Added a check to warn and fall back to FP32 if FP16 is requested on CPU.

## Image Processing Details

- **Resizing:** Input images are resized to fit the model's requirements. For example, a 512x512 version of the full image is saved for VLM input to ensure compatibility.
- **Upscaling:** The script performs recursive upscaling (e.g., 4x per recursion) using the specified upscale factor.
- **Color Alignment:** Supports wavelet and AdaIN methods for color correction between scales.

## Requirements

- Python 3.10
- PyTorch
- Transformers
- Diffusers
- Other dependencies listed in `requirements.txt`

## License

This project is licensed under the MIT License. See `LICENSE` for details.

## Acknowledgments

Based on the original Chain-of-Zoom repository: https://github.com/bryanswkim/Chain-of-Zoom.git. Special thanks to the contributors of Stable Diffusion 3, Qwen VLM, and related models.

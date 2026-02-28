# 🚗 XUV700 LoRA ControlNet — Stable Diffusion Fine-Tuning

Fine-tune Stable Diffusion with **LoRA + ControlNet** to generate high-quality, photorealistic images of the **Mahindra XUV 700** from canny edge maps. This project uses a custom dataset of XUV 700 images paired with control images and text prompts to teach the model the car's specific design language.

---

## 📌 Overview

| Property | Detail |
|---|---|
| Base Model | `runwayml/stable-diffusion-v1-5` |
| ControlNet | `lllyasviel/sd-controlnet-canny` |
| Fine-tuning Method | LoRA (Low-Rank Adaptation) via PEFT |
| LoRA Rank | 16 (configurable) |
| Training Resolution | 512×512 |
| Mixed Precision | FP16 |

---

## 🗂️ Project Structure

```
xuv700-lora-controlnet/
│
├── code.py                  # Main training & inference script
├── README.md
│
└── xuv_700_dataset/         # Your local dataset (not included in repo)
    ├── metadata4.jsonl       # Dataset index file
    ├── source/               # Canny edge / control images
    └── target/               # Ground truth car images
```

---

## 🧰 Requirements

**Hardware:** GPU with at least 12 GB VRAM (16 GB+ recommended)

**Install dependencies:**

```bash
pip install diffusers transformers accelerate peft
pip install opencv-python datasets
pip install bitsandbytes   # Memory optimization
pip install xformers       # Optional but recommended
```

---

## 📦 Dataset Format

The dataset uses a `.jsonl` metadata file where each line is a JSON object:

```json
{
  "source": "source/img_001.jpg",
  "target": "target/img_001.jpg",
  "prompt": "XUV 700 car, high quality, detailed, studio lighting"
}
```

Place your dataset at `/content/xuv_700_dataset/` (or update `BASE_PATH` in `code.py`).

---

## 🚀 Training

### 1. Prepare your dataset
Ensure your dataset folder and `metadata4.jsonl` are in place.

### 2. Run training

```bash
python code.py
```

Training runs for **10 epochs** with gradient accumulation (effective batch size = 4). Checkpoints are saved:
- Every **20 steps** → `xuv700_checkpoints/lora_step_N.safetensors`
- End of every **epoch** → `xuv700_checkpoints/lora_epoch_N_final.safetensors`
- **Final model** → `xuv700_lora_final.safetensors`

### Key Hyperparameters (edit in `code.py`)

| Parameter | Default | Notes |
|---|---|---|
| `rank` | 16 | LoRA rank — higher = more expressive but more VRAM |
| `lora_alpha` | 32 | LoRA scaling |
| `lr` | 1e-4 | Learning rate |
| `num_epochs` | 10 | Training epochs |
| `batch_size` | 1 | Keep low for memory |
| `gradient_accumulation_steps` | 4 | Effective batch = 4 |

---

## 🎨 Inference / Testing

After training, run the test function to generate an image from a canny edge input:

```python
from code import test_trained_lora
generated = test_trained_lora()
```

The script:
1. Loads your trained LoRA weights into the base pipeline
2. Converts a test image to a canny edge map
3. Generates a new XUV 700 image using the prompt `"XUV 700 car, high quality, detailed"`
4. Saves the result to `xuv700_generated.jpg`

---

## 🏗️ Architecture

```
Control Image (Canny Edge)
        │
        ▼
   [ ControlNet ]  ──────────────────────┐
        │                                │ residual features
        ▼                                ▼
  Noisy Latent ──► [ UNet + LoRA ] ──► Predicted Noise
        ▲
   Text Prompt (CLIP Encoder)
```

LoRA is applied to the **attention layers** of the UNet (`to_k`, `to_q`, `to_v`, `to_out`) and **projection/feed-forward layers**. The ControlNet and text encoder are kept **frozen** — only LoRA parameters are trained.

---

## 💾 Saving & Loading LoRA

**Save:**
```python
unet_lora = accelerator.unwrap_model(unet)
unet_lora.save_pretrained("path/to/lora")
```

**Load for inference:**
```python
from peft import PeftModel
pipe.unet = PeftModel.from_pretrained(pipe.unet, "path/to/lora")
```

---

## ⚠️ Tips & Troubleshooting

- **Out of memory?** Reduce `batch_size` to 1, lower LoRA `rank` to 8, or enable `pipe.enable_attention_slicing()`
- **Poor results?** Try increasing `num_epochs`, adjusting `lora_alpha`, or adding more diverse training images
- **Canny threshold tuning:** The test script uses `cv2.Canny(img, 100, 200)` — adjust these thresholds for your input images
- **Google Colab users:** Mount your Drive and update checkpoint paths accordingly

---

## 📄 License

This project is for research and educational purposes. The base models (`stable-diffusion-v1-5`, `sd-controlnet-canny`) are subject to their respective licenses from Stability AI and lllyasviel.

---

## 🙌 Acknowledgements

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [PEFT (Parameter-Efficient Fine-Tuning)](https://github.com/huggingface/peft)
- [ControlNet by lllyasviel](https://github.com/lllyasviel/ControlNet)
- [Accelerate by Hugging Face](https://github.com/huggingface/accelerate)

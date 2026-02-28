# STEP 1: Install LoRA Dependencies (Run this first)
!pip install diffusers transformers accelerate peft
!pip install opencv-python datasets
!pip install bitsandbytes  # For memory optimization
!pip install xformers  # Optional but recommended

# STEP 2: Setup and Imports
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers import DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import cv2
import numpy as np
from PIL import Image
import json
import os
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from tqdm.auto import tqdm

# Check GPU memory
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("No GPU available")

# STEP 3: Your Dataset Class (Modified for LoRA)
BASE_PATH = "/content/xuv_700_dataset"

class XUV700Dataset(Dataset):
    def __init__(self, size=512):
        self.data = []
        self.size = size
        
        jsonl_path = os.path.join(BASE_PATH, "metadata4.jsonl")
        
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
            
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                entry = json.loads(line)
                source_path = os.path.join(BASE_PATH, entry['source'])
                target_path = os.path.join(BASE_PATH, entry['target'])
                
                if os.path.exists(source_path) and os.path.exists(target_path):
                    self.data.append(entry)
                else:
                    print(f"⚠️ Skipping missing file: {source_path} or {target_path}")
        
        print(f"✅ Dataset loaded with {len(self.data)} valid samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        source_filename = os.path.join(BASE_PATH, item['source'])
        target_filename = os.path.join(BASE_PATH, item['target'])
        prompt = item['prompt']

        # Load images
        source = cv2.imread(source_filename)
        target = cv2.imread(target_filename)

        if source is None or target is None:
            raise ValueError(f"Image not found: {source_filename} or {target_filename}")

        # Convert BGR to RGB
        source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)

        # Resize images
        source = cv2.resize(source, (self.size, self.size))
        target = cv2.resize(target, (self.size, self.size))

        # Convert to PIL Images
        source_image = Image.fromarray(source)
        target_image = Image.fromarray(target)

        return {
            "control_image": source_image,
            "target_image": target_image,
            "prompt": prompt
        }

# STEP 4: LoRA Training Setup
def setup_lora_training():
    # Initialize accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=4,
        mixed_precision="fp16"
    )
    
    # Load base models
    print("🔄 Loading base models...")
    model_id = "runwayml/stable-diffusion-v1-5"
    controlnet_id = "lllyasviel/sd-controlnet-canny"
    
    # Load ControlNet
    controlnet = ControlNetModel.from_pretrained(
        controlnet_id, 
        torch_dtype=torch.float16
    )
    
    # Load UNet
    unet = UNet2DConditionModel.from_pretrained(
        model_id, 
        subfolder="unet",
        torch_dtype=torch.float16
    )
    
    # Load text encoder and tokenizer
    text_encoder = CLIPTextModel.from_pretrained(
        model_id, 
        subfolder="text_encoder",
        torch_dtype=torch.float16
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        model_id, 
        subfolder="tokenizer"
    )
    
    # Load scheduler
    noise_scheduler = DDPMScheduler.from_pretrained(
        model_id, 
        subfolder="scheduler"
    )
    
    print("✅ Base models loaded!")
    
    return accelerator, unet, controlnet, text_encoder, tokenizer, noise_scheduler

# STEP 5: Apply LoRA to UNet
def apply_lora_to_unet(unet, rank=16):
    """Apply LoRA to UNet model"""
    
    # Define LoRA configuration
    lora_config = LoraConfig(
        r=rank,  # LoRA rank - lower = less parameters, higher = more expressive
        lora_alpha=32,  # LoRA scaling parameter
        target_modules=[
            "to_k", "to_q", "to_v", "to_out.0",  # Attention layers
            "proj_in", "proj_out",  # Projection layers
            "ff.net.0.proj", "ff.net.2"  # Feed-forward layers
        ],
        lora_dropout=0.1,
    )
    
    # Apply LoRA
    unet = get_peft_model(unet, lora_config)
    
    print(f"✅ LoRA applied to UNet")
    print(f"Trainable parameters: {unet.get_nb_trainable_parameters()}")
    
    return unet

# STEP 6: Training Function
def train_lora_controlnet():
    # Setup
    accelerator, unet, controlnet, text_encoder, tokenizer, noise_scheduler = setup_lora_training()
    
    # Apply LoRA to UNet
    unet = apply_lora_to_unet(unet, rank=16)  # Adjust rank as needed
    
    # Freeze ControlNet and text encoder
    controlnet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    
    # Only train LoRA parameters
    unet.train()
    
    # Create dataset and dataloader
    dataset = XUV700Dataset(size=512)
    train_dataloader = DataLoader(
        dataset, 
        batch_size=1,  # Keep small for memory
        shuffle=True, 
        num_workers=0
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=1e-4,  # Higher learning rate for LoRA
        weight_decay=1e-2
    )
    
    # Prepare for training
    unet, optimizer, train_dataloader = accelerator.prepare(
        unet, optimizer, train_dataloader
    )
    
    # Training settings
    num_epochs = 10
    num_train_timesteps = 1000
    
    print(f"🚀 Starting LoRA training...")
    print(f"Dataset size: {len(dataset)}")
    print(f"Batch size: {train_dataloader.batch_size}")
    print(f"Number of epochs: {num_epochs}")
    
    # Training loop
    for epoch in range(num_epochs):
        epoch_loss = 0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            with accelerator.accumulate(unet):
                # Get images and prompts
                control_images = batch["control_image"]
                target_images = batch["target_image"]
                prompts = batch["prompt"]
                
                # Convert PIL to tensor
                control_tensors = []
                target_tensors = []
                
                for ctrl_img, tgt_img in zip(control_images, target_images):
                    # Convert to tensor and normalize
                    ctrl_tensor = torch.from_numpy(np.array(ctrl_img)).float() / 255.0
                    tgt_tensor = torch.from_numpy(np.array(tgt_img)).float() / 255.0
                    
                    # Rearrange dimensions (H, W, C) -> (C, H, W)
                    ctrl_tensor = ctrl_tensor.permute(2, 0, 1)
                    tgt_tensor = tgt_tensor.permute(2, 0, 1)
                    
                    # Normalize to [-1, 1]
                    tgt_tensor = tgt_tensor * 2.0 - 1.0
                    
                    control_tensors.append(ctrl_tensor)
                    target_tensors.append(tgt_tensor)
                
                # Stack tensors
                control_images_tensor = torch.stack(control_tensors).to(accelerator.device)
                target_images_tensor = torch.stack(target_tensors).to(accelerator.device)
                
                # Encode text
                text_inputs = tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                )
                
                with torch.no_grad():
                    text_embeddings = text_encoder(text_inputs.input_ids.to(accelerator.device))[0]
                
                # Sample noise
                noise = torch.randn_like(target_images_tensor)
                batch_size = target_images_tensor.shape[0]
                
                # Sample random timestep
                timesteps = torch.randint(
                    0, num_train_timesteps, (batch_size,), 
                    device=accelerator.device
                ).long()
                
                # Add noise to target images
                noisy_images = noise_scheduler.add_noise(target_images_tensor, noise, timesteps)
                
                # Get ControlNet conditioning
                with torch.no_grad():
                    down_block_res_samples, mid_block_res_sample = controlnet(
                        noisy_images,
                        timesteps,
                        encoder_hidden_states=text_embeddings,
                        controlnet_cond=control_images_tensor,
                        return_dict=False,
                    )
                
                # Predict noise with UNet
                model_pred = unet(
                    noisy_images,
                    timesteps,
                    encoder_hidden_states=text_embeddings,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample
                
                # Calculate loss
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                
                # Backward pass
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()
                
                epoch_loss += loss.item()
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = epoch_loss / len(train_dataloader)
        print(f"Epoch {epoch+1} completed. Average loss: {avg_loss:.4f}")
        
        # Save checkpoint every 20 steps
        for step, batch in enumerate(progress_bar):
            global_step = epoch * len(train_dataloader) + step
            
            # Your training code here...
            
            # Save every 20 steps
            if (global_step + 1) % 20 == 0:
                checkpoint_path = f"/content/drive/MyDrive/xuv700_checkpoints/lora_step_{global_step + 1}.safetensors"
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    unet_lora = accelerator.unwrap_model(unet)
                    unet_lora.save_pretrained(checkpoint_path)
                    print(f"✅ Checkpoint saved at step {global_step + 1}: {checkpoint_path}")
            
            # Also save at end of each epoch for safety
            if step == len(train_dataloader) - 1:
                epoch_path = f"/content/drive/MyDrive/xuv700_checkpoints/lora_epoch_{epoch+1}_final.safetensors"
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    unet_lora = accelerator.unwrap_model(unet)
                    unet_lora.save_pretrained(epoch_path)
                    print(f"✅ Epoch {epoch+1} final checkpoint saved")
    
    # Final save
    final_save_path = "/content/drive/MyDrive/xuv700_lora_final.safetensors"
    accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        unet_lora = accelerator.unwrap_model(unet)
        unet_lora.save_pretrained(final_save_path)
        print(f"✅ Final LoRA model saved: {final_save_path}")
    
    return unet

# STEP 7: Run Training
if __name__ == "__main__":
    trained_unet = train_lora_controlnet()

# STEP 8: Test the trained LoRA model
def test_trained_lora():
    from diffusers import StableDiffusionControlNetPipeline
    from peft import PeftModel
    
    # Load base pipeline
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny")
    base_model_id = "runwayml/stable-diffusion-v1-5"
    
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_model_id,
        controlnet=controlnet,
        torch_dtype=torch.float16
    )
    
    # Load your trained LoRA
    pipe.unet = PeftModel.from_pretrained(
        pipe.unet,
        "/content/drive/MyDrive/xuv700_lora_final.safetensors"
    )
    
    pipe = pipe.to("cuda")
    pipe.enable_memory_efficient_attention()
    
    # Test generation
    test_image_path = "/content/xuv_700_dataset/test_image.jpg"  # Replace with actual path
    test_image = Image.open(test_image_path)
    
    # Generate canny edge
    image_array = np.array(test_image)
    canny_image = cv2.Canny(image_array, 100, 200)
    canny_image = Image.fromarray(canny_image)
    
    # Generate image
    generated_image = pipe(
        "XUV 700 car, high quality, detailed",
        image=canny_image,
        num_inference_steps=20,
        guidance_scale=7.5
    ).images[0]
    
    generated_image.save("/content/drive/MyDrive/xuv700_generated.jpg")
    print("✅ Test generation completed!")
    
    return generated_image
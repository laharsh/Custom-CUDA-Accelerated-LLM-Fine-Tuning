"""
Production Fine-tuning Script
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer, get_linear_schedule_with_warmup
import sys
import os
from tqdm import tqdm
import json

sys.path.append('python')

from lora_transformer import PretrainedLoRAGPT2, LoRALinear
from dataset_utils import TextDataset, collate_fn, get_dataset
from pruning_utils import prune_model


class Config:
    # Model
    model_name = "gpt2"
    
    # LoRA
    lora_rank = 16
    lora_alpha = 32
    target_modules = ["c_attn", "c_proj", "c_fc"]
    
    # Training
    batch_size = 1
    gradient_accumulation_steps = 8
    num_epochs = 2
    learning_rate = 3e-4
    warmup_steps = 100
    max_seq_length = 256
    
    # Dataset
    dataset_name = "wikitext"
    num_examples = 10000
    custom_dataset_path = None
    
    # Custom kernels
    use_custom_kernels = True
    apply_pruning = True
    pruning_sparsity = 0.5
    
    # Output
    output_dir = "./finetuned_gpt2"
    save_steps = 500
    logging_steps = 10


def train_epoch(model, dataloader, optimizer, scheduler, device, config):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for step, (inputs, targets) in enumerate(progress_bar):
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        outputs = model(inputs, labels=targets)
        loss = outputs.loss / config.gradient_accumulation_steps
        loss.backward()
        
        total_loss += loss.item() * config.gradient_accumulation_steps
        
        if (step + 1) % config.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
            if (step + 1) % config.logging_steps == 0:
                avg_loss = total_loss / (step + 1)
                progress_bar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}'
                })
    
    return total_loss / len(dataloader)


def generate_sample(model, tokenizer, prompt, device, max_length=100):
    """Generate text sample"""
    model.eval()
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=max_length,
            num_return_sequences=1,
            temperature=0.8,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    
    return tokenizer.decode(output[0])


def main():
    config = Config()
    
    print("="*70)
    print("Fine-tuning GPT-2 with Custom CUDA Kernels")
    print("="*70)
    print(f"Model:          {config.model_name}")
    print(f"Dataset:        {config.dataset_name}")
    print(f"LoRA rank:      {config.lora_rank}")
    print(f"Custom kernels: {config.use_custom_kernels}")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # [1] Load tokenizer
    print("\n[1/6] Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # [2] Load model with LoRA
    print("\n[2/6] Loading model with LoRA...")
    model = PretrainedLoRAGPT2(
        model_name=config.model_name,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        use_custom_kernels=config.use_custom_kernels
    ).to(device)
    
    model.freeze_base_weights()
    
    # [3] Load dataset
    print(f"\n[3/6] Loading dataset...")
    raw_dataset = get_dataset(
        config.dataset_name,
        config.num_examples,
        config.custom_dataset_path
    )
    
    train_dataset = TextDataset(raw_dataset, tokenizer, config.max_seq_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    # [4] Setup optimizer
    print("\n[4/6] Setting up optimizer...")
    lora_params = model.get_lora_params()
    
    if len(lora_params) == 0:
        raise ValueError("No trainable parameters found!")
    
    print(f"  Training {len(lora_params)} LoRA parameter tensors")
    
    optimizer = torch.optim.AdamW(lora_params, lr=config.learning_rate)
    
    total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps
    )
    
    # [5] Training
    print(f"\n[5/6] Training for {config.num_epochs} epochs...")
    print("="*70)
    
    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        print("-"*70)
        
        avg_loss = train_epoch(model, train_loader, optimizer, scheduler, device, config)
        
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  VRAM Used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # Sample generation
        prompt = "Once upon a time" if config.dataset_name == "wikitext" else "def calculate("
        generated = generate_sample(model, tokenizer, prompt, device)
        print(f"\n  Sample: {generated[:150]}...")
    
    # [6] Apply pruning
    if config.apply_pruning:
        print("\n[6/6] Applying pruning...")
        model.eval()
        prune_model(model.base_model, sparsity=config.pruning_sparsity)
    
    # Save
    print("\n" + "="*70)
    print("Saving model...")
    os.makedirs(config.output_dir, exist_ok=True)
    
    model.save_lora_weights(f"{config.output_dir}/lora_weights.pt")
    tokenizer.save_pretrained(config.output_dir)
    
    with open(f"{config.output_dir}/config.json", 'w') as f:
        json.dump(config.__dict__, f, indent=2)
    
    print(f"✓ Model saved to: {config.output_dir}")
    print("="*70)
    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
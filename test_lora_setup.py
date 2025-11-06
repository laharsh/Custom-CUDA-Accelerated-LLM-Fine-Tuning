import torch
import sys
sys.path.append('python')

from lora_transformer import PretrainedLoRAGPT2, LoRALinear

print("="*70)
print("Testing LoRA Setup")
print("="*70)

# Create model
print("\n[1] Creating model...")
model = PretrainedLoRAGPT2(
    model_name="gpt2",
    lora_rank=8,
    use_custom_kernels=False  # Disable for testing
)

print("\n[2] Checking BEFORE freeze...")
total_before = sum(p.numel() for p in model.parameters())
trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total params:     {total_before:,}")
print(f"  Trainable params: {trainable_before:,}")

# Count LoRA modules
lora_module_count = 0
for module in model.base_model.modules():
    if isinstance(module, LoRALinear):
        lora_module_count += 1
print(f"  LoRA modules found: {lora_module_count}")

# Show a sample LoRA module
print("\n[3] Sample LoRA module (before freeze):")
for name, module in model.base_model.named_modules():
    if isinstance(module, LoRALinear):
        print(f"  Module: {name}")
        print(f"    base_weight: {module.base_weight.shape}, requires_grad={module.base_weight.requires_grad}")
        print(f"    lora_A: {module.lora_A.shape}, requires_grad={module.lora_A.requires_grad}")
        print(f"    lora_B: {module.lora_B.shape}, requires_grad={module.lora_B.requires_grad}")
        print(f"    is_frozen: {module.is_frozen}")
        break

print("\n[4] Freezing base weights...")
model.freeze_base_weights()

print("\n[5] Checking AFTER freeze...")
total_after = sum(p.numel() for p in model.parameters())
trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total params:     {total_after:,}")
print(f"  Trainable params: {trainable_after:,}")

# Show the same LoRA module after freeze
print("\n[6] Sample LoRA module (after freeze):")
for name, module in model.base_model.named_modules():
    if isinstance(module, LoRALinear):
        print(f"  Module: {name}")
        print(f"    base_weight: {module.base_weight.shape}, requires_grad={module.base_weight.requires_grad}")
        print(f"    lora_A: {module.lora_A.shape}, requires_grad={module.lora_A.requires_grad}")
        print(f"    lora_B: {module.lora_B.shape}, requires_grad={module.lora_B.requires_grad}")
        print(f"    is_frozen: {module.is_frozen}")
        break

print("\n[7] Getting LoRA params...")
lora_params = model.get_lora_params()
print(f"  Number of tensors: {len(lora_params)}")
if len(lora_params) > 0:
    print(f"  Total params: {sum(p.numel() for p in lora_params):,}")
    print("\n  First few parameters:")
    for i, p in enumerate(lora_params[:5]):
        print(f"    {i}: shape={p.shape}, requires_grad={p.requires_grad}")
else:
    print("  ❌ NO PARAMETERS COLLECTED!")
    
    print("\n  Listing ALL trainable parameters:")
    for name, param in model.base_model.named_parameters():
        if param.requires_grad:
            print(f"    {name}: {param.shape}")

print("\n" + "="*70)
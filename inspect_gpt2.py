import torch
import sys
sys.path.append('python')

from lora_transformer import PretrainedLoRAGPT2, LoRALinear

model = PretrainedLoRAGPT2(model_name="gpt2", lora_rank=8, use_custom_kernels=False)

print("\n===== MODULE NAMES UNDER transformer =====\n")
for name, module in model.base_model.transformer.named_modules():
    print(name)

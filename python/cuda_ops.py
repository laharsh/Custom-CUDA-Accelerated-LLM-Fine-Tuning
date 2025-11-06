"""
Centralized CUDA operations loader
Load once, import everywhere
"""
import torch
from torch.utils.cpp_extension import load
import os

# Load custom ops ONCE
build_dir = os.path.abspath('./cuda_build')
os.makedirs(build_dir, exist_ok=True)

print("Loading custom CUDA kernels...")
custom_llm_ops = load(
    name='custom_llm_ops_full',
    sources=[
        'csrc/custom_ops.cpp',
        'csrc/quantized_matmul_cuda.cu',
        'csrc/quantized_matmul_backward_cuda.cu',
        'csrc/flash_attention_cuda.cu',
        'csrc/pruning_cuda.cu',
    ],
    extra_cuda_cflags=['-O3', '--use_fast_math', '-arch=sm_61'],
    build_directory=build_dir,
    verbose=False
)
print("✓ Custom CUDA kernels loaded!\n")

# Export for other modules
__all__ = ['custom_llm_ops']
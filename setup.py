from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

setup(
    name='custom_llm_ops',
    ext_modules=[
        CUDAExtension(
            'custom_llm_ops',
            sources=[
                'csrc/custom_ops.cpp',
                'csrc/quantized_matmul_cuda.cu',
                'csrc/quantized_matmul_backward_cuda.cu',  # NEW!
                'csrc/flash_attention_cuda.cu',
                'csrc/pruning_cuda.cu',
            ],
            extra_compile_args={
                'cxx': ['/O2', '/std:c++17'],
                'nvcc': ['-O3', '--use_fast_math', '-arch=sm_61']
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
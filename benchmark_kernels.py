import torch
import custom_llm_ops
import time
from torch.utils.cpp_extension import load
import os

# Load custom ops
build_dir = os.path.abspath('./cuda_build')
os.makedirs(build_dir, exist_ok=True)

custom_llm_ops = load(
    name='custom_llm_ops',
    sources=[
        'csrc/custom_ops.cpp',
        'csrc/quantized_matmul_cuda.cu',
        'csrc/flash_attention_cuda.cu',
        'csrc/pruning_cuda.cu',
    ],
    extra_cuda_cflags=['-O3', '--use_fast_math', '-arch=sm_61'],  # Fixed!
    build_directory=build_dir,
    verbose=False
)

def benchmark_matmul(size=512, iterations=100):
    """Compare PyTorch FP32 vs Custom INT8"""
    print(f"\n=== Benchmarking MatMul ({size}x{size}) ===")
    
    # PyTorch FP32 baseline
    A_fp32 = torch.randn(size, size, device='cuda')
    B_fp32 = torch.randn(size, size, device='cuda')
    
    # Warmup
    for _ in range(10):
        _ = torch.matmul(A_fp32, B_fp32)
    
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iterations):
        C_fp32 = torch.matmul(A_fp32, B_fp32)
    torch.cuda.synchronize()
    pytorch_time = (time.time() - start) / iterations
    
    # Custom INT8 kernel
    A_int8 = (A_fp32 * 100).clamp(-128, 127).to(torch.int8)
    B_int8 = (B_fp32 * 100).clamp(-128, 127).to(torch.int8)
    scale_A = torch.ones(size, device='cuda') * 0.01
    scale_B = torch.ones(size, device='cuda') * 0.01
    
    # Warmup
    for _ in range(10):
        _ = custom_llm_ops.quantized_matmul(A_int8, B_int8, scale_A, scale_B)
    
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iterations):
        C_int8 = custom_llm_ops.quantized_matmul(A_int8, B_int8, scale_A, scale_B)
    torch.cuda.synchronize()
    custom_time = (time.time() - start) / iterations
    
    # Results
    print(f"PyTorch FP32:  {pytorch_time*1000:.3f} ms")
    print(f"Custom INT8:   {custom_time*1000:.3f} ms")
    print(f"Speedup:       {pytorch_time/custom_time:.2f}x")
    print(f"Memory saved:  {(1 - 8/32)*100:.0f}% (INT8 vs FP32)")

def benchmark_attention(seq_len=512, head_dim=64, iterations=50):
    """Compare PyTorch attention vs Custom fused attention"""
    print(f"\n=== Benchmarking Attention (seq={seq_len}, dim={head_dim}) ===")
    
    batch = 1
    Q = torch.randn(batch, seq_len, head_dim, device='cuda')
    K = torch.randn(batch, seq_len, head_dim, device='cuda')
    V = torch.randn(batch, seq_len, head_dim, device='cuda')
    
    # PyTorch baseline
    def pytorch_attention(Q, K, V):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (head_dim ** 0.5)
        # Causal mask
        mask = torch.triu(torch.ones(seq_len, seq_len, device='cuda'), diagonal=1).bool()
        scores.masked_fill_(mask, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, V)
    
    # Warmup
    for _ in range(10):
        _ = pytorch_attention(Q, K, V)
    
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iterations):
        O_pytorch = pytorch_attention(Q, K, V)
    torch.cuda.synchronize()
    pytorch_time = (time.time() - start) / iterations
    
    # Custom fused kernel
    for _ in range(10):
        _ = custom_llm_ops.fused_attention(Q, K, V)
    
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iterations):
        O_custom = custom_llm_ops.fused_attention(Q, K, V)
    torch.cuda.synchronize()
    custom_time = (time.time() - start) / iterations
    
    print(f"PyTorch:       {pytorch_time*1000:.3f} ms")
    print(f"Custom Fused:  {custom_time*1000:.3f} ms")
    print(f"Speedup:       {pytorch_time/custom_time:.2f}x")

if __name__ == '__main__':
    print("=" * 50)
    print("MX250 CUDA Kernel Benchmarks")
    print("=" * 50)
    
    # Test different sizes for your 2GB VRAM
    benchmark_matmul(size=256, iterations=100)
    benchmark_matmul(size=512, iterations=100)
    benchmark_matmul(size=1024, iterations=50)
    
    benchmark_attention(seq_len=128, head_dim=64, iterations=50)
    benchmark_attention(seq_len=256, head_dim=64, iterations=50)
    benchmark_attention(seq_len=512, head_dim=64, iterations=20)
    
    print("\n" + "=" * 50)
    print("Benchmarking complete!")
    print("=" * 50)
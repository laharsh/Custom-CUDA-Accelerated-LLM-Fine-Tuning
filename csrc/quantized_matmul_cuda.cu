#include <torch/extension.h>
#include <cuda_runtime.h>

// Declare kernel
__global__ void quantized_matmul_kernel(
    const int8_t* A, const int8_t* B, float* C,
    const float* scale_A, const float* scale_B,
    int M, int K, int N
);

// Include kernel implementation
#include "../kernels/quantized_matmul.cu"

torch::Tensor quantized_matmul_cuda(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor scale_A,
    torch::Tensor scale_B
) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);
    
    auto C = torch::zeros({M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(A.device()));
    
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    
    quantized_matmul_kernel<<<blocks, threads>>>(
        A.data_ptr<int8_t>(),
        B.data_ptr<int8_t>(),
        C.data_ptr<float>(),
        scale_A.data_ptr<float>(),
        scale_B.data_ptr<float>(),
        M, K, N
    );
    
    return C;
}
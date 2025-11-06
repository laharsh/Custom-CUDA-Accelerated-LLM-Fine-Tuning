#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void quantized_matmul_backward_A_kernel(
    const float* grad_output, const int8_t* B, float* grad_A,
    const float* scale_B, int M, int K, int N
);

__global__ void quantized_matmul_backward_B_kernel(
    const int8_t* A, const float* grad_output, float* grad_B,
    const float* scale_A, int M, int K, int N
);

#include "../kernels/quantized_matmul_backward.cu"

std::vector<torch::Tensor> quantized_matmul_backward_cuda(
    torch::Tensor grad_output,  // [M, N]
    torch::Tensor A,            // [M, K]  
    torch::Tensor B,            // [N, K] - weight matrix transposed
    torch::Tensor scale_A,      // [M]
    torch::Tensor scale_B       // [N]
) {
    TORCH_CHECK(grad_output.is_cuda(), "grad_output must be CUDA");
    TORCH_CHECK(A.is_cuda(), "A must be CUDA");
    TORCH_CHECK(B.is_cuda(), "B must be CUDA");
    
    auto M = grad_output.size(0);
    auto N = grad_output.size(1);
    auto K = A.size(1);
    
    // Validate dimensions
    TORCH_CHECK(A.size(0) == M, "A.size(0) must equal M");
    TORCH_CHECK(B.size(0) == N, "B.size(0) must equal N");
    TORCH_CHECK(B.size(1) == K, "B.size(1) must equal K");
    
    // Allocate outputs
    auto grad_A = torch::zeros({M, K}, torch::TensorOptions().dtype(torch::kFloat32).device(A.device()));
    auto grad_B = torch::zeros({N, K}, torch::TensorOptions().dtype(torch::kFloat32).device(B.device()));
    
    dim3 threads(16, 16);
    dim3 blocks_A((K + 15) / 16, (M + 15) / 16);
    dim3 blocks_B((K + 15) / 16, (N + 15) / 16);
    
    // grad_A = grad_output @ B
    // Kernel expects B as [K, N] but we have [N, K], so we pass B transposed
    quantized_matmul_backward_A_kernel<<<blocks_A, threads>>>(
        grad_output.data_ptr<float>(),
        B.data_ptr<int8_t>(),
        grad_A.data_ptr<float>(),
        scale_B.data_ptr<float>(),
        M, K, N
    );
    
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error in backward_A: ", cudaGetErrorString(err));
    
    // grad_B = grad_output.T @ A  
    quantized_matmul_backward_B_kernel<<<blocks_B, threads>>>(
        A.data_ptr<int8_t>(),
        grad_output.data_ptr<float>(),
        grad_B.data_ptr<float>(),
        scale_A.data_ptr<float>(),
        M, K, N
    );
    
    err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error in backward_B: ", cudaGetErrorString(err));
    
    return {grad_A, grad_B};
}
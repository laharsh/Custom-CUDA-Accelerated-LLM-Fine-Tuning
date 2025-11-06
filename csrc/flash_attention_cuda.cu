#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void fused_attention_kernel(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int seq_len, int head_dim
);

#include "../kernels/flash_attention_lite.cu"

torch::Tensor fused_attention_cuda(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V
) {
    TORCH_CHECK(Q.is_cuda(), "Q must be CUDA tensor");
    TORCH_CHECK(K.is_cuda(), "K must be CUDA tensor");
    TORCH_CHECK(V.is_cuda(), "V must be CUDA tensor");
    TORCH_CHECK(Q.dim() == 3, "Q must be 3D [batch, seq, dim]");
    
    auto batch_size = Q.size(0);
    auto seq_len = Q.size(1);
    auto head_dim = Q.size(2);
    
    TORCH_CHECK(K.size(0) == batch_size && K.size(1) == seq_len, "K size mismatch");
    TORCH_CHECK(V.size(0) == batch_size && V.size(1) == seq_len, "V size mismatch");
    
    auto O = torch::zeros_like(Q);
    
    // Launch configuration
    int threads = 256;
    int blocks_x = (seq_len + threads - 1) / threads;
    dim3 blocks(blocks_x, batch_size);
    
    // Shared memory: store attention scores for one query
    size_t shared_mem = seq_len * sizeof(float);
    
    fused_attention_kernel<<<blocks, threads, shared_mem>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        batch_size, seq_len, head_dim
    );
    
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA error in fused_attention: ", cudaGetErrorString(err));
    
    return O;
}
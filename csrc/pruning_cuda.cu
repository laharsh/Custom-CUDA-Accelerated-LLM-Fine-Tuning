#include <torch/extension.h>

__global__ void apply_pruning_mask_kernel(
    float* weights, const uint8_t* mask, int size
);

__global__ void magnitude_prune_kernel(
    float* weights, uint8_t* mask, float threshold, int size
);

#include "../kernels/pruning_ops.cu"

void apply_pruning_mask_cuda(torch::Tensor weights, torch::Tensor mask) {
    int size = weights.numel();
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    
    apply_pruning_mask_kernel<<<blocks, threads>>>(
        weights.data_ptr<float>(),
        mask.data_ptr<uint8_t>(),
        size
    );
}

torch::Tensor magnitude_prune_cuda(torch::Tensor weights, float threshold) {
    int size = weights.numel();
    auto mask = torch::ones_like(weights, torch::kUInt8);
    
    int threads = 256;
    int blocks = (size + threads - 1) / threads;
    
    magnitude_prune_kernel<<<blocks, threads>>>(
        weights.data_ptr<float>(),
        mask.data_ptr<uint8_t>(),
        threshold,
        size
    );
    
    return mask;
}
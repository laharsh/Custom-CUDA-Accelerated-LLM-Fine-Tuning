#include <cuda_runtime.h>

__global__ void apply_pruning_mask_kernel(
    float* __restrict__ weights,
    const uint8_t* __restrict__ mask,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (mask[idx] == 0) {
            weights[idx] = 0.0f;
        }
    }
}

__global__ void magnitude_prune_kernel(
    float* __restrict__ weights,
    uint8_t* __restrict__ mask,
    float threshold,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (fabsf(weights[idx]) < threshold) {
            mask[idx] = 0;
            weights[idx] = 0.0f;
        } else {
            mask[idx] = 1;
        }
    }
}
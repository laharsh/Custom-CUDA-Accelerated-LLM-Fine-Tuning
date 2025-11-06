#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void quantized_matmul_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const float* __restrict__ scale_A,
    const float* __restrict__ scale_B,
    int M, int K, int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < N) {
        int32_t sum = 0;
        for (int k = 0; k < K; k++) {
            sum += (int32_t)A[row * K + k] * (int32_t)B[k * N + col];
        }
        C[row * N + col] = sum * scale_A[row] * scale_B[col];
    }
}
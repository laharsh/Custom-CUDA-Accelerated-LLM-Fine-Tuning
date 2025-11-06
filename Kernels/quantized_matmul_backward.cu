#include <cuda_runtime.h>

// Gradient with respect to A: dL/dA = dL/dC @ B^T
__global__ void quantized_matmul_backward_A_kernel(
    const float* __restrict__ grad_output,  // [M, N]
    const int8_t* __restrict__ B,           // [K, N]
    float* __restrict__ grad_A,             // [M, K]
    const float* __restrict__ scale_B,      // [N]
    int M, int K, int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < M && col < K) {
        float sum = 0.0f;
        
        // dL/dA[i,j] = sum_n( dL/dC[i,n] * B[j,n] * scale_B[n] )
        for (int n = 0; n < N; n++) {
            int grad_idx = row * N + n;
            int b_idx = col * N + n;
            
            // Bounds check
            if (grad_idx < M * N && b_idx < K * N) {
                sum += grad_output[grad_idx] * (float)B[b_idx] * scale_B[n];
            }
        }
        
        grad_A[row * K + col] = sum;
    }
}

// Gradient with respect to B: dL/dB = A^T @ dL/dC
__global__ void quantized_matmul_backward_B_kernel(
    const int8_t* __restrict__ A,           // [M, K]
    const float* __restrict__ grad_output,  // [M, N]
    float* __restrict__ grad_B,             // [K, N]
    const float* __restrict__ scale_A,      // [M]
    int M, int K, int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < K && col < N) {
        float sum = 0.0f;
        
        // dL/dB[j,n] = sum_m( A[m,j] * scale_A[m] * dL/dC[m,n] )
        for (int m = 0; m < M; m++) {
            int a_idx = m * K + row;
            int grad_idx = m * N + col;
            
            // Bounds check
            if (a_idx < M * K && grad_idx < M * N) {
                sum += (float)A[a_idx] * scale_A[m] * grad_output[grad_idx];
            }
        }
        
        grad_B[row * N + col] = sum;
    }
}
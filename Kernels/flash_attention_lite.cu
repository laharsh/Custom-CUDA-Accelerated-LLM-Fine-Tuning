#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size, int seq_len, int head_dim
) {
    int seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_idx = blockIdx.y;
    
    if (seq_idx >= seq_len || batch_idx >= batch_size) return;
    
    float scale = 1.0f / sqrtf((float)head_dim);
    
    // Allocate shared memory for scores
    extern __shared__ float scores[];
    
    // Compute attention scores for this query position
    float max_score = -INFINITY;
    
    // First pass: compute scores and find max (for numerical stability)
    for (int k = 0; k <= seq_idx; k++) {  // Causal mask
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            int q_idx = batch_idx * seq_len * head_dim + seq_idx * head_dim + d;
            int k_idx = batch_idx * seq_len * head_dim + k * head_dim + d;
            score += Q[q_idx] * K[k_idx];
        }
        score *= scale;
        scores[k] = score;
        max_score = fmaxf(max_score, score);
    }
    
    // Second pass: compute softmax
    float sum_exp = 0.0f;
    for (int k = 0; k <= seq_idx; k++) {
        scores[k] = expf(scores[k] - max_score);
        sum_exp += scores[k];
    }
    
    // Normalize
    for (int k = 0; k <= seq_idx; k++) {
        scores[k] /= sum_exp;
    }
    
    // Third pass: compute weighted sum of values
    for (int d = 0; d < head_dim; d++) {
        float output = 0.0f;
        for (int k = 0; k <= seq_idx; k++) {
            int v_idx = batch_idx * seq_len * head_dim + k * head_dim + d;
            output += scores[k] * V[v_idx];
        }
        int o_idx = batch_idx * seq_len * head_dim + seq_idx * head_dim + d;
        O[o_idx] = output;
    }
}
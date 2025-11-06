#include <torch/extension.h>

// Forward declarations
torch::Tensor quantized_matmul_cuda(
    torch::Tensor A, torch::Tensor B,
    torch::Tensor scale_A, torch::Tensor scale_B
);

std::vector<torch::Tensor> quantized_matmul_backward_cuda(
    torch::Tensor grad_output,
    torch::Tensor A, torch::Tensor B,
    torch::Tensor scale_A, torch::Tensor scale_B
);

torch::Tensor fused_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V
);

void apply_pruning_mask_cuda(torch::Tensor weights, torch::Tensor mask);

torch::Tensor magnitude_prune_cuda(torch::Tensor weights, float threshold);

// Python bindings
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantized_matmul", &quantized_matmul_cuda, "INT8 MatMul (CUDA)");
    m.def("quantized_matmul_backward", &quantized_matmul_backward_cuda, "INT8 MatMul Backward (CUDA)");
    m.def("fused_attention", &fused_attention_cuda, "Fused Attention (CUDA)");
    m.def("apply_pruning_mask", &apply_pruning_mask_cuda, "Apply Pruning Mask (CUDA)");
    m.def("magnitude_prune", &magnitude_prune_cuda, "Magnitude Pruning (CUDA)");
}
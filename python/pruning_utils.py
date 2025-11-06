import torch

# Import shared CUDA ops
from cuda_ops import custom_llm_ops

def prune_model(model, sparsity=0.5):
    """
    Apply magnitude-based pruning using custom CUDA kernel
    
    Args:
        model: The model to prune
        sparsity: Fraction of weights to remove (0.5 = remove 50% smallest weights)
    """
    from lora_transformer import LoRALinear
    
    print(f"\n{'='*70}")
    print(f"Applying Magnitude Pruning (Sparsity: {sparsity*100:.0f}%)")
    print(f"{'='*70}")
    
    total_params = 0
    pruned_params = 0
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            weight = module.base_weight.data
            original_nonzero = (weight != 0).sum().item()
            
            # Compute threshold - MUST BE PYTHON FLOAT
            threshold_tensor = weight.abs().quantile(sparsity)
            threshold = float(threshold_tensor.cpu().item())  # Explicit conversion
            
            # USE YOUR PRUNING KERNEL!
            try:
                mask = custom_llm_ops.magnitude_prune(weight, threshold)
                custom_llm_ops.apply_pruning_mask(weight, mask)
                kernel_used = True
            except Exception as e:
                print(f"Warning: Pruning kernel failed for {name}: {e}")
                # Fallback to PyTorch
                mask = (weight.abs() >= threshold).to(torch.uint8)
                weight.data *= mask.float()
                kernel_used = False
            
            # Statistics
            new_nonzero = (weight != 0).sum().item()
            layer_sparsity = 1 - (new_nonzero / weight.numel())
            
            total_params += weight.numel()
            pruned_params += (weight.numel() - new_nonzero)
            
            kernel_status = "✓ CUDA" if kernel_used else "  PyTorch"
            print(f"{kernel_status} | {name:45s} | Sparsity: {layer_sparsity*100:5.1f}% | "
                  f"Pruned: {original_nonzero - new_nonzero:8,} weights")
    
    overall_sparsity = pruned_params / total_params if total_params > 0 else 0
    print(f"\n{'='*70}")
    print(f"Overall Statistics:")
    print(f"  Total parameters:  {total_params:,}")
    print(f"  Pruned parameters: {pruned_params:,}")
    print(f"  Overall sparsity:  {overall_sparsity*100:.2f}%")
    print(f"  Model size reduction: ~{overall_sparsity*100:.0f}%")
    print(f"{'='*70}\n")
    
    return overall_sparsity

def structured_pruning(model, channels_to_prune=0.3):
    """Structured pruning: remove entire output channels"""
    from lora_transformer import LoRALinear
    
    print(f"\n{'='*70}")
    print(f"Applying Structured Pruning ({channels_to_prune*100:.0f}% channels)")
    print(f"{'='*70}")
    
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            weight = module.base_weight.data  # [out_features, in_features]
            
            # Compute L2 norm of each output channel
            channel_norms = weight.norm(dim=1)  # [out_features]
            
            # Find channels to remove
            num_to_prune = int(weight.size(0) * channels_to_prune)
            if num_to_prune == 0:
                continue
                
            _, indices_to_prune = channel_norms.topk(num_to_prune, largest=False)
            
            # Zero out entire channels
            weight[indices_to_prune, :] = 0
            
            sparsity = (weight == 0).float().mean().item()
            print(f"{name:50s} | Channels pruned: {num_to_prune:4d}/{weight.size(0):4d} | "
                  f"Sparsity: {sparsity*100:5.1f}%")
    
    print(f"{'='*70}\n")
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import GPT2LMHeadModel, GPT2Config
from transformers.models.gpt2.modeling_gpt2 import Conv1D

from cuda_ops import custom_llm_ops


class QuantizedMatMulFunction(torch.autograd.Function):
    """Custom autograd with INT8 forward, FP32 backward"""
    
    @staticmethod
    def forward(ctx, x, weight, x_scale, weight_scale):
        # x: [*, in_features]
        # weight: [out_features, in_features]
        
        x_q = (x / x_scale).clamp(-128, 127).to(torch.int8)
        weight_scale_expanded = weight_scale.view(-1, 1)
        weight_q = (weight / weight_scale_expanded).clamp(-128, 127).to(torch.int8)
        
        batch_shape = x.shape[:-1]
        x_flat = x_q.reshape(-1, x.size(-1))
        x_scale_vec = torch.full((x_flat.size(0),), x_scale.item(), device=x.device)
        
        output = custom_llm_ops.quantized_matmul(
            x_flat,
            weight_q.t(),
            x_scale_vec,
            weight_scale
        )
        
        output = output.view(*batch_shape, weight.size(0))
        
        # Save tensors and dimensions
        ctx.save_for_backward(x, weight)
        ctx.batch_shape = batch_shape
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        batch_shape = ctx.batch_shape
        
        # Use PyTorch's backward (reliable)
        grad_output_flat = grad_output.reshape(-1, grad_output.size(-1))
        x_flat = x.reshape(-1, x.size(-1))
        
        grad_x = grad_output_flat @ weight
        grad_weight = grad_output_flat.t() @ x_flat
        
        # Reshape
        grad_x = grad_x.view(*batch_shape, x.size(-1))
        
        return grad_x, grad_weight, None, None

class LoRALinear(nn.Module):
    """LoRA: Frozen quantized base + trainable low-rank adapters"""
    def __init__(self, in_features, out_features, rank=8, alpha=16, use_custom_kernel=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.use_custom_kernel = use_custom_kernel
        
        # Base weights (will be frozen)
        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        
        # LoRA matrices (MUST stay trainable)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        self.bias = nn.Parameter(torch.zeros(out_features))
        
        self.is_frozen = False
    
    def freeze_base(self):
        """Freeze ONLY base weights, keep LoRA trainable"""
        if not self.is_frozen:
            # Freeze base
            self.base_weight.requires_grad = False
            
            # Explicitly ensure LoRA stays trainable
            self.lora_A.requires_grad = True
            self.lora_B.requires_grad = True
            self.bias.requires_grad = True
            
            self.is_frozen = True
    
    def forward(self, x):
        if self.use_custom_kernel and self.is_frozen:
            weight_scale = self.base_weight.abs().max(dim=1)[0] / 127.0 + 1e-8
            x_scale = torch.tensor(x.abs().max().item() / 127.0 + 1e-8, device=x.device)
            base_out = QuantizedMatMulFunction.apply(x, self.base_weight, x_scale, weight_scale)
        else:
            base_out = F.linear(x, self.base_weight, None)
        
        lora_out = (x @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
        return base_out + lora_out + self.bias

class LoRAAttention(nn.Module):
    """Multi-head attention with LoRA + Custom Flash Attention Kernel"""
    def __init__(self, dim, num_heads, lora_rank=8, use_flash_kernel=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_flash_kernel = use_flash_kernel
        
        self.qkv_proj = LoRALinear(dim, 3 * dim, rank=lora_rank)
        self.out_proj = LoRALinear(dim, dim, rank=lora_rank)
        
    def forward(self, x):
        B, T, C = x.shape
        
        # Project to Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)
        
        if self.use_flash_kernel:
            # USE YOUR CUSTOM FLASH ATTENTION KERNEL!
            attn_outputs = []
            for h in range(self.num_heads):
                q_h = q[:, :, h, :].contiguous()
                k_h = k[:, :, h, :].contiguous()
                v_h = v[:, :, h, :].contiguous()
                
                try:
                    out_h = custom_llm_ops.fused_attention(q_h, k_h, v_h)
                    attn_outputs.append(out_h)
                except Exception as e:
                    print(f"Flash attention failed: {e}, falling back to PyTorch")
                    self.use_flash_kernel = False
                    return self._pytorch_attention(q, k, v, B, T, C)
            
            out = torch.stack(attn_outputs, dim=2).view(B, T, C)
        else:
            # Fallback to PyTorch
            out = self._pytorch_attention(q, k, v, B, T, C)
        
        return self.out_proj(out)
    
    def _pytorch_attention(self, q, k, v, B, T, C):
        """Fallback PyTorch attention"""
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))
        
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        
        return out.transpose(1, 2).contiguous().view(B, T, C)


class LoRATransformerBlock(nn.Module):
    """Transformer block with LoRA"""
    def __init__(self, dim, num_heads, lora_rank=8, use_flash_kernel=True):
        super().__init__()
        self.attn = LoRAAttention(dim, num_heads, lora_rank, use_flash_kernel)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        
        self.mlp = nn.Sequential(
            LoRALinear(dim, 4 * dim, rank=lora_rank),
            nn.GELU(),
            LoRALinear(4 * dim, dim, rank=lora_rank)
        )
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
    

class LoRALLM(nn.Module):
    """LLM with LoRA adapters"""
    def __init__(self, vocab_size=50257, dim=256, num_layers=4, num_heads=4, 
                 max_seq_len=512, lora_rank=8, use_flash_kernel=True):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.use_flash_kernel = use_flash_kernel
        
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        
        self.blocks = nn.ModuleList([
            LoRATransformerBlock(dim, num_heads, lora_rank, use_flash_kernel)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight
        
        self.lora_rank = lora_rank
    
    def forward(self, idx):
        B, T = idx.shape
        
        tok_emb = self.token_emb(idx)
        pos_emb = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        
        for block in self.blocks:
            x = block(x)
        
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits
    
    def freeze_base_weights(self):
        """Freeze all base weights"""
        print("Freezing base weights...")
        for module in self.modules():
            if isinstance(module, LoRALinear):
                module.freeze_base()
        
        self.token_emb.weight.requires_grad = False
        self.pos_emb.weight.requires_grad = False
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                for param in module.parameters():
                    param.requires_grad = False
        self.head.weight.requires_grad = False
    
    def get_num_params(self, trainable_only=False):
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
    
    def get_lora_params(self):
        """Get only LoRA parameters"""
        lora_params = []
        for module in self.modules():
            if isinstance(module, LoRALinear):
                lora_params.extend([module.lora_A, module.lora_B, module.bias])
        return lora_params
    

class PretrainedLoRAGPT2(nn.Module):
    def __init__(self, model_name="gpt2", lora_rank=16, lora_alpha=32, 
                 target_modules=None, use_custom_kernels=False):
        super().__init__()
        
        self.base_model = GPT2LMHeadModel.from_pretrained(model_name)
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / lora_rank
        
        self.lora_params = nn.ParameterDict()
        self.lora_layers = {}
        
        count = 0
        for name, module in self.base_model.named_modules():
            if isinstance(module, nn.Linear):
                in_f = module.in_features
                out_f = module.out_features
                
                key = name.replace('.', '_')
                lora_A = nn.Parameter(torch.randn(lora_rank, in_f) * 0.01)
                lora_B = nn.Parameter(torch.zeros(out_f, lora_rank))
                
                self.lora_params[f'A_{key}'] = lora_A
                self.lora_params[f'B_{key}'] = lora_B
                
                self.lora_layers[name] = (lora_A, lora_B)
                
                # Register forward hook
                module.register_forward_hook(self._make_lora_hook(name))
                
                count += 1
        
        print(f"Added LoRA to {count} layers")
    
    def _make_lora_hook(self, layer_name):
        def hook(module, input, output):
            lora_A, lora_B = self.lora_layers[layer_name]
            x = input[0]
            lora_out = (x @ lora_A.t()) @ lora_B.t() * self.scaling
            return output + lora_out
        return hook
    
    def freeze_base_weights(self):
        for param in self.base_model.parameters():
            param.requires_grad = False
        
        trainable = sum(p.numel() for p in self.lora_params.parameters())
        print(f"Trainable LoRA params: {trainable:,}")
    
    def forward(self, input_ids, labels=None, **kwargs):
        return self.base_model(input_ids=input_ids, labels=labels, **kwargs)
    
    def generate(self, *args, **kwargs):
        return self.base_model.generate(*args, **kwargs)
    
    def get_lora_params(self):
        return list(self.lora_params.parameters())
    
    def save_lora_weights(self, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(self.lora_params.state_dict(), path)
    
    def load_lora_weights(self, path):
        self.lora_params.load_state_dict(torch.load(path))
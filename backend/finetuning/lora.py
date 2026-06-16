"""
lora.py

Low-Rank Adaptation (LoRA) from scratch in PyTorch.
"""
import math
import torch
import torch.nn as nn
from typing import List, Dict

class LoRALinear(nn.Module):
    """
    Wraps an existing nn.Linear layer and adds LoRA low-rank updates.
    Formula: output = W_0 * x + (alpha / r) * B * A * x
    """
    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05
    ):
        super().__init__()
        self.base_linear = base_linear
        self.r = r
        self.alpha = alpha
        
        # Freeze the base linear layer
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False
            
        # LoRA weights
        self.lora_A = nn.Parameter(torch.zeros(r, base_linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r))
        self.scaling = alpha / r
        
        # Dropout
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialize A to Kaiming-uniform and B to zero so that the LoRA path starts at zero.
        """
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Standard projection
        base_out = self.base_linear(x)
        
        # 2. LoRA low-rank update path
        # In PyTorch, linear inputs are (batch, seq, in_features).
        # We perform: (x @ A.T) @ B.T
        lora_out = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        
        # 3. Combine with scaling
        return base_out + lora_out * self.scaling

def convert_to_lora(
    model: nn.Module,
    target_modules: List[str] = ["q_proj", "v_proj"],
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05
) -> nn.Module:
    """
    Traverses the model modules recursively and replaces matching nn.Linear layers with LoRALinear layers.
    """
    # Create a list of modules to replace to avoid modifying the tree during iteration
    replacements = []
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if any target module name matches the end of the module's path
            for target in target_modules:
                if name.endswith(target):
                    replacements.append((name, module))
                    break
                    
    # Perform the replacement
    for name, old_linear in replacements:
        # Parse the parent module path
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
            
        attr_name = parts[-1]
        
        # Instantiate LoRALinear wrapper
        new_module = LoRALinear(
            base_linear=old_linear,
            r=r,
            alpha=alpha,
            dropout=dropout
        )
        
        # Replace the module
        setattr(parent, attr_name, new_module)
        
    return model

def mark_only_lora_as_trainable(model: nn.Module):
    """
    Freeze all model parameters EXCEPT for the LoRA adapter parameters.
    """
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Extract only the LoRA weights state dict.
    """
    state_dict = model.state_dict()
    lora_state_dict = {}
    for k, v in state_dict.items():
        if "lora_A" in k or "lora_B" in k:
            lora_state_dict[k] = v
    return lora_state_dict

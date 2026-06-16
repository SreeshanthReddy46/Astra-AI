"""
test_lora.py

Unit tests for LoRA fine-tuning code.
"""
import pytest
import torch
import torch.nn as nn

from finetuning.lora import LoRALinear, convert_to_lora, mark_only_lora_as_trainable, get_lora_state_dict
from transformer.transformer import GPTDecoder

def test_lora_linear_initialization_equivalence():
    batch_size = 2
    in_features = 10
    out_features = 5
    
    base_linear = nn.Linear(in_features, out_features)
    lora_linear = LoRALinear(base_linear, r=4, alpha=8, dropout=0.0)
    
    x = torch.randn(batch_size, in_features)
    
    # Enable eval to disable dropout
    lora_linear.eval()
    
    with torch.no_grad():
        out_base = base_linear(x)
        out_lora = lora_linear(x)
        
    # At initialization, B is initialized to 0, so out_lora should be IDENTICAL to out_base
    assert torch.allclose(out_base, out_lora, atol=1e-6)

def test_model_conversion_and_trainability():
    # Initialize a miniature GPT model
    model = GPTDecoder(
        vocab_size=100,
        d_model=32,
        n_heads=2,
        d_ff=64,
        n_layers=1,
        max_seq_len=16
    )
    
    # Verify it has standard linear layers
    assert isinstance(model.blocks[0].attn.q_proj, nn.Linear)
    assert isinstance(model.blocks[0].attn.v_proj, nn.Linear)
    
    # Convert select attention projections to LoRA
    convert_to_lora(model, target_modules=["q_proj", "v_proj"], r=4, alpha=8)
    
    # Check that they have been wrapped in LoRALinear
    assert isinstance(model.blocks[0].attn.q_proj, LoRALinear)
    assert isinstance(model.blocks[0].attn.v_proj, LoRALinear)
    # k_proj should remain standard nn.Linear
    assert isinstance(model.blocks[0].attn.k_proj, nn.Linear)
    
    # Freeze base and mark only LoRA trainable
    mark_only_lora_as_trainable(model)
    
    # Verify requires_grad status
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert param.requires_grad is True
        else:
            assert param.requires_grad is False
            
    # Forward/Backward pass checks
    x = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))
    
    logits = model(x)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits.view(-1, 100), targets.view(-1))
    loss.backward()
    
    # Verify gradient flow:
    # 1. Base weights in Q-projection should have NO gradient (or requires_grad=False)
    assert model.blocks[0].attn.q_proj.base_linear.weight.grad is None
    
    # 2. LoRA weights should accumulate gradients
    assert model.blocks[0].attn.q_proj.lora_A.grad is not None
    assert model.blocks[0].attn.q_proj.lora_B.grad is not None
    
    # 3. Extracting the LoRA state dict should only contain lora weights
    lora_dict = get_lora_state_dict(model)
    assert len(lora_dict) > 0
    for key in lora_dict.keys():
        assert "lora_A" in key or "lora_B" in key

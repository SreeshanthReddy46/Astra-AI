"""
test_transformer.py

Unit tests for PyTorch Transformer modules.
"""
import pytest
import torch
import torch.nn as nn

from transformer.positional_encoding import PositionalEncoding
from transformer.layers import LayerNorm, FeedForward
from transformer.attention import MultiHeadAttention
from transformer.transformer import GPTDecoder, TransformerBlock

def test_positional_encoding_shape():
    d_model = 64
    max_len = 100
    pe = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=0.0)
    
    # Input tensor shape: (batch_size=2, seq_len=10, d_model=64)
    x = torch.randn(2, 10, d_model)
    out = pe(x)
    
    assert out.shape == x.shape
    # Verify positional values are added
    assert not torch.equal(out, x)

def test_custom_layernorm():
    d_model = 32
    ln = LayerNorm(d_model=d_model, eps=1e-5)
    
    x = torch.randn(4, 12, d_model) * 10.0 + 5.0 # High mean and variance input
    out = ln(x)
    
    assert out.shape == x.shape
    
    # Across the last dimension (d_model), mean should be close to 0 and std close to 1
    mean = out.mean(-1)
    var = out.var(-1, unbiased=False)
    
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-3)

def test_multi_head_attention_shape_and_causal():
    batch_size = 2
    seq_len = 5
    d_model = 64
    n_heads = 4
    
    mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
    
    q = torch.randn(batch_size, seq_len, d_model)
    k = torch.randn(batch_size, seq_len, d_model)
    v = torch.randn(batch_size, seq_len, d_model)
    
    # 1. Test shape
    out = mha(q, k, v, causal=False)
    assert out.shape == (batch_size, seq_len, d_model)
    
    # 2. Test causal mask:
    # If causal=True, changing the token at position 4 should NOT affect the output at position 2.
    mha.eval() # Disable dropout
    with torch.no_grad():
        x = torch.randn(batch_size, seq_len, d_model)
        out1 = mha(x, x, x, causal=True)
        
        # Modify the last token of the input sequence
        x_modified = x.clone()
        x_modified[:, -1, :] += 5.0
        
        out2 = mha(x_modified, x_modified, x_modified, causal=True)
        
        # Outputs for the first 4 tokens should be IDENTICAL
        assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-5)
        # The output for the last token SHOULD be different
        assert not torch.allclose(out1[:, -1, :], out2[:, -1, :], atol=1e-5)

def test_gpt_decoder_forward_and_backward():
    vocab_size = 50
    d_model = 32
    n_heads = 2
    d_ff = 64
    n_layers = 2
    max_seq_len = 16
    
    model = GPTDecoder(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
        dropout=0.0,
        tie_weights=True
    )
    
    # Input batch: (batch_size=2, seq_len=8)
    x = torch.randint(0, vocab_size, (2, 8))
    
    # Forward pass
    logits = model(x)
    assert logits.shape == (2, 8, vocab_size)
    
    # Verify weight tying: lm_head weight should refer to token_embedding weight
    assert model.lm_head.weight.data_ptr() == model.token_embedding.embedding.weight.data_ptr()
    
    # Target batch: (batch_size=2, seq_len=8)
    targets = torch.randint(0, vocab_size, (2, 8))
    
    # Calculate loss: cross-entropy over flat sequence
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits.view(-1, vocab_size), targets.view(-1))
    
    # Backward pass: verify gradients flow to embedding/decoder weights
    loss.backward()
    
    # Check that gradients exist and are not all zero
    assert model.token_embedding.embedding.weight.grad is not None
    assert not torch.equal(model.token_embedding.embedding.weight.grad, torch.zeros_like(model.token_embedding.embedding.weight.grad))
    assert model.blocks[0].attn.q_proj.weight.grad is not None

"""
attention.py

Multi-Head Attention and Scaled Dot-Product Attention implementation.
"""
import math
import torch
import torch.nn as nn
from typing import Optional

class MultiHeadAttention(nn.Module):
    """
    Computes Multi-Head Attention (Self-Attention and Cross-Attention).
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Projections for Query, Key, and Value
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        causal: bool = False
    ) -> torch.Tensor:
        """
        Args:
            q: Queries of shape (batch_size, seq_len_q, d_model)
            k: Keys of shape (batch_size, seq_len_k, d_model)
            v: Values of shape (batch_size, seq_len_v, d_model)
            mask: Optional binary/boolean mask of shape (batch_size, 1, seq_len_q, seq_len_k)
            causal: If True, applies an upper triangular causal mask to prevent attending to future tokens.
        """
        batch_size, seq_len_q, _ = q.shape
        _, seq_len_k, _ = k.shape
        
        # 1. Project inputs to Q, K, V and split into heads
        # Shape: (batch_size, seq_len, n_heads, d_k) -> transpose to (batch_size, n_heads, seq_len, d_k)
        Q = self.q_proj(q).view(batch_size, seq_len_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(k).view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(v).view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)
        
        # 2. Compute Scaled Dot-Product Attention scores: (Q * K^T) / sqrt(d_k)
        # Shape: (batch_size, n_heads, seq_len_q, seq_len_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # 3. Apply causal mask if requested
        if causal:
            # Create a upper triangular matrix with 1s on and above the diagonal
            causal_mask = torch.triu(torch.ones((seq_len_q, seq_len_k), device=q.device), diagonal=1).bool()
            # Set positions above the diagonal to a very large negative value
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(1), -1e9)
            
        # 4. Apply external mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        # 5. Apply Softmax to get attention probabilities
        attn_probs = torch.softmax(scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        
        # 6. Multiply by V to get attention context
        # Shape: (batch_size, n_heads, seq_len_q, d_k)
        context = torch.matmul(attn_probs, V)
        
        # 7. Concatenate heads and project back
        # Shape: (batch_size, seq_len_q, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.d_model)
        
        return self.out_proj(context)

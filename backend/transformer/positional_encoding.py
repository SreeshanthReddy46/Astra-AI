"""
positional_encoding.py

Sinusoidal Positional Encoding implementation.
"""
import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """
    Computes sinusoidal positional encodings and adds them to token embeddings.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create a matrix of shape (max_len, d_model) representing positional encodings
        pe = torch.zeros(max_len, d_model)
        
        # Position indices: column vector of shape (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Division term: 10000^(2i / d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Populate even indices (2i) with sine, odd indices (2i+1) with cosine
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension: shape (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # Register pe as a buffer (saved in state_dict, but not as a trainable parameter)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        # Add positional encoding up to the sequence length of x
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

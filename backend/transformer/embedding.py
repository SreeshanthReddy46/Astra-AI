"""
embedding.py

Custom Token Embedding layer.
"""
import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    """
    Converts token IDs into dense vectors of dimension d_model.
    """
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale embedding weights by sqrt(d_model) as per original Transformer paper
        return self.embedding(x) * (self.d_model ** 0.5)

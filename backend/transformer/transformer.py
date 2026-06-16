"""
transformer.py

Full Transformer Decoder Model (GPT-style Decoder-Only Architecture).
"""
import torch
import torch.nn as nn
from typing import Optional

from .embedding import TokenEmbedding
from .positional_encoding import PositionalEncoding
from .attention import MultiHeadAttention
from .layers import LayerNorm, FeedForward

class TransformerBlock(nn.Module):
    """
    Standard Decoder Transformer Block with Pre-Layer Normalization (Pre-LN).
    Pre-LN is more stable during training compared to Post-LN.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, causal: bool = True) -> torch.Tensor:
        # 1. Multi-Head Attention block with residual connection
        # Pre-LN: Normalize the input before passing to attention
        norm_x = self.ln1(x)
        attn_out = self.attn(q=norm_x, k=norm_x, v=norm_x, mask=mask, causal=causal)
        x = x + attn_out
        
        # 2. Feed-Forward block with residual connection
        # Pre-LN: Normalize before passing to feed-forward
        norm_x = self.ln2(x)
        ff_out = self.ff(norm_x)
        x = x + ff_out
        
        return x

class GPTDecoder(nn.Module):
    """
    GPT-style Decoder-only model.
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_layers: int = 6,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        tie_weights: bool = True
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        
        # 1. Embedding and Positional Encoding layers
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)
        
        # 2. Transformer Decoder blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        # 3. Final normalization layer (required due to Pre-LN architecture)
        self.ln_final = LayerNorm(d_model)
        
        # 4. Language modeling output head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # 5. Optional Weight Tying (Embedding and output head share weights)
        if tie_weights:
            self.lm_head.weight = self.token_embedding.embedding.weight
            
        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # Normal distribution with mean=0, std=0.02 is standard in GPT-2
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input token IDs of shape (batch_size, seq_len)
            mask: Optional attention mask of shape (batch_size, 1, seq_len, seq_len)
        Returns:
            Logits of shape (batch_size, seq_len, vocab_size)
        """
        _, seq_len = x.shape
        assert seq_len <= self.max_seq_len, f"Cannot process sequence of length {seq_len}, max allowed is {self.max_seq_len}"
        
        # Token Embeddings + Positional Encodings
        out = self.token_embedding(x)
        out = self.pos_encoding(out)
        
        # Pass through the stack of Transformer blocks
        # Autoregressive generation uses causal self-attention
        for block in self.blocks:
            out = block(out, mask=mask, causal=True)
            
        # Final normalization
        out = self.ln_final(out)
        
        # Compute vocabulary logits
        logits = self.lm_head(out)
        
        return logits

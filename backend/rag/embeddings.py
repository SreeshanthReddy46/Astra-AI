"""
embeddings.py

Generates vector embeddings using the GPT model's token embedding layer.
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Union

from tokenizer.tokenizer import Tokenizer
from transformer.transformer import GPTDecoder

def get_text_embedding(
    text: str,
    model: nn.Module,
    tokenizer: Tokenizer,
    device: torch.device
) -> np.ndarray:
    """
    Generate a dense vector representation of text by tokenizing it
    and mean-pooling its token embedding vectors from the model.
    """
    # 1. Tokenize text
    token_ids = tokenizer.encode(text)
    
    if not token_ids:
        # Return a zero vector of d_model dimensions
        d_model = model.token_embedding.d_model
        return np.zeros(d_model, dtype=np.float32)
        
    # 2. Convert to tensor
    # If the text is extremely long, crop it to the model's max sequence length
    if len(token_ids) > model.max_seq_len:
        token_ids = token_ids[:model.max_seq_len]
        
    x = torch.tensor([token_ids], dtype=torch.long, device=device)
    
    model.eval()
    with torch.no_grad():
        # Get embeddings: shape (1, seq_len, d_model)
        # We access token_embedding directly to avoid running the full transformer layers,
        # which acts as a fast and simple semantic representation.
        embeddings = model.token_embedding(x)
        
        # Mean pooling along the sequence dimension: shape (d_model,)
        mean_embedding = embeddings[0].mean(dim=0)
        
        # Convert to numpy array on CPU
        vec = mean_embedding.cpu().numpy()
        
    # Normalize the vector to unit length (L2 norm) for cosine similarity
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
        
    return vec

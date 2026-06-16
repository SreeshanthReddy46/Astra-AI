"""
sampler.py

Sampling strategies for autoregressive text generation.
"""
import torch
from typing import Optional

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Scale logits by temperature.
    Low temperature -> more deterministic. High temperature -> more random.
    """
    if temperature <= 0.0:
        # Avoid division by zero; return logits scaled extremely low
        temperature = 1e-5
    return logits / temperature

def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Filter logits to keep only the top K options. Set others to -inf.
    """
    if top_k <= 0:
        return logits
        
    # Ensure top_k is not larger than vocab size
    top_k = min(top_k, logits.size(-1))
    
    # Remove all tokens with a probability less than the last token of the top-k
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(indices_to_remove, float('-inf'))
    
    return logits

def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Filter logits to keep only the tokens that sum up to cumulative probability P (Nucleus sampling).
    """
    if top_p <= 0.0 or top_p >= 1.0:
        return logits
        
    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    
    # Calculate cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # Remove tokens with cumulative probability above the threshold (excluding the first token to avoid empty set)
    sorted_indices_to_remove = cumulative_probs > top_p
    # Shift the indices to the right to keep the first token that crosses the threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    
    # Map back to original logit indices
    indices_to_remove = sorted_indices_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
    
    logits = logits.masked_fill(indices_to_remove, float('-inf'))
    return logits

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0
) -> int:
    """
    Sample a token from a single logits vector of shape (vocab_size,).
    """
    # 1. Greedy Search if temperature is 0
    if temperature == 0.0:
        return torch.argmax(logits).item()
        
    # 2. Scale by temperature
    logits = apply_temperature(logits, temperature)
    
    # 3. Apply Top-K filtering
    if top_k > 0:
        logits = apply_top_k(logits, top_k)
        
    # 4. Apply Top-P filtering
    if top_p > 0.0:
        logits = apply_top_p(logits, top_p)
        
    # 5. Apply Softmax to get probability distribution
    probs = torch.softmax(logits, dim=-1)
    
    # 6. Sample from distribution
    sampled_token = torch.multinomial(probs, num_samples=1)
    
    return sampled_token.item()

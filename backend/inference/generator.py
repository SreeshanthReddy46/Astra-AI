"""
generator.py

Generator class that wraps the model and tokenizer to perform text generation.
"""
import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict, Any

from tokenizer.tokenizer import Tokenizer
from .sampler import sample_next_token

class TextGenerator:
    """
    Generates text using a trained model and tokenizer.
    """
    def __init__(self, model: nn.Module, tokenizer: Tokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        stop_tokens: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Generate text autoregressively using Greedy/Temperature/Top-K/Top-P sampling.
        """
        self.model.eval()
        
        # 1. Resolve stop token IDs
        stop_token_ids = []
        if stop_tokens:
            for st in stop_tokens:
                if st in self.tokenizer.special_tokens:
                    stop_token_ids.append(self.tokenizer.special_tokens[st])
                    
        # Add default endoftext if present
        if "<|endoftext|>" in self.tokenizer.special_tokens:
            stop_token_ids.append(self.tokenizer.special_tokens["<|endoftext|>"])
            
        # 2. Tokenize prompt
        input_ids = self.tokenizer.encode(prompt)
        prompt_len = len(input_ids)
        
        current_ids = list(input_ids)
        generated_tokens = []
        
        for _ in range(max_new_tokens):
            # Crop current sequence if it exceeds the model's max sequence length
            seq_len = len(current_ids)
            if seq_len > self.model.max_seq_len:
                crop_ids = current_ids[-self.model.max_seq_len:]
            else:
                crop_ids = current_ids
                
            # Convert to tensor and add batch dimension
            x = torch.tensor([crop_ids], dtype=torch.long, device=self.device)
            
            # Forward pass: shape (1, seq_len, vocab_size)
            logits = self.model(x)
            
            # Select the logits of the last token: shape (vocab_size,)
            last_logits = logits[0, -1, :]
            
            # Sample next token
            next_token = sample_next_token(
                last_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p
            )
            
            current_ids.append(next_token)
            generated_tokens.append(next_token)
            
            # Check for stop token
            if next_token in stop_token_ids:
                break
                
        # Decode output
        generated_text = self.tokenizer.decode(generated_tokens)
        full_text = prompt + generated_text
        
        return {
            "prompt": prompt,
            "generated_text": generated_text,
            "full_text": full_text,
            "prompt_tokens": input_ids,
            "generated_tokens": generated_tokens,
            "total_tokens": current_ids
        }

    @torch.no_grad()
    def generate_beam(
        self,
        prompt: str,
        beam_width: int = 3,
        max_new_tokens: int = 20,
        stop_tokens: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Generate text using Beam Search.
        """
        self.model.eval()
        
        # 1. Resolve stop token IDs
        stop_token_ids = []
        if stop_tokens:
            for st in stop_tokens:
                if st in self.tokenizer.special_tokens:
                    stop_token_ids.append(self.tokenizer.special_tokens[st])
        if "<|endoftext|>" in self.tokenizer.special_tokens:
            stop_token_ids.append(self.tokenizer.special_tokens["<|endoftext|>"])
            
        # 2. Tokenize prompt
        input_ids = self.tokenizer.encode(prompt)
        
        # A beam is a tuple: (score, token_ids_list, is_finished)
        # score is the sum of log probabilities
        beams = [(0.0, list(input_ids), False)]
        
        for _ in range(max_new_tokens):
            candidates = []
            
            for score, tokens, is_finished in beams:
                if is_finished:
                    candidates.append((score, tokens, True))
                    continue
                    
                # Crop sequence if needed
                seq_len = len(tokens)
                if seq_len > self.model.max_seq_len:
                    crop_ids = tokens[-self.model.max_seq_len:]
                else:
                    crop_ids = tokens
                    
                x = torch.tensor([crop_ids], dtype=torch.long, device=self.device)
                logits = self.model(x)
                last_logits = logits[0, -1, :]
                
                # Apply Log-Softmax to get log probabilities
                log_probs = torch.log_softmax(last_logits, dim=-1)
                
                # Get the top beam_width candidate tokens
                top_log_probs, top_indices = torch.topk(log_probs, beam_width)
                
                for i in range(beam_width):
                    next_token = top_indices[i].item()
                    next_log_prob = top_log_probs[i].item()
                    
                    new_score = score + next_log_prob
                    new_tokens = tokens + [next_token]
                    new_finished = next_token in stop_token_ids
                    
                    candidates.append((new_score, new_tokens, new_finished))
            
            # Sort candidates by score descending and keep the top beam_width
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:beam_width]
            
            # If all beams are finished, stop generating
            if all(is_finished for _, _, is_finished in beams):
                break
                
        # Select the best beam
        best_score, best_tokens, _ = beams[0]
        
        # Remove prompt tokens from output
        generated_tokens = best_tokens[len(input_ids):]
        generated_text = self.tokenizer.decode(generated_tokens)
        full_text = prompt + generated_text
        
        return {
            "prompt": prompt,
            "generated_text": generated_text,
            "full_text": full_text,
            "prompt_tokens": input_ids,
            "generated_tokens": generated_tokens,
            "total_tokens": best_tokens,
            "score": best_score
        }

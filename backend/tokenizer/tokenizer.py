"""
tokenizer.py

Main Tokenizer class that wraps vocab building, encoder, and decoder.
"""
import json
import os
from typing import Dict, List, Tuple

from .vocab_builder import get_stats, merge, build_base_vocab
from . import encoder
from . import decoder

class Tokenizer:
    def __init__(self):
        self.vocab: Dict[int, bytes] = build_base_vocab()
        self.merges: Dict[Tuple[int, int], int] = {}
        self.special_tokens: Dict[str, int] = {}
        
    def add_special_tokens(self, tokens: List[str]):
        """
        Register special tokens. These will be assigned IDs starting after the main vocabulary.
        """
        # Determine the starting ID for special tokens.
        # It must be higher than any ID in the current vocabulary and merges.
        max_vocab_id = max(self.vocab.keys()) if self.vocab else 255
        max_merge_id = max(self.merges.values()) if self.merges else 255
        start_id = max(max_vocab_id, max_merge_id) + 1
        
        for token in tokens:
            if token not in self.special_tokens:
                self.special_tokens[token] = start_id
                start_id += 1

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """
        Train the tokenizer on the given corpus.
        `vocab_size` must be >= 256.
        """
        if vocab_size < 256:
            raise ValueError("Vocabulary size must be at least 256 (for byte-level BPE)")
            
        num_merges = vocab_size - 256
        if num_merges <= 0:
            self.vocab = build_base_vocab()
            self.merges = {}
            return
            
        # Convert text to base bytes
        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)
        
        merges = {}
        vocab = build_base_vocab()
        
        # Iteratively merge the most common pairs
        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break  # Nothing more to merge
                
            # Find the most frequent pair
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i
            
            # Record the merge
            merges[best_pair] = new_id
            
            # Update vocabulary mapping
            # The byte representation of the new token is the concatenation of the parts
            vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
            
            # Apply merge to token IDs
            ids = merge(ids, best_pair, new_id)
            
            if verbose and (i + 1) % max(1, num_merges // 10) == 0:
                print(f"Merge {i+1}/{num_merges}: {best_pair} -> {new_id} (occurs {stats[best_pair]} times)")
                
        self.merges = merges
        self.vocab = vocab

    def encode(self, text: str) -> List[int]:
        """
        Encode text into token IDs.
        """
        return encoder.encode(text, self.merges, self.special_tokens)

    def decode(self, ids: List[int]) -> str:
        """
        Decode token IDs back to a string.
        """
        return decoder.decode(ids, self.vocab, self.special_tokens)

    def save(self, file_path: str):
        """
        Save tokenizer state to a JSON file.
        """
        # We convert the merges keys from Tuple[int, int] to string "id1,id2" for JSON storage
        serializable_merges = {f"{k[0]},{k[1]}": v for k, v in self.merges.items()}
        
        state = {
            "merges": serializable_merges,
            "special_tokens": self.special_tokens
        }
        
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    def load(self, file_path: str):
        """
        Load tokenizer state from a JSON file.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            state = json.load(f)
            
        serializable_merges = state.get("merges", {})
        # Reconstruct merges with Tuple[int, int] keys
        self.merges = {}
        for k, v in serializable_merges.items():
            parts = k.split(",")
            self.merges[(int(parts[0]), int(parts[1]))] = int(v)
            
        self.special_tokens = state.get("special_tokens", {})
        
        # Rebuild vocab from merges
        self.vocab = build_base_vocab()
        
        # Sort merges by their target ID to ensure we build in correct order
        sorted_merges = sorted(self.merges.items(), key=lambda item: item[1])
        for pair, new_id in sorted_merges:
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

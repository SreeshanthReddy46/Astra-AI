"""
vocab_builder.py

Helper functions for training a Byte Pair Encoding (BPE) tokenizer.
"""
from typing import Dict, List, Tuple

def get_stats(ids: List[int]) -> Dict[Tuple[int, int], int]:
    """
    Count occurrences of all adjacent pairs of token IDs.
    """
    stats = {}
    for pair in zip(ids, ids[1:]):
        stats[pair] = stats.get(pair, 0) + 1
    return stats

def merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """
    Replace all occurrences of `pair` in the list of `ids` with the `new_id`.
    """
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def build_base_vocab() -> Dict[int, bytes]:
    """
    Build the base vocabulary containing the 256 byte values.
    """
    vocab = {i: bytes([i]) for i in range(256)}
    return vocab

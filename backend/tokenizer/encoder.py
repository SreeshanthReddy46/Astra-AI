"""
encoder.py

BPE Encoding implementation.
"""
import re
from typing import Dict, List, Tuple

def encode_text_chunk(text_bytes: bytes, merges: Dict[Tuple[int, int], int]) -> List[int]:
    """
    Encode a single raw chunk of bytes to token IDs using the merges.
    """
    if not text_bytes:
        return []
    
    # Start with individual byte values as token IDs
    ids = list(text_bytes)
    
    while len(ids) >= 2:
        # Find the pair in ids that has the lowest merge rank (first merged pair)
        # We want to find the pair with the smallest value in merges (which indicates it was merged earlier)
        stats = {}
        for pair in zip(ids, ids[1:]):
            if pair in merges:
                stats[pair] = merges[pair]
        
        if not stats:
            break  # No more mergeable pairs
            
        # Select the pair that was merged first (lowest new token ID)
        pair_to_merge = min(stats, key=stats.get)
        new_id = merges[pair_to_merge]
        
        # Merge this pair in the ids list
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair_to_merge[0] and ids[i+1] == pair_to_merge[1]:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        ids = new_ids
        
    return ids

def encode(
    text: str,
    merges: Dict[Tuple[int, int], int],
    special_tokens: Dict[str, int]
) -> List[int]:
    """
    Encode raw text into a list of token IDs, handling special tokens.
    """
    if not text:
        return []
        
    if not special_tokens:
        # No special tokens to worry about, encode as a single block of bytes
        return encode_text_chunk(text.encode("utf-8"), merges)
        
    # Escape special tokens for regex pattern
    pattern = "|".join(re.escape(token) for token in special_tokens.keys())
    parts = re.split(f"({pattern})", text)
    
    ids = []
    for part in parts:
        if part in special_tokens:
            ids.append(special_tokens[part])
        else:
            # Encode standard text part
            ids.extend(encode_text_chunk(part.encode("utf-8"), merges))
            
    return ids

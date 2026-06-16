"""
decoder.py

BPE Decoding implementation.
"""
from typing import Dict, List

def decode(
    ids: List[int],
    vocab: Dict[int, bytes],
    special_tokens: Dict[str, int]
) -> str:
    """
    Decode a list of token IDs back into a UTF-8 string, handling special tokens.
    """
    # Create reverse mapping for special tokens
    inv_special = {v: k for k, v in special_tokens.items()}
    
    parts = []
    for token_id in ids:
        if token_id in inv_special:
            parts.append(inv_special[token_id].encode("utf-8"))
        elif token_id in vocab:
            parts.append(vocab[token_id])
        else:
            # Fallback for unknown tokens (though in byte-level BPE, all 0-255 are in vocab)
            pass
            
    # Concatenate all byte strings
    all_bytes = b"".join(parts)
    
    # Decode to string, replacing invalid UTF-8 bytes to prevent crashes
    return all_bytes.decode("utf-8", errors="replace")

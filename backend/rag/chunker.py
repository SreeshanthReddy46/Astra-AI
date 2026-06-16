"""
chunker.py

Splits raw text documents into smaller chunks for vector indexing.
"""
from typing import List

def split_text(text: str, chunk_size: int = 200, chunk_overlap: int = 50) -> List[str]:
    """
    Split text into chunks of character length chunk_size, overlapping by chunk_overlap.
    """
    if not text:
        return []
        
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
        
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size")
        
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        
        # Advance by chunk_size - chunk_overlap
        start += chunk_size - chunk_overlap
        
        # Break early if we've already covered the end of the text
        if end >= text_len:
            break
            
        # Guard against infinite loop if start doesn't advance
        if chunk_size - chunk_overlap <= 0:
            break
            
    return chunks

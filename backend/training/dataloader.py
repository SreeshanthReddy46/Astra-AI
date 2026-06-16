"""
dataloader.py

PyTorch Dataset and DataLoader for autoregressive training.
"""
from typing import List, Union
import torch
from torch.utils.data import Dataset, DataLoader

class TextDataset(Dataset):
    """
    A Dataset that yields chunks of token IDs for training autoregressive language models.
    For an input sequence x of length seq_len, the target y is the sequence shifted by 1.
    """
    def __init__(self, token_ids: List[int], seq_len: int):
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self) -> int:
        # We need seq_len + 1 tokens to construct one input-target pair
        return max(0, len(self.token_ids) - self.seq_len)

    def __getitem__(self, idx: int):
        # Slice the token IDs
        chunk = self.token_ids[idx : idx + self.seq_len + 1]
        
        # Convert to tensor
        tensor_chunk = torch.tensor(chunk, dtype=torch.long)
        
        # x is tokens 0 to seq_len-1, y is tokens 1 to seq_len (shifted by 1)
        x = tensor_chunk[:-1]
        y = tensor_chunk[1:]
        
        return x, y

def create_dataloader(
    token_ids: List[int],
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Create a PyTorch DataLoader from token IDs.
    """
    dataset = TextDataset(token_ids, seq_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

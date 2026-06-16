"""
trainer.py

Training pipeline for AstraGPT.
"""
import math
import os
import time
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

class Trainer:
    """
    Manages the training loop, evaluation, checkpointing, and metrics.
    """
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        checkpoint_dir: str = "checkpoints"
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.checkpoint_dir = checkpoint_dir
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Ensure checkpoint directory exists
        os.makedirs(checkpoint_dir, exist_ok=True)

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train the model for a single epoch.
        """
        self.model.train()
        total_loss = 0.0
        batches_processed = 0
        
        self.optimizer.zero_grad()
        start_time = time.time()
        
        for step, (x, y) in enumerate(dataloader):
            x = x.to(self.device)
            y = y.to(self.device)
            
            # Forward pass
            logits = self.model(x)
            
            # Compute cross entropy loss: logits are shape (batch_size, seq_len, vocab_size)
            # We reshape to (batch_size * seq_len, vocab_size)
            loss = self.criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            
            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
            loss.backward()
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            batches_processed += 1
            
            # Optimizer step
            if (step + 1) % self.gradient_accumulation_steps == 0 or (step + 1) == len(dataloader):
                # Gradient clipping
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    
                self.optimizer.step()
                self.optimizer.zero_grad()
                
            if (step + 1) % 50 == 0 or (step + 1) == len(dataloader):
                elapsed = time.time() - start_time
                avg_loss = total_loss / batches_processed
                perplexity = math.exp(min(avg_loss, 50)) # Cap perplexity to avoid overflow
                print(
                    f"Epoch {epoch} | Step {step+1}/{len(dataloader)} | "
                    f"Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f} | "
                    f"Time: {elapsed:.2f}s"
                )
                
        epoch_loss = total_loss / len(dataloader)
        epoch_perplexity = math.exp(min(epoch_loss, 50))
        
        return {
            "loss": epoch_loss,
            "perplexity": epoch_perplexity,
            "time": time.time() - start_time
        }

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on a validation dataset.
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for x, y in dataloader:
                x = x.to(self.device)
                y = y.to(self.device)
                
                logits = self.model(x)
                loss = self.criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                total_loss += loss.item()
                
        avg_loss = total_loss / len(dataloader)
        perplexity = math.exp(min(avg_loss, 50))
        
        return {
            "loss": avg_loss,
            "perplexity": perplexity
        }

    def save_checkpoint(self, epoch: int, val_loss: float, filename: str = "model_latest.pt"):
        """
        Save training checkpoint.
        """
        path = os.path.join(self.checkpoint_dir, filename)
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss
        }
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to '{path}'")

    def load_checkpoint(self, filename: str = "model_latest.pt") -> Optional[int]:
        """
        Load training checkpoint. Returns the next epoch index to resume from, or None.
        """
        path = os.path.join(self.checkpoint_dir, filename)
        if not os.path.exists(path):
            print(f"No checkpoint found at '{path}'")
            return None
            
        print(f"Loading checkpoint from '{path}'...")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Loaded checkpoint at epoch {checkpoint['epoch']} with validation loss {checkpoint['val_loss']:.4f}")
        return checkpoint["epoch"] + 1

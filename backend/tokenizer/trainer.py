"""
trainer.py

CLI utility for training the custom BPE tokenizer.
"""
import argparse
import os
import sys

from .tokenizer import Tokenizer

def train_tokenizer(corpus_path: str, vocab_size: int, output_path: str, special_tokens: list = None):
    """
    Load a corpus, train a tokenizer, and save it.
    """
    if not os.path.exists(corpus_path):
        print(f"Error: Corpus file not found at '{corpus_path}'", file=sys.stderr)
        sys.exit(1)
        
    print(f"Loading corpus from '{corpus_path}'...")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    print(f"Corpus size: {len(text)} characters ({len(text.encode('utf-8'))} bytes)")
    print(f"Training tokenizer with target vocab size {vocab_size}...")
    
    tokenizer = Tokenizer()
    if special_tokens:
        tokenizer.add_special_tokens(special_tokens)
        print(f"Registered special tokens: {special_tokens}")
        
    tokenizer.train(text, vocab_size, verbose=True)
    
    print(f"Saving tokenizer state to '{output_path}'...")
    tokenizer.save(output_path)
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom BPE tokenizer on a text corpus.")
    parser.add_argument("--corpus", type=str, required=True, help="Path to corpus text file")
    parser.add_argument("--vocab_size", type=int, default=512, help="Target vocabulary size (default: 512)")
    parser.add_argument("--output", type=str, default="tokenizer.json", help="Path to save tokenizer JSON state")
    parser.add_argument("--special", nargs="*", default=["<|endoftext|>", "<|pad|>"], help="List of special tokens")
    
    args = parser.parse_args()
    
    train_tokenizer(args.corpus, args.vocab_size, args.output, args.special)

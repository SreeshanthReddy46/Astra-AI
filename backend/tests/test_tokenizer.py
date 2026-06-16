"""
test_tokenizer.py

Unit tests for the BPE Tokenizer.
"""
import os
import tempfile
import pytest

from tokenizer.tokenizer import Tokenizer

def test_base_vocab_size():
    tokenizer = Tokenizer()
    assert len(tokenizer.vocab) == 256
    # All byte values should map to their corresponding byte representation
    for i in range(256):
        assert tokenizer.vocab[i] == bytes([i])

def test_simple_bpe_training():
    tokenizer = Tokenizer()
    # A repetitive corpus to guarantee consistent merge rules
    corpus = "ababc ababc ababc"
    # Target vocab size of 260 (base 256 + 4 merges)
    tokenizer.train(corpus, vocab_size=260)
    
    # Check that we have exactly 260 vocabulary elements
    assert len(tokenizer.vocab) == 260
    # Check that merges dict contains 4 merge operations
    assert len(tokenizer.merges) == 4

def test_encoding_decoding_roundtrip():
    tokenizer = Tokenizer()
    corpus = "The quick brown fox jumps over the lazy dog. Hello World! This is standard text, with some symbols $#@!"
    
    # Train slightly
    tokenizer.train(corpus, vocab_size=280)
    
    # Assert round-trip reproducibility
    test_phrases = [
        "Hello World!",
        "The quick brown fox",
        "This is standard text, with some symbols $#@!",
        "Special character unicode test: 💻 🔥 🤖",
    ]
    
    for phrase in test_phrases:
        encoded = tokenizer.encode(phrase)
        decoded = tokenizer.decode(encoded)
        assert decoded == phrase, f"Failed round-trip for: '{phrase}'"

def test_special_tokens():
    tokenizer = Tokenizer()
    corpus = "Just some sample text for training."
    tokenizer.train(corpus, vocab_size=260)
    
    # Register special tokens
    tokenizer.add_special_tokens(["<|endoftext|>", "<|pad|>"])
    
    assert tokenizer.special_tokens["<|endoftext|>"] == 260
    assert tokenizer.special_tokens["<|pad|>"] == 261
    
    text = "Just some sample text <|endoftext|> and some padding <|pad|>"
    encoded = tokenizer.encode(text)
    
    # The special tokens should be tokenized exactly to 260 and 261
    assert 260 in encoded
    assert 261 in encoded
    
    decoded = tokenizer.decode(encoded)
    assert decoded == text

def test_save_and_load():
    tokenizer = Tokenizer()
    corpus = "Save and load BPE tokenizer test corpus."
    tokenizer.train(corpus, vocab_size=270)
    tokenizer.add_special_tokens(["<|endoftext|>"])
    
    test_text = "Save and load BPE tokenizer test <|endoftext|>"
    encoded_before = tokenizer.encode(test_text)
    
    # Save tokenizer to temporary file
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name
        
    try:
        tokenizer.save(tmp_path)
        
        # Load in a new tokenizer instance
        loaded_tokenizer = Tokenizer()
        loaded_tokenizer.load(tmp_path)
        
        # Verify state is identical
        assert loaded_tokenizer.special_tokens == tokenizer.special_tokens
        assert loaded_tokenizer.merges == tokenizer.merges
        assert len(loaded_tokenizer.vocab) == len(tokenizer.vocab)
        
        encoded_after = loaded_tokenizer.encode(test_text)
        assert encoded_after == encoded_before
        
        decoded_after = loaded_tokenizer.decode(encoded_after)
        assert decoded_after == test_text
        
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

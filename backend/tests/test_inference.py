"""
test_inference.py

Unit tests for the sampling and text generation logic.
"""
import pytest
import torch

from inference.sampler import apply_temperature, apply_top_k, apply_top_p, sample_next_token
from inference.generator import TextGenerator
from tokenizer.tokenizer import Tokenizer
from transformer.transformer import GPTDecoder

def test_apply_temperature():
    logits = torch.tensor([1.0, 2.0, 3.0])
    
    # Temperature 1.0 shouldn't alter relative logits
    out_1 = apply_temperature(logits, 1.0)
    assert torch.allclose(out_1, logits)
    
    # Temperature 0.5 should double standard logits differences (making peak higher)
    out_2 = apply_temperature(logits, 0.5)
    assert torch.allclose(out_2, logits * 2.0)
    
    # Temperature <= 0 should be handled safely (e.g. divided by 1e-5)
    out_3 = apply_temperature(logits, 0.0)
    assert not torch.any(torch.isnan(out_3))

def test_apply_top_k():
    logits = torch.tensor([1.0, 5.0, 2.0, 10.0, 3.0])
    
    # Keep top 2: values should be 10.0 and 5.0. Others should be -inf.
    out = apply_top_k(logits, 2)
    
    assert out[3] == 10.0
    assert out[1] == 5.0
    assert out[0] == float('-inf')
    assert out[2] == float('-inf')
    assert out[4] == float('-inf')

def test_apply_top_p():
    # Let's construct logits with clear probability distributions
    # Tokens: [A, B, C, D]
    # Logits chosen such that after softmax:
    # A = 0.7, B = 0.2, C = 0.08, D = 0.02
    logits = torch.tensor([2.3026, 1.0498, 0.1335, -1.2528]) # approximate log values
    
    # Top-P of 0.8: should keep A (0.7) and B (0.2) because 0.7 + 0.2 = 0.9 >= 0.8.
    # C and D should be filtered out to -inf.
    out = apply_top_p(logits.clone(), 0.8)
    assert out[0] == logits[0]
    assert out[1] == logits[1]
    assert out[2] == float('-inf')
    assert out[3] == float('-inf')
    
    # Top-P of 0.6: should keep A (0.7) because 0.7 >= 0.6 (and we stop).
    # B, C, D should be filtered out to -inf.
    out_2 = apply_top_p(logits.clone(), 0.6)
    assert out_2[0] == logits[0]
    assert out_2[1] == float('-inf')
    assert out_2[2] == float('-inf')
    assert out_2[3] == float('-inf')

def test_sample_next_token():
    logits = torch.tensor([0.1, 0.2, 0.9, 0.3])
    
    # Temperature 0: should be greedy (always sample largest logit, which is index 2)
    for _ in range(10):
        token = sample_next_token(logits, temperature=0.0)
        assert token == 2

def test_text_generator():
    # Setup a small tokenizer
    tokenizer = Tokenizer()
    corpus = "The quick brown fox jumps over the lazy dog"
    tokenizer.train(corpus, vocab_size=260)
    tokenizer.add_special_tokens(["<|endoftext|>"])
    
    # Setup a small model with random weights
    model = GPTDecoder(
        vocab_size=262,
        d_model=16,
        n_heads=2,
        d_ff=32,
        n_layers=1,
        max_seq_len=32
    )
    
    device = torch.device("cpu")
    generator = TextGenerator(model, tokenizer, device)
    
    prompt = "The quick"
    
    # 1. Test standard autoregressive generation
    res = generator.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert isinstance(res["generated_text"], str)
    assert len(res["generated_tokens"]) <= 5
    assert res["full_text"] == prompt + res["generated_text"]
    
    # 2. Test Beam Search generation
    beam_res = generator.generate_beam(prompt, beam_width=2, max_new_tokens=5)
    assert isinstance(beam_res["generated_text"], str)
    assert len(beam_res["generated_tokens"]) <= 5
    assert beam_res["full_text"] == prompt + beam_res["generated_text"]

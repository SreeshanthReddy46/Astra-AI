"""
test_rag.py

Unit tests for RAG (Retrieval-Augmented Generation) modules.
"""
import pytest
import torch
import numpy as np

from rag.chunker import split_text
from rag.embeddings import get_text_embedding
from rag.retriever import VectorRetriever
from tokenizer.tokenizer import Tokenizer
from transformer.transformer import GPTDecoder

def test_chunker_splitting():
    text = "abcdefghijklmnopqrstuvwxyz" # 26 chars
    
    # Chunk size 10, overlap 2
    # Chunk 1: "abcdefghij" (0:10)
    # Start moves to: 10 - 2 = 8
    # Chunk 2: "ijklmnopqr" (8:18)
    # Start moves to: 18 - 2 = 16
    # Chunk 3: "qrstuvwxyz" (16:26)
    chunks = split_text(text, chunk_size=10, chunk_overlap=2)
    
    assert len(chunks) == 3
    assert chunks[0] == "abcdefghij"
    assert chunks[1] == "ijklmnopqr"
    assert chunks[2] == "qrstuvwxyz"

def test_embeddings_generation():
    tokenizer = Tokenizer()
    tokenizer.train("The quick brown fox", vocab_size=260)
    
    model = GPTDecoder(vocab_size=260, d_model=32, max_seq_len=16)
    device = torch.device("cpu")
    
    # Get embedding for a text chunk
    vec = get_text_embedding("quick brown", model, tokenizer, device)
    
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (32,)
    
    # The vector should be L2-normalized (magnitude = 1.0)
    magnitude = np.linalg.norm(vec)
    assert pytest.approx(magnitude, 1e-5) == 1.0

def test_retriever_vector_search():
    # Set seed for deterministic random weights initialization
    torch.manual_seed(42)
    
    # Index documents with different semantic topics
    doc1 = "Python is a popular programming language widely used in AI."
    doc2 = "Cooking lasagna requires sheets of pasta, tomato sauce, and cheese."
    
    tokenizer = Tokenizer()
    # Train tokenizer on doc corpus so it knows words like python, programming, lasagna
    train_corpus = f"{doc1} {doc2} programming python lasagna recipe pasta"
    tokenizer.train(train_corpus, vocab_size=260)
    
    model = GPTDecoder(vocab_size=260, d_model=32, max_seq_len=16)
    device = torch.device("cpu")
    
    retriever = VectorRetriever()
    
    retriever.index_document(doc1, model, tokenizer, device, chunk_size=100, chunk_overlap=10)
    retriever.index_document(doc2, model, tokenizer, device, chunk_size=100, chunk_overlap=10)
    
    # Query related to programming/AI
    query = "programming python"
    results = retriever.retrieve(query, model, tokenizer, device, top_k=1)
    
    assert len(results) == 1
    # Programming document should rank higher than cooking lasagna!
    assert "Python" in results[0][0]
    
    # Query related to cooking
    query2 = "lasagna recipe pasta"
    results2 = retriever.retrieve(query2, model, tokenizer, device, top_k=1)
    assert "lasagna" in results2[0][0].lower()

"""
retriever.py

Local vector database and document retrieval (RAG) system.
"""
import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Any

from tokenizer.tokenizer import Tokenizer
from .chunker import split_text
from .embeddings import get_text_embedding

class VectorRetriever:
    """
    In-memory vector similarity index for Retrieval-Augmented Generation (RAG).
    """
    def __init__(self):
        # List of dicts: [{"text": str, "vector": np.ndarray}]
        self.index: List[Dict[str, Any]] = []

    def index_document(
        self,
        text: str,
        model: nn.Module,
        tokenizer: Tokenizer,
        device: torch.device,
        chunk_size: int = 200,
        chunk_overlap: int = 50
    ):
        """
        Split a document into chunks, compute their embeddings, and add them to the index.
        """
        chunks = split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"Indexing document: split into {len(chunks)} chunks.")
        
        for chunk in chunks:
            # Generate embedding
            vec = get_text_embedding(chunk, model, tokenizer, device)
            self.index.append({
                "text": chunk,
                "vector": vec
            })

    def retrieve(
        self,
        query: str,
        model: nn.Module,
        tokenizer: Tokenizer,
        device: torch.device,
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Search the index for chunks most similar to the query.
        Returns a list of tuples: (chunk_text, similarity_score)
        """
        if not self.index:
            return []
            
        # 1. Compute query embedding
        query_vec = get_text_embedding(query, model, tokenizer, device)
        
        # 2. Compute cosine similarity with all indexed vectors
        results = []
        for item in self.index:
            chunk_vec = item["vector"]
            # Since vectors are L2-normalized during creation,
            # cosine similarity is simply the dot product!
            similarity = float(np.dot(query_vec, chunk_vec))
            results.append((item["text"], similarity))
            
        # 3. Sort by similarity in descending order
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]

    def clear(self):
        """
        Clear the index.
        """
        self.index = []

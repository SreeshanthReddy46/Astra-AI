"""
researcher.py

Researcher agent: queries vector retrieval systems for relevant context.
"""
from typing import List, Dict, Any, Tuple
import torch
import torch.nn as nn

from tokenizer.tokenizer import Tokenizer
from rag.retriever import VectorRetriever

class ResearchAgent:
    """
    Finds and compiles relevant facts from the vector retriever database.
    """
    def __init__(self, retriever: VectorRetriever):
        self.retriever = retriever

    def gather_facts(
        self,
        query: str,
        model: nn.Module,
        tokenizer: Tokenizer,
        device: torch.device,
        top_k: int = 2
    ) -> List[Tuple[str, float]]:
        """
        Query the vector index for facts matching the user's query.
        """
        # Retrieve top match documents from vector index
        results = self.retriever.retrieve(query, model, tokenizer, device, top_k=top_k)
        return results

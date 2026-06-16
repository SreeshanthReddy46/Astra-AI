"""
memory.py

Memory systems: episodic (short-term) and semantic (long-term) memory.
"""
from typing import List, Dict, Any

class ShortTermMemory:
    """
    Episodic memory: tracks the current conversation logs (turns of user/assistant messages).
    """
    def __init__(self):
        self.history: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})

    def get_context(self, max_turns: int = 5) -> str:
        """
        Format the recent message history as context for prompts.
        """
        recent = self.history[-max_turns*2:] if max_turns > 0 else self.history
        formatted = []
        for msg in recent:
            role_label = "User" if msg["role"] == "user" else "Assistant"
            formatted.append(f"{role_label}: {msg['content']}")
        return "\n".join(formatted)

    def clear(self):
        self.history = []

class LongTermMemory:
    """
    Semantic memory: stores key facts extracted across conversations.
    """
    def __init__(self):
        # List of stored facts (can be stored in a file or vector DB in a full implementation)
        self.facts: List[str] = []

    def add_fact(self, fact: str):
        if fact not in self.facts:
            self.facts.append(fact)

    def retrieve_relevant_facts(self, query: str) -> List[str]:
        """
        Simple keyword-based fact retrieval.
        """
        relevant = []
        words = set(query.lower().split())
        for fact in self.facts:
            # If any word matches, consider it relevant
            fact_words = set(fact.lower().split())
            if words.intersection(fact_words):
                relevant.append(fact)
        return relevant

    def clear(self):
        self.facts = []

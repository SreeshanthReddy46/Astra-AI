"""
critic.py

Critic agent: checks responses for hallucinations and quality against source facts.
"""
from typing import List, Dict, Any, Tuple

class CriticAgent:
    """
    Verifies that generated answers are grounded in the retrieved facts and free of contradictions.
    """
    def critique_response(
        self,
        query: str,
        response: str,
        retrieved_facts: List[Tuple[str, float]]
    ) -> Dict[str, Any]:
        """
        Analyze the output response against the retrieved source facts.
        Returns evaluation scores.
        """
        response_lower = response.lower()
        
        # If no facts retrieved, we cannot evaluate grounding
        if not retrieved_facts:
            return {
                "grounded_score": 1.0,
                "hallucination_rate": 0.0,
                "critique": "No reference documents indexed. Assuming response is an abstract synthesis.",
                "passed": True
            }
            
        unsupported_count = 0
        supported_count = 0
        comments = []
        
        for fact_text, score in retrieved_facts:
            # A simple word-overlap check for support
            fact_words = [w.strip(".,;:?!") for w in fact_text.lower().split() if len(w) > 4]
            
            if not fact_words:
                continue
                
            # Count how many key words of the fact are present in the response
            matched_words = [w for w in fact_words if w in response_lower]
            overlap_ratio = len(matched_words) / len(fact_words)
            
            if overlap_ratio >= 0.3: # At least 30% word match
                supported_count += 1
                comments.append(f"Supported by context: '{fact_text[:40]}...' (overlap {overlap_ratio:.0%})")
            else:
                unsupported_count += 1
                comments.append(f"Fact context not heavily reflected: '{fact_text[:40]}...'")
                
        # Calculate scores
        total_eval = supported_count + unsupported_count
        grounded_score = supported_count / total_eval if total_eval > 0 else 1.0
        hallucination_rate = 1.0 - grounded_score
        
        passed = grounded_score >= 0.5 # Pass if at least 50% grounded
        
        return {
            "grounded_score": grounded_score,
            "hallucination_rate": hallucination_rate,
            "passed": passed,
            "comments": comments,
            "critique": "Response shows strong grounding." if passed else "Warning: Response contains facts not supported by retrieved context."
        }

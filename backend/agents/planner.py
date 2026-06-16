"""
planner.py

Planner agent: breaks tasks into discrete, logical steps.
"""
from typing import List

class PlannerAgent:
    """
    Analyzes queries and generates a step-by-step plan of action.
    """
    def generate_plan(self, query: str) -> List[str]:
        query_lower = query.lower()
        
        # Rule-based template plans for common developer and retrieval topics,
        # fallback to general plan
        if "weather" in query_lower:
            return [
                "1. Identify the requested location and timeframe.",
                "2. Call external weather API or search historical data for details.",
                "3. Parse current temperature, wind speed, and precipitation.",
                "4. Synthesize data and draft the weather forecast report."
            ]
        elif "code" in query_lower or "write a" in query_lower or "function" in query_lower or "build" in query_lower:
            return [
                "1. Analyze functional requirements and input-output schemas.",
                "2. Choose appropriate programming language and structure.",
                "3. Draft initial implementation code block.",
                "4. Check for edge cases, performance bottlenecks, and security bugs.",
                "5. Present verified source code with explanations."
            ]
        elif "explain" in query_lower or "what is" in query_lower or "how do" in query_lower or "transformer" in query_lower:
            return [
                "1. Look up semantic concepts in local vector database (RAG).",
                "2. Extract core components, mechanics, and equations.",
                "3. Break down the concept into high-level analogies.",
                "4. Write structured description with component-by-component details."
            ]
        else:
            return [
                "1. Analyze query terms and determine response requirements.",
                "2. Retrieve relevant facts from vector memory and context logs.",
                "3. Formulate raw output response.",
                "4. Review and format final response."
            ]

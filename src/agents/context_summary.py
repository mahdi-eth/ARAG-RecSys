"""
=================== Context Summary Agent =================
Agent 3: Condenses NLI-filtered findings into focused context
"""
from typing import List, Dict, Any
from src.agents.base_agent import BaseAgent


class ContextSummaryAgent(BaseAgent):
    """
    Summarizes key patterns in NLI-filtered candidates
    Creates condensed context for ranking
    """
    
    def __init__(self):
        super().__init__("context_summary")
    
    async def process(
        self,
        scored_candidates: List[Dict[str, Any]],
        top_n: int = 50,
    ) -> str:
        """
        Summarize top-scoring candidates into context
        
        Args:
            scored_candidates: List of candidates with NLI scores
            top_n: Number of top candidates to consider
        
        Returns:
            Condensed context string
        """
        # Sort by score and take top N
        sorted_candidates = sorted(
            scored_candidates,
            key=lambda x: x.get("score", 0.0),
            reverse=True,
        )[:top_n]
        
        if not sorted_candidates:
            return "No aligned candidates found."
        
        # Build prompt
        prompt = self._build_prompt(sorted_candidates)
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert at identifying patterns in product recommendations. "
                    "Analyze the top-scoring items and summarize the key patterns that make them relevant."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]
        
        reasoning_prompt = (
            "Explain what patterns you identified and why these items are relevant to the user."
        )
        
        response = await self._call_llm(messages, reasoning_prompt=reasoning_prompt)
        content = response["content"]
        reasoning, summary = self._extract_reasoning(content)
        
        # Log
        self._log_reasoning(
            input_data={
                "candidate_count": len(sorted_candidates),
                "top_scores": [c.get("score", 0.0) for c in sorted_candidates[:5]],
            },
            output_data={"summary": summary},
            reasoning=reasoning,
            tokens=response["tokens"],
            latency_ms=response["latency_ms"],
        )
        
        return summary
    
    def _build_prompt(self, candidates: List[Dict[str, Any]]) -> str:
        """Build summarization prompt"""
        items_text = []
        for i, candidate in enumerate(candidates[:20], 1):  # Limit to top 20 for prompt
            item = candidate.get("item")
            if not item:
                continue
            
            score = candidate.get("score", 0.0)
            alignment = candidate.get("alignment_type", "moderate")
            
            items_text.append(
                f"{i}. {item.title} (Score: {score:.2f}, {alignment} alignment)\n"
                f"   {item.description}\n"
                f"   Category: {item.category}, Price: ${item.price:.2f}"
            )
        
        prompt = f"""
Analyze these top-scoring items and summarize:

{chr(10).join(items_text)}

Identify:
1. Common patterns across these items (what makes them relevant)
2. Key attributes that align with user preferences
3. Value propositions for the user
4. Any notable diversity or variety in the recommendations

Provide a concise summary (2-3 paragraphs) highlighting the key insights.
"""
        return prompt
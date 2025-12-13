"""
=================== Item Ranker Agent =================
Agent 4: Generates final ranked list with explanations
"""
from typing import List, Dict, Any
from src.data.models import RankedItem
from src.agents.base_agent import BaseAgent


class ItemRankerAgent(BaseAgent):
    """
    Final ranking agent
    Ranks items considering relevance, diversity, and user preferences
    """
    
    def __init__(self):
        super().__init__("item_ranker")
    
    async def process(
        self,
        context_summary: str,
        filtered_candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[RankedItem]:
        """
        Generate final ranked recommendations
        
        Args:
            context_summary: Condensed context from Context Summary Agent
            filtered_candidates: Top-scoring candidates (with items)
            top_k: Number of final recommendations
        
        Returns:
            List of RankedItem objects
        """
        if not filtered_candidates:
            return []
        
        # Limit to top candidates for ranking
        candidates_to_rank = filtered_candidates[:min(top_k * 2, len(filtered_candidates))]
        
        # Build prompt
        prompt = self._build_prompt(context_summary, candidates_to_rank, top_k)
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert at ranking product recommendations. "
                    "Consider relevance, diversity, user preferences, and value when ranking items. "
                    "Provide clear explanations for each ranking decision."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]
        
        reasoning_prompt = (
            "Explain your ranking strategy. Why did you prioritize certain items over others?"
        )
        
        response = await self._call_llm(messages, reasoning_prompt=reasoning_prompt)
        content = response["content"]
        reasoning, cleaned_content = self._extract_reasoning(content)
        
        # Parse ranked list
        ranked_items = self._parse_ranked_list(cleaned_content, candidates_to_rank)
        
        # Log
        self._log_reasoning(
            input_data={
                "candidate_count": len(candidates_to_rank),
                "context_length": len(context_summary),
            },
            output_data={
                "ranked_count": len(ranked_items),
                "top_ranks": [r.item_id for r in ranked_items[:5]],
            },
            reasoning=reasoning,
            tokens=response["tokens"],
            latency_ms=response["latency_ms"],
        )
        
        return ranked_items
    
    def _build_prompt(
        self,
        context_summary: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> str:
        """Build ranking prompt"""
        items_text = []
        for i, candidate in enumerate(candidates, 1):
            item = candidate.get("item")
            if not item:
                continue
            
            score = candidate.get("score", 0.0)
            items_text.append(
                f"{i}. {item.title}\n"
                f"   Description: {item.description}\n"
                f"   Category: {item.category}, Price: ${item.price:.2f}\n"
                f"   Alignment Score: {score:.2f}"
            )
        
        prompt = f"""
Context Summary:
{context_summary}

Candidates to Rank:
{chr(10).join(items_text)}

Rank the top {top_k} items considering:
1. Relevance to user intent
2. Diversity (avoid too similar items)
3. Value proposition
4. User preferences and budget

Provide JSON response:
{{
    "rankings": [
        {{
            "item_id": "item_xxxx",
            "rank": 1,
            "explanation": "why this item is ranked here",
            "relevance_score": 0.0-1.0
        }},
        ...
    ]
}}
"""
        return prompt
    
    def _parse_ranked_list(
        self,
        content: str,
        candidates: List[Dict[str, Any]],
    ) -> List[RankedItem]:
        """Parse ranked list from LLM response"""
        import json
        import re
        
        # Create item lookup
        item_lookup = {c.get("item_id"): c.get("item") for c in candidates if c.get("item")}
        
        # Try to extract JSON
        try:
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                json_str = content[json_start:json_end].strip()
            elif "```" in content:
                json_start = content.find("```") + 3
                json_end = content.find("```", json_start)
                json_str = content[json_start:json_end].strip()
            else:
                json_str = content
            
            parsed = json.loads(json_str)
            rankings_data = parsed.get("rankings", [])
        except (json.JSONDecodeError, KeyError):
            # Fallback: try to extract from text
            rankings_data = self._parse_fallback(content, candidates)
        
        # Convert to RankedItem objects
        ranked_items = []
        for rank_data in rankings_data:
            item_id = rank_data.get("item_id", "")
            item = item_lookup.get(item_id)
            
            if not item:
                continue
            
            ranked_item = RankedItem(
                item_id=item_id,
                rank=rank_data.get("rank", len(ranked_items) + 1),
                explanation=rank_data.get("explanation", "No explanation provided"),
                relevance_score=float(rank_data.get("relevance_score", 0.5)),
                item=item,
            )
            ranked_items.append(ranked_item)
        
        # Sort by rank
        ranked_items.sort(key=lambda x: x.rank)
        
        return ranked_items
    
    def _parse_fallback(
        self,
        content: str,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Fallback parsing from text"""
        # Simple fallback: use NLI scores as ranks
        sorted_candidates = sorted(
            candidates,
            key=lambda x: x.get("score", 0.0),
            reverse=True,
        )
        
        rankings = []
        for i, candidate in enumerate(sorted_candidates[:10], 1):
            rankings.append({
                "item_id": candidate.get("item_id", ""),
                "rank": i,
                "explanation": f"Ranked based on alignment score: {candidate.get('score', 0.0):.2f}",
                "relevance_score": candidate.get("score", 0.0),
            })
        
        return rankings


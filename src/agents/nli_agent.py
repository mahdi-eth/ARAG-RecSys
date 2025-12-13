"""
=================== NLI Agent =================
Agent 2: Evaluates semantic alignment between items and user intent
"""
import asyncio
import json
from typing import List, Dict, Any, Tuple
from src.data.models import Item
from src.agents.base_agent import BaseAgent
from src.core.config import config


class NLIAgent(BaseAgent):
    """
    Natural Language Inference agent
    Evaluates if candidate items semantically align with user intent
    """
    
    def __init__(self):
        super().__init__("nli_agent")
        self.parallel_workers = config.agents.get("nli_parallel_workers", 10)
    
    async def process(
        self,
        user_intent: Dict[str, Any],
        candidates: List[Item],
    ) -> List[Dict[str, Any]]:
        """
        Score all candidates for semantic alignment with user intent

        Args:
            user_intent: User intent summary from User Understanding Agent
            candidates: List of candidate items

        Returns:
            List of scored candidates with alignment scores
        """
        # Process in parallel batches
        results = await self._process_parallel(user_intent, candidates)
        
        # Log summary
        avg_score = sum(r["score"] for r in results) / len(results) if results else 0.0
        self._log_reasoning(
            input_data={
                "candidate_count": len(candidates),
                "user_intent": user_intent,
            },
            output_data={
                "scored_count": len(results),
                "average_score": avg_score,
            },
            reasoning=f"Evaluated {len(candidates)} candidates, average alignment: {avg_score:.2f}",
            tokens={"input": 0, "output": 0},  # Aggregated in individual calls
            latency_ms=0.0,
        )
        
        return results
    
    async def _process_parallel(
        self,
        user_intent: Dict[str, Any],
        candidates: List[Item],
    ) -> List[Dict[str, Any]]:
        """Process candidates in parallel batches"""
        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(self.parallel_workers)
        
        async def score_candidate(item: Item) -> Dict[str, Any]:
            async with semaphore:
                return await self._score_item(user_intent, item)
        
        # Process all candidates
        tasks = [score_candidate(item) for item in candidates]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and return valid results
        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                # Fallback score on error
                valid_results.append({
                    "item_id": candidates[i].id,
                    "score": 0.0,
                    "reasoning": f"Error: {str(result)}",
                    "alignment_type": "weak",
                })
            else:
                valid_results.append(result)
        
        return valid_results
    
    async def _score_item(
        self,
        user_intent: Dict[str, Any],
        item: Item,
    ) -> Dict[str, Any]:
        """
        Score a single item for alignment with user intent
        
        Args:
            user_intent: User intent summary
            item: Item to score
        
        Returns:
            Dict with score, reasoning, alignment_type
        """
        prompt = self._build_prompt(user_intent, item)
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert at evaluating semantic alignment between user preferences "
                    "and product descriptions. Use Natural Language Inference reasoning to determine "
                    "if an item supports, contradicts, or is neutral to the user's intent."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]
        
        reasoning_prompt = (
            "Explain your reasoning. Why does this item align or not align with the user's intent?"
        )
        
        response = await self._call_llm(messages, reasoning_prompt=reasoning_prompt)
        content = response["content"]
        reasoning, cleaned_content = self._extract_reasoning(content)
        
        # Parse score and alignment type
        try:
            if "```json" in cleaned_content:
                json_start = cleaned_content.find("```json") + 7
                json_end = cleaned_content.find("```", json_start)
                json_str = cleaned_content[json_start:json_end].strip()
            elif "```" in cleaned_content:
                json_start = cleaned_content.find("```") + 3
                json_end = cleaned_content.find("```", json_start)
                json_str = cleaned_content[json_start:json_end].strip()
            else:
                json_str = cleaned_content
            
            parsed = json.loads(json_str)
            score = float(parsed.get("score", 0.5))
            alignment_type = parsed.get("alignment_type", "moderate")
        except (json.JSONDecodeError, ValueError, KeyError):
            # Fallback: extract score from text
            score, alignment_type = self._parse_fallback(cleaned_content)
        
        # Clamp score to [0, 1]
        score = max(0.0, min(1.0, score))
        
        return {
            "item_id": item.id,
            "score": score,
            "reasoning": reasoning or cleaned_content[:200],
            "alignment_type": alignment_type,
            "item": item,  # Include item for later use
        }
    
    def _build_prompt(self, user_intent: Dict[str, Any], item: Item) -> str:
        """Build NLI evaluation prompt"""
        preferences = ", ".join(user_intent.get("preferences", []))
        intent = user_intent.get("current_intent", "shopping")
        budget = user_intent.get("budget_range", [0, 1000])
        
        prompt = f"""
User Intent:
- Preferences: {preferences}
- Current intent: {intent}
- Budget range: ${budget[0]:.2f} - ${budget[1]:.2f}
- Style: {', '.join(user_intent.get('style_preferences', []))}

Item:
- Title: {item.title}
- Description: {item.description}
- Category: {item.category}
- Price: ${item.price:.2f}
- Attributes: {', '.join([f'{k}: {v}' for k, v in item.attributes.items()])}

Evaluate semantic alignment using NLI reasoning:
1. Does this item SUPPORT the user's intent? (strong alignment)
2. Does it PARTIALLY support it? (moderate alignment)
3. Is it NEUTRAL or CONTRADICTS? (weak alignment)

Provide JSON response:
{{
    "score": 0.0-1.0,
    "alignment_type": "strong" | "moderate" | "weak",
    "explanation": "brief explanation"
}}
"""
        return prompt
    
    def _parse_fallback(self, content: str) -> Tuple[float, str]:
        """Fallback parsing for score"""
        # Try to find score-like numbers
        import re
        numbers = re.findall(r'\b0?\.\d+\b|\b[01]\b', content)
        if numbers:
            score = float(numbers[0])
        else:
            score = 0.5
        
        # Determine alignment type from keywords
        content_lower = content.lower()
        if any(kw in content_lower for kw in ["strong", "high", "excellent", "perfect"]):
            alignment_type = "strong"
        elif any(kw in content_lower for kw in ["weak", "low", "poor", "no match"]):
            alignment_type = "weak"
        else:
            alignment_type = "moderate"
        
        return score, alignment_type
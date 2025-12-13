"""
=================== User Understanding Agent =================
Agent 1: Summarizes user preferences from long-term and session history
"""
import json
from typing import Dict, Any
from src.data.models import User
from src.agents.base_agent import BaseAgent


class UserUnderstandingAgent(BaseAgent):
    """
    Analyzes user's purchase history and recent session
    Summarizes preferences, budget, current intent
    """
    
    def __init__(self):
        super().__init__("user_understanding")
        self._cache: Dict[str, Dict[str, Any]] = {}
    
    async def process(self, user: User) -> Dict[str, Any]:
        """
        Process user history and generate intent summary
        
        Args:
            user: User with interaction history
        
        Returns:
            Dict with preferences, budget_range, current_intent, style_preferences
        """
        # Check cache
        cache_key = self._get_cache_key(user)
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            self._log_reasoning(
                input_data={"user_id": user.id, "cached": True},
                output_data=cached,
                reasoning="Retrieved from cache",
                tokens={"input": 0, "output": 0},
                latency_ms=0.0,
            )
            return cached
        
        # Build prompt
        prompt = self._build_prompt(user)
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert at analyzing user behavior and preferences. "
                    "Analyze the user's purchase history and recent session activity to understand "
                    "their preferences, budget, and current shopping intent."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]
        
        reasoning_prompt = (
            "Please provide your reasoning for the analysis. "
            "Explain what patterns you noticed in the user's behavior."
        )
        
        # Call LLM
        response = await self._call_llm(messages, reasoning_prompt=reasoning_prompt)
        content = response["content"]
        reasoning, cleaned_content = self._extract_reasoning(content)
        
        # Parse JSON output
        try:
            # Try to extract JSON from response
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
            
            output = json.loads(json_str)
        except json.JSONDecodeError:
            # Fallback: try to extract key information manually
            output = self._parse_fallback(cleaned_content)
        
        # Validate output structure
        output = self._validate_output(output)
        
        # Cache result
        self._cache[cache_key] = output
        
        # Log
        self._log_reasoning(
            input_data={"user_id": user.id, "history_count": len(user.get_all_interactions())},
            output_data=output,
            reasoning=reasoning,
            tokens=response["tokens"],
            latency_ms=response["latency_ms"],
        )
        
        return output
    
    def _build_prompt(self, user: User) -> str:
        """Build analysis prompt from user history"""
        prompt = f"""
Analyze this user's shopping behavior:

Long-term history: {len(user.long_term_history)} interactions
- Purchases: {len([i for i in user.long_term_history if i.interaction_type == 'purchase'])}
- Views: {len([i for i in user.long_term_history if i.interaction_type == 'view'])}

Recent session: {len(user.session_history)} interactions
- Recent activity: {len([i for i in user.session_history if i.interaction_type == 'view'])} views

Provide a JSON response with:
{{
    "preferences": ["list", "of", "key", "preferences"],
    "budget_range": [min_price, max_price],
    "current_intent": "brief description of what user is looking for",
    "style_preferences": ["list", "of", "style", "attributes"]
}}

Focus on patterns in their behavior and what they're currently exploring.
"""
        return prompt
    
    def _get_cache_key(self, user: User) -> str:
        """Generate cache key from user ID and session hash"""
        # Cache based on user ID and session history (session changes invalidate)
        session_ids = ",".join(sorted([i.item_id for i in user.session_history]))
        return f"{user.id}_{hash(session_ids)}"
    
    def _parse_fallback(self, content: str) -> Dict[str, Any]:
        """Fallback parsing if JSON extraction fails"""
        return {
            "preferences": [],
            "budget_range": [0, 1000],
            "current_intent": content[:200],
            "style_preferences": [],
        }
    
    def _validate_output(self, output: Dict[str, Any]) -> Dict[str, Any]:
        """Ensure output has required fields"""
        defaults = {
            "preferences": [],
            "budget_range": [0, 1000],
            "current_intent": "General shopping",
            "style_preferences": [],
        }
        
        for key, default in defaults.items():
            if key not in output:
                output[key] = default
        
        # Ensure budget_range is a list of 2 numbers
        if not isinstance(output["budget_range"], list) or len(output["budget_range"]) != 2:
            output["budget_range"] = defaults["budget_range"]
        
        return output


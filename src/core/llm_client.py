"""
=================== OpenAI LLM Client =================
Async wrapper with retries, token tracking, and cost estimation
"""
import asyncio
import time
from typing import Any, Dict, Optional
from openai import AsyncOpenAI
from src.core.config import config
from src.core.logger import logger


# Model pricing per 1M tokens (input/output)
MODEL_PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}


class LLMClient:
    """
    OpenAI API client with async support, retries, and cost tracking
    """
    
    def __init__(self):
        api_key = config.get_llm_api_key()
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = config.llm["model"]
        self.temperature = config.llm.get("temperature", 0.3)
        self.max_tokens = config.llm.get("max_tokens", 1000)
        
        # Cost tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
    
    async def chat_completion(
        self,
        messages: list[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Async chat completion with retry logic
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            model: Override default model
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            **kwargs: Additional OpenAI API parameters
        
        Returns:
            Response dict with 'content', 'tokens', 'cost'
        """
        model = model or self.model
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens or self.max_tokens
        
        max_retries = 3
        backoff_base = 1.0
        
        for attempt in range(max_retries):
            try:
                start_time = time.time()
                
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                content = response.choices[0].message.content
                input_tokens = response.usage.prompt_tokens
                output_tokens = response.usage.completion_tokens
                
                # Calculate cost
                cost = self._calculate_cost(model, input_tokens, output_tokens)
                self.total_input_tokens += input_tokens
                self.total_output_tokens += output_tokens
                self.total_cost += cost
                
                return {
                    "content": content,
                    "tokens": {
                        "input": input_tokens,
                        "output": output_tokens,
                        "total": input_tokens + output_tokens,
                    },
                    "cost": cost,
                    "latency_ms": latency_ms,
                }
            
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.console_logger.error(
                        f"LLM call failed after {max_retries} attempts: {e}"
                    )
                    raise
                
                wait_time = backoff_base * (2 ** attempt)
                logger.console_logger.warning(
                    f"LLM call failed (attempt {attempt + 1}/{max_retries}), "
                    f"retrying in {wait_time}s: {e}"
                )
                await asyncio.sleep(wait_time)
        
        raise RuntimeError("LLM call failed after all retries")
    
    async def get_embedding(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get embedding for text
        
        Args:
            text: Text to embed
            model: Override default embedding model
        
        Returns:
            Dict with 'embedding' (list) and 'tokens'
        """
        model = model or config.embeddings["model"]
        
        max_retries = 3
        backoff_base = 1.0
        
        for attempt in range(max_retries):
            try:
                response = await self.client.embeddings.create(
                    model=model,
                    input=text,
                )
                
                embedding = response.data[0].embedding
                tokens = response.usage.total_tokens
                
                # Calculate cost
                cost = self._calculate_cost(model, tokens, 0)
                self.total_input_tokens += tokens
                self.total_cost += cost
                
                return {
                    "embedding": embedding,
                    "tokens": tokens,
                    "cost": cost,
                }
            
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.console_logger.error(
                        f"Embedding call failed after {max_retries} attempts: {e}"
                    )
                    raise
                
                wait_time = backoff_base * (2 ** attempt)
                await asyncio.sleep(wait_time)
        
        raise RuntimeError("Embedding call failed after all retries")
    
    def _calculate_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate API cost for tokens"""
        if model not in MODEL_PRICING:
            return 0.0
        
        pricing = MODEL_PRICING[model]
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        
        return input_cost + output_cost
    
    def get_cost_summary(self) -> Dict[str, Any]:
        """Get total cost and token usage"""
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost": self.total_cost,
        }
    
    def reset_cost_tracking(self) -> None:
        """Reset cost tracking counters"""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0


# Global LLM client instance
llm_client = LLMClient()


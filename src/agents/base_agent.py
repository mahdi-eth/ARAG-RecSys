"""
=================== Base Agent Class =================
Abstract base for all ARAG agents with common functionality
"""
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from src.core.llm_client import llm_client
from src.core.logger import logger


class BaseAgent(ABC):
    """
    Base class for all ARAG agents
    Provides LLM calling, logging, error handling, and performance tracking
    """
    
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
    
    async def _call_llm(
        self,
        messages: list[Dict[str, str]],
        reasoning_prompt: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Call LLM with logging and error handling
        
        Args:
            messages: Chat messages for LLM
            reasoning_prompt: Optional prompt asking for reasoning
            **kwargs: Additional LLM parameters
        
        Returns:
            LLM response with content, tokens, cost
        """
        start_time = time.time()
        
        try:
            # Add reasoning request if specified
            if reasoning_prompt:
                messages.append({
                    "role": "user",
                    "content": reasoning_prompt,
                })
            
            response = await llm_client.chat_completion(messages, **kwargs)
            
            latency_ms = (time.time() - start_time) * 1000
            
            return {
                **response,
                "latency_ms": latency_ms,
            }
        
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.console_logger.error(
                f"[{self.agent_name}] LLM call failed: {e}"
            )
            raise
    
    def _log_reasoning(
        self,
        input_data: Any,
        output_data: Any,
        reasoning: Optional[str],
        tokens: Dict[str, int],
        latency_ms: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log agent reasoning to structured logger
        
        Args:
            input_data: Agent input
            output_data: Agent output
            reasoning: Agent's reasoning text
            tokens: Token usage dict
            latency_ms: Latency in milliseconds
            metadata: Additional metadata
        """
        logger.log_agent_step(
            agent_name=self.agent_name,
            input_data=input_data,
            output_data=output_data,
            reasoning=reasoning,
            input_tokens=tokens.get("input", 0),
            output_tokens=tokens.get("output", 0),
            latency_ms=latency_ms,
            metadata=metadata,
        )
    
    @abstractmethod
    async def process(self, *args, **kwargs) -> Any:
        """
        Process method to be implemented by each agent
        
        Returns:
            Agent-specific output
        """
        pass
    
    def _extract_reasoning(self, content: str) -> tuple[str, str]:
        """
        Extract reasoning from LLM response
        Looks for "Reasoning:" or similar markers
        
        Args:
            content: LLM response content
        
        Returns:
            Tuple of (reasoning, cleaned_content)
        """
        reasoning = None
        cleaned_content = content
        
        # Try to extract reasoning section
        if "Reasoning:" in content:
            parts = content.split("Reasoning:", 1)
            if len(parts) == 2:
                reasoning = parts[1].strip()
                cleaned_content = parts[0].strip()
        elif "reasoning:" in content.lower():
            # Case insensitive
            idx = content.lower().find("reasoning:")
            if idx != -1:
                reasoning = content[idx + 9:].strip()
                cleaned_content = content[:idx].strip()
        
        return reasoning or "", cleaned_content
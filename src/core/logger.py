"""
=================== Structured Logging System =================
Logs agent reasoning, inputs, outputs, and performance metrics
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from src.core.config import config


class AgentLogger:
    """
    Structured logger for agent reasoning and pipeline steps
    Logs to both JSON file and console
    """
    
    def __init__(self):
        self.log_dir = Path(config.logging["log_dir"])
        self.log_dir.mkdir(exist_ok=True)
        
        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"arag_{timestamp}.json"
        self.log_entries: list[Dict[str, Any]] = []
        
        # Setup console logger
        log_level = getattr(logging, config.logging["level"].upper())
        self.console_logger = logging.getLogger("arag")
        self.console_logger.setLevel(log_level)
        
        if not self.console_logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.console_logger.addHandler(handler)
    
    def log_agent_step(
        self,
        agent_name: str,
        input_data: Any,
        output_data: Any,
        reasoning: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log an agent invocation with full context
        
        Args:
            agent_name: Name of the agent
            input_data: Input to the agent
            output_data: Output from the agent
            reasoning: Agent's reasoning/thoughts
            input_tokens: Token count for input
            output_tokens: Token count for output
            latency_ms: Latency in milliseconds
            metadata: Additional metadata
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent_name,
            "input": self._serialize(input_data),
            "output": self._serialize(output_data),
            "reasoning": reasoning,
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
                "total": input_tokens + output_tokens,
            },
            "latency_ms": latency_ms,
            "metadata": metadata or {},
        }
        
        self.log_entries.append(entry)
        
        # Write to JSON file immediately
        self._write_to_file()
        
        # Console output if enabled
        if config.logging.get("console_output", True):
            self._log_to_console(entry)
    
    def log_pipeline_step(
        self,
        step_name: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a pipeline step (non-agent)"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step_name,
            "message": message,
            "data": data or {},
        }
        
        self.log_entries.append(entry)
        self._write_to_file()
        
        if config.logging.get("console_output", True):
            self.console_logger.info(f"[{step_name}] {message}")
    
    def _serialize(self, obj: Any) -> Any:
        """Serialize object for JSON logging"""
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        elif isinstance(obj, (list, tuple)):
            return [self._serialize(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: self._serialize(v) for k, v in obj.items()}
        else:
            # Try to convert to dict if it has __dict__
            try:
                return self._serialize(obj.__dict__)
            except:
                return str(obj)
    
    def _write_to_file(self) -> None:
        """Write all log entries to JSON file"""
        try:
            with open(self.log_file, "w") as f:
                json.dump(self.log_entries, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.console_logger.error(f"Failed to write log file: {e}")
    
    def _log_to_console(self, entry: Dict[str, Any]) -> None:
        """Format and log entry to console"""
        agent = entry.get("agent", entry.get("step", "unknown"))
        timestamp = entry["timestamp"]
        
        # Format agent reasoning prominently
        if "reasoning" in entry and entry["reasoning"]:
            self.console_logger.info(
                f"\n{'='*60}\n"
                f"[{agent}] {timestamp}\n"
                f"{'='*60}\n"
                f"Reasoning: {entry['reasoning']}\n"
                f"Tokens: {entry.get('tokens', {}).get('total', 0)} "
                f"({entry.get('tokens', {}).get('input', 0)} in / "
                f"{entry.get('tokens', {}).get('output', 0)} out)\n"
                f"Latency: {entry.get('latency_ms', 0):.2f}ms\n"
                f"{'='*60}\n"
            )
        else:
            self.console_logger.info(
                f"[{agent}] {entry.get('message', '')}"
            )


# Global logger instance
logger = AgentLogger()


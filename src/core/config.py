"""
=================== Configuration Management =================
Loads and validates YAML configuration for ARAG system
"""
import os
import yaml
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Configuration loader with validation"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self._load()
    
    def _load(self) -> None:
        """Load YAML config file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, "r") as f:
            self._config = yaml.safe_load(f)
        
        # Validate required sections
        required = ["llm", "embeddings", "retrieval", "agents", "logging"]
        for section in required:
            if section not in self._config:
                raise ValueError(f"Missing required config section: {section}")
    
    @property
    def llm(self) -> Dict[str, Any]:
        """LLM configuration"""
        return self._config["llm"]
    
    @property
    def embeddings(self) -> Dict[str, Any]:
        """Embeddings configuration"""
        return self._config["embeddings"]
    
    @property
    def retrieval(self) -> Dict[str, Any]:
        """Retrieval configuration"""
        return self._config["retrieval"]
    
    @property
    def agents(self) -> Dict[str, Any]:
        """Agent configuration"""
        return self._config["agents"]
    
    @property
    def logging(self) -> Dict[str, Any]:
        """Logging configuration"""
        return self._config["logging"]
    
    def get_llm_api_key(self) -> str:
        """Get OpenAI API key from environment"""
        key_env = self.llm.get("api_key_env", "OPENAI_API_KEY")
        api_key = os.getenv(key_env)
        if not api_key:
            raise ValueError(f"API key not found in environment: {key_env}")
        return api_key


# Global config instance
config = Config()


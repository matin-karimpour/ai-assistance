"""
Configuration settings for the Ollama OpenAI Compatible API.
"""

import os
from typing import Optional


class Settings:
    """Application settings"""
    
    # Ollama Configuration
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "mistral")
    
    # Server Configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8009"))
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # API Configuration
    API_TITLE: str = "Ollama OpenAI Compatible API"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "FastAPI server providing OpenAI-compatible interface for Ollama models"
    
    @classmethod
    def validate(cls) -> None:
        """Validate configuration settings"""
        if not cls.OLLAMA_BASE_URL:
            raise ValueError("OLLAMA_BASE_URL not configured")
        if not cls.DEFAULT_MODEL:
            raise ValueError("DEFAULT_MODEL not configured")


# Global settings instance
settings = Settings()

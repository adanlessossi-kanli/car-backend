# config.py
# Configuration management using Pydantic Settings

from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    openai_api_key: str
    pinecone_api_key: str
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = False
    
    # CORS Configuration
    cors_origins: str = "*"
    
    # Model Configuration
    generation_model: str = "gpt-4"
    embedding_model: str = "text-embedding-3-small"
    
    # Pinecone Configuration
    pinecone_index_name: Optional[str] = None
    namespace_context: str = "context"
    namespace_knowledge: str = "knowledge"
    
    # File Upload Configuration
    max_file_size: int = 20 * 1024 * 1024  # 20MB
    
    # Chunking Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Rate Limiting
    rate_limit_per_minute: int = 10
    
    # Authentication
    api_key_header: str = "X-API-Key"
    api_keys: str = ""  # Comma-separated API keys
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    @property
    def cors_origins_list(self) -> list:
        """Parse CORS origins from comma-separated string."""
        if self.cors_origins == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",")]
    
    @property
    def api_keys_list(self) -> list:
        """Parse API keys from comma-separated string."""
        if not self.api_keys:
            return []
        return [key.strip() for key in self.api_keys.split(",")]

# Global settings instance
settings = Settings()

"""
Configurações da aplicação.
"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Configurações da aplicação."""
    
    # LLM Configuration
    llm_provider: str = "gemini"  # "local" ou "gemini"
    
    # API Google (apenas se llm_provider == "gemini")
    google_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash-lite"
    
    # Ollama Local (apenas se llm_provider == "local")
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:1b"  # mistral, neural-chat, llama2, etc
    
    # Modelos
    embedding_model: str = "multilingual-e5-large-instruct"
    embedding_device: str = "cuda"  # cuda, cpu, ou auto
    embedding_batch_size: int = 2   # ajuste maior para GPU (ex.: 64-128)
    
    # RAG
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_documents: int = 10
    temperature: float = 0.3
    max_tokens: int = 1024
    
    # Paths
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    vectorstore_dir: str = "data/vectorstore"
    
    # Tesseract
    tesseract_path: Optional[str] = None
    
    # Logging
    debug: bool = False
    log_level: str = "INFO"
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Instância global de configurações
settings = Settings()

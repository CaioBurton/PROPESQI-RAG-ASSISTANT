"""
Abstração para LLM local ou remota (Google Gemini).
Suporta Ollama local e Google Gemini via API.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional
import os

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Interface abstrata para providers de LLM."""
    
    @abstractmethod
    def invoke(self, messages: list[BaseMessage]) -> str:
        """Invoca a LLM com as mensagens fornecidas."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Retorna o nome do modelo."""
        pass


class OllamaLLMProvider(LLMProvider):
    """Provider para Ollama (LLM local)."""
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "mistral",
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ):
        """
        Inicializa o provider Ollama.
        
        Args:
            base_url: URL base do servidor Ollama
            model: Nome do modelo Ollama (mistral, neural-chat, llama2, etc)
            temperature: Temperatura para geração
            max_tokens: Número máximo de tokens
        """
        from langchain_community.llms import Ollama
        
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        logger.info(f"Inicializando Ollama: {model} em {base_url}")
        
        try:
            self.llm = Ollama(
                base_url=base_url,
                model=model,
                temperature=temperature,
            )
            logger.info(f"Ollama iniciado com sucesso: {model}")
        except Exception as e:
            logger.error(f"Erro ao conectar ao Ollama: {e}")
            logger.error(f"Verifique se o Ollama está rodando em {base_url}")
            raise
    
    def invoke(self, messages: list[BaseMessage]) -> str:
        """Invoca o modelo Ollama."""
        # Combina as mensagens em um prompt
        prompt = self._format_messages(messages)
        return self.llm.invoke(prompt)
    
    def get_name(self) -> str:
        """Retorna o nome do modelo."""
        return f"Ollama ({self.model})"
    
    @staticmethod
    def _format_messages(messages: list[BaseMessage]) -> str:
        """Formata mensagens para prompt único."""
        formatted = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted.append(f"System: {msg.content}")
            elif isinstance(msg, HumanMessage):
                formatted.append(f"User: {msg.content}")
            else:
                formatted.append(msg.content)
        return "\n".join(formatted)


class GeminiLLMProvider(LLMProvider):
    """Provider para Google Gemini (API remota)."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ):
        """
        Inicializa o provider Google Gemini.
        
        Args:
            api_key: Chave da API do Google
            model_name: Nome do modelo Gemini
            temperature: Temperatura para geração
            max_tokens: Número máximo de tokens
        """
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Obtém API key do parâmetro ou variável de ambiente
        if api_key is None:
            api_key = os.getenv("GOOGLE_API_KEY")
        
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY não encontrado. "
                "Configure como parâmetro ou variável de ambiente."
            )
        
        logger.info(f"Inicializando modelo Google Gemini: {model_name}")
        
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_tokens
        )
        
        logger.info(f"Gemini iniciado com sucesso: {model_name}")
    
    def invoke(self, messages: list[BaseMessage]) -> str:
        """Invoca o modelo Gemini."""
        response = self.llm.invoke(messages)
        return response.content
    
    def get_name(self) -> str:
        """Retorna o nome do modelo."""
        return f"Google Gemini ({self.model_name})"


def create_llm_provider(
    provider: str = "local",
    **kwargs
) -> LLMProvider:
    """
    Factory para criar o provider de LLM apropriado.
    
    Args:
        provider: Tipo de provider ("local" para Ollama ou "gemini")
        **kwargs: Argumentos específicos do provider
        
    Returns:
        Instância de LLMProvider
        
    Examples:
        # Local
        llm = create_llm_provider(
            "local",
            base_url="http://localhost:11434",
            model="mistral"
        )
        
        # Gemini
        llm = create_llm_provider(
            "gemini",
            api_key="sk-...",
            model_name="gemini-2.5-flash"
        )
    """
    if provider.lower() == "local":
        return OllamaLLMProvider(**kwargs)
    elif provider.lower() == "gemini":
        return GeminiLLMProvider(**kwargs)
    else:
        raise ValueError(f"Provider desconhecido: {provider}")

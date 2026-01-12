"""
Endpoint do chat.
Processa perguntas e retorna respostas com referências.
"""

import logging
from typing import List, Optional
from pydantic import BaseModel

from fastapi import APIRouter, HTTPException, Depends

from ..rag.chain import RAGChain
from ..config import settings
from ..rag.vectorstore import FAISSVectorStore
from ..rag.embeddings import EmbeddingsGenerator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    """Request de chat."""
    question: str
    top_k: int = settings.top_k_documents


class SourceReference(BaseModel):
    """Referência a um documento usado."""
    doc_id: str
    filename: str
    tipo_documento: str
    ano: int
    fonte: str


class ChatResponse(BaseModel):
    """Response do chat."""
    answer: str
    sources: List[SourceReference]
    num_documents_used: int


async def chat_endpoint(
    request: ChatRequest,
    rag_chain: RAGChain
) -> ChatResponse:
    """
    Endpoint de chat.
    
    Args:
        request: ChatRequest com pergunta
        rag_chain: Instância do RAG chain
        
    Returns:
        ChatResponse com resposta e referências
    """
    try:
        if not request.question or len(request.question.strip()) == 0:
            raise HTTPException(
                status_code=400,
                detail="Pergunta vazia"
            )
        
        logger.info(f"Chat request: {request.question[:100]}...")
        
        # Atualiza top_k do RAG chain, limitando ao máximo configurado
        rag_chain.top_k = min(request.top_k, settings.top_k_documents)
        
        # Processa query
        result = rag_chain.query(request.question)
        
        # Formata response
        sources = [
            SourceReference(**source) for source in result["sources"]
        ]
        
        return ChatResponse(
            answer=result["answer"],
            sources=sources,
            num_documents_used=result["num_documents_used"]
        )
    
    except HTTPException as e:
        logger.error(f"HTTPException no chat: {e.detail}")
        raise
    
    except Exception as e:
        logger.error(f"Erro no chat endpoint: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao processar pergunta: {str(e)}"
        )

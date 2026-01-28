"""
Aplicação FastAPI principal.
"""

import logging
from pathlib import Path
from contextlib import asynccontextmanager
import os
import tempfile
import shutil

from fastapi import FastAPI, Depends, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from . import chat as chat_api, admin
from ..config import settings
from ..rag.chain import RAGChain
from ..rag.vectorstore import FAISSVectorStore
from ..rag.embeddings import EmbeddingsGenerator
from ..rag.loader import DocumentLoader
from ..rag.splitter import DocumentSplitter

# Carrega variáveis de ambiente
load_dotenv()

# Configura logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Variáveis globais
rag_chain = None
vectorstore = None
embeddings_gen = None
data_dir = "data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia o ciclo de vida da aplicação."""
    global rag_chain, vectorstore, embeddings_gen
    
    # Startup
    logger.info("Iniciando aplicação...")
    logger.info(f"LLM Provider: {settings.llm_provider}")
    
    try:
        # Diretório de dados
        data_dir = "data"
        vectorstore_path = Path(data_dir) / "vectorstore"
        
        # Inicializa embeddings
        embeddings_gen = EmbeddingsGenerator(
            model_name=settings.embedding_model,
            device=settings.embedding_device
        )
        
        # Inicializa vectorstore
        vectorstore = FAISSVectorStore(
            index_path=str(vectorstore_path),
            embedding_dim=embeddings_gen.get_embedding_dim()
        )
        
        # Configuração da LLM baseada no provider
        if settings.llm_provider == "local":
            logger.info("Usando LLM Local (Ollama)")
            llm_config = {
                "base_url": settings.ollama_base_url,
                "model": settings.ollama_model,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens
            }
        else:
            logger.info("Usando Google Gemini")
            llm_config = {
                "api_key": settings.google_api_key,
                "model_name": settings.gemini_model,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens
            }
        
        # Inicializa RAG chain
        rag_chain = RAGChain(
            vectorstore=vectorstore,
            embeddings_generator=embeddings_gen,
            llm_provider=settings.llm_provider,
            llm_config=llm_config,
            top_k=settings.top_k_documents,
        )
        # ✅ Disponibiliza no estado da app
        app.state.rag_chain = rag_chain
        app.state.vectorstore = vectorstore
        app.state.embeddings_gen = embeddings_gen

        yield
    finally:
        pass


# Cria aplicação FastAPI
app = FastAPI(
    title="Assistente RAG — Pró-Reitoria de Pesquisa e Inovação (PROPESQI/UFPI)",
    description="Assistente Virtual Institucional com RAG da Pró-Reitoria de Pesquisa e Inovação (PROPESQI/UFPI)",
    version="0.1.0",
    lifespan=lifespan
)

app.include_router(chat_api.router)
app.include_router(admin.router)


# Adiciona CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency para RAG chain
def get_rag_chain() -> RAGChain:
    """Retorna instância do RAG chain."""
    if rag_chain is None:
        raise RuntimeError("RAG chain não inicializado")
    return rag_chain


# Registra routers
@app.get("/")
async def root():
    """Endpoint raiz."""
    return {
        "name": "Assistente RAG — Pró-Reitoria de Pesquisa e Inovação (PROPESQI/UFPI) API",
        "version": "0.1.0",
        "description": "Assistente Virtual com Retrieval-Augmented Generation da Pró-Reitoria de Pesquisa e Inovação (PROPESQI/UFPI)",
        "endpoints": {
            "chat": "/api/chat",
            "upload": "/api/upload",
            "delete": "/api/delete/{doc_id}",
            "reindex": "/api/reindex",
            "stats": "/api/stats",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "ok",
        "rag_chain_ready": rag_chain is not None,
        "vectorstore_ready": vectorstore is not None
    }


@app.post("/api/chat")
async def chat(request: chat_api.ChatRequest, rag: RAGChain = Depends(get_rag_chain)):
    """Chat endpoint."""
    return await chat_api.chat_endpoint(request, rag)


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    doc_type: str = "documento",
    year: int = None,
    source_url: str = None
):
    """Upload document endpoint."""
    return await admin.upload_document(file, doc_type, year, source_url, data_dir)


@app.delete("/api/delete/{doc_id}")
async def delete(doc_id: str):
    """Delete document endpoint."""
    return await admin.delete_document(doc_id)


@app.post("/api/reindex")
async def reindex(request: admin.ReindexRequest):
    """Reindex endpoint."""
    return await admin.reindex_documents(request.from_scratch)


@app.get("/api/stats")
async def stats():
    """Get index statistics."""
    return await admin.get_index_stats()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

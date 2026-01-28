"""
Endpoints de administração para upload, exclusão e reindexação de documentos.
"""

import logging
from typing import List
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel

from ..rag.loader import DocumentLoader
from ..rag.splitter import DocumentSplitter
from ..rag.embeddings import EmbeddingsGenerator
from ..rag.vectorstore import FAISSVectorStore
from ..config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["admin"])

# Cache singleton para reutilizar o modelo de embeddings
_embeddings_gen_cache = None

def get_embeddings_generator(force_reload: bool = False) -> EmbeddingsGenerator:
    """Retorna gerador de embeddings com cache para evitar recarregar o modelo."""
    global _embeddings_gen_cache
    if _embeddings_gen_cache is None or force_reload:
        logger.info("Inicializando EmbeddingsGenerator (cache)")
        _embeddings_gen_cache = EmbeddingsGenerator(
            model_name=settings.embedding_model,
            device=settings.embedding_device
        )
    return _embeddings_gen_cache


class DocumentUploadRequest(BaseModel):
    """Request para upload de documento."""
    doc_type: str = "documento"
    year: int = None
    source_url: str = None


class ReindexRequest(BaseModel):
    """Request para reindexação."""
    from_scratch: bool = False


class DocumentResponse(BaseModel):
    """Response após operação."""
    success: bool
    message: str
    doc_id: str = None


class IndexStatsResponse(BaseModel):
    """Estatísticas do índice."""
    total_vectors: int
    embedding_dim: int
    total_chunks: int
    unique_documents: int
    documents: List[str]


async def upload_document(
    file: UploadFile = File(...),
    doc_type: str = "documento",
    year: int = None,
    source_url: str = None,
    data_dir: str = "data"
) -> DocumentResponse:
    """
    Upload de um documento PDF.
    
    Args:
        file: Arquivo PDF
        doc_type: Tipo de documento
        year: Ano do documento
        source_url: URL da fonte
        data_dir: Diretório de dados
        
    Returns:
        DocumentResponse
    """
    try:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(
                status_code=400,
                detail="Apenas arquivos PDF são aceitos"
            )
        
        # Salva arquivo
        raw_dir = Path(data_dir) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = raw_dir / file.filename
        contents = await file.read()
        
        with open(file_path, 'wb') as f:
            f.write(contents)
        
        logger.info(f"Arquivo salvo: {file_path}")
        
        # Carrega documento (configura Tesseract via settings)
        loader = DocumentLoader(
            tesseract_path=settings.tesseract_path
        )
        document = loader.load_document(
            str(file_path),
            doc_type=doc_type,
            year=year,
            source_url=source_url
        )
        
        # Divide em chunks
        splitter = DocumentSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_document(document)
        
        # Gera embeddings (reusa modelo via cache)
        embeddings_gen = get_embeddings_generator()
        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = embeddings_gen.encode(
            chunk_texts,
            batch_size=settings.embedding_batch_size
        )
        
        # Adiciona ao vectorstore
        vectorstore = FAISSVectorStore(
            index_path=str(Path(data_dir) / "vectorstore"),
            embedding_dim=embeddings_gen.get_embedding_dim()
        )
        vectorstore.add_chunks(chunks, embeddings)
        vectorstore.save()
        
        return DocumentResponse(
            success=True,
            message=f"Documento '{file.filename}' carregado com sucesso",
            doc_id=document["id"]
        )
    
    except Exception as e:
        logger.error(f"Erro ao fazer upload: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao fazer upload: {str(e)}"
        )


async def delete_document(
    doc_id: str,
    data_dir: str = "data"
) -> DocumentResponse:
    """
    Deleta um documento do índice.
    
    Args:
        doc_id: ID do documento a deletar
        data_dir: Diretório de dados
        
    Returns:
        DocumentResponse
    """
    try:
        vectorstore = FAISSVectorStore(
            index_path=str(Path(data_dir) / "vectorstore"),
            embedding_dim=EmbeddingsGenerator.AVAILABLE_MODELS[settings.embedding_model]["dim"]
        )
        
        # Verifica se documento existe
        all_docs = vectorstore.get_all_documents()
        if doc_id not in all_docs:
            raise HTTPException(
                status_code=404,
                detail=f"Documento '{doc_id}' não encontrado"
            )
        
        vectorstore.delete_by_doc_id(doc_id)
        vectorstore.save()
        
        logger.info(f"Documento deletado: {doc_id}")
        
        return DocumentResponse(
            success=True,
            message=f"Documento '{doc_id}' deletado com sucesso",
            doc_id=doc_id
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro ao deletar documento: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao deletar documento: {str(e)}"
        )


async def reindex_documents(
    from_scratch: bool = False,
    data_dir: str = "data"
) -> DocumentResponse:
    """
    Reindexar todos os documentos.
    
    Args:
        from_scratch: Se deve reconstruir do zero
        data_dir: Diretório de dados
        
    Returns:
        DocumentResponse
    """
    try:
        raw_dir = Path(data_dir) / "raw"
        
        if not raw_dir.exists():
            raise HTTPException(
                status_code=400,
                detail="Nenhum documento para indexar"
            )
        
        logger.info(f"Iniciando reindexação (from_scratch={from_scratch})")
        
        # Carrega documentos (configura Tesseract via settings)
        loader = DocumentLoader(
            tesseract_path=settings.tesseract_path
        )
        documents = loader.load_documents_from_directory(
            str(raw_dir),
            recursive=False
        )
        
        if not documents:
            raise HTTPException(
                status_code=400,
                detail="Nenhum documento encontrado"
            )
        
        # Divide em chunks
        splitter = DocumentSplitter(chunk_size=1000, chunk_overlap=200)
        all_chunks = splitter.split_documents(documents)
        
        # Gera embeddings (reusa modelo via cache)
        embeddings_gen = get_embeddings_generator()
        chunk_texts = [chunk.content for chunk in all_chunks]
        embeddings = embeddings_gen.encode(
            chunk_texts,
            batch_size=settings.embedding_batch_size
        )
        
        # Reconstrói vectorstore
        vectorstore_path = Path(data_dir) / "vectorstore"
        
        if from_scratch and vectorstore_path.exists():
            import shutil
            shutil.rmtree(vectorstore_path)
        
        vectorstore = FAISSVectorStore(
            index_path=str(vectorstore_path),
            embedding_dim=embeddings_gen.get_embedding_dim()
        )
        
        if from_scratch:
            vectorstore._create_new_index()
        
        vectorstore.add_chunks(all_chunks, embeddings)
        vectorstore.save()
        
        stats = vectorstore.get_stats()
        
        logger.info(f"Reindexação concluída: {stats}")
        
        return DocumentResponse(
            success=True,
            message=f"Reindexação concluída. {stats['total_vectors']} vetores indexados."
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro ao reindexar: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao reindexar: {str(e)}"
        )


async def get_index_stats(
    data_dir: str = "data"
) -> IndexStatsResponse:
    """
    Obtém estatísticas do índice.
    
    Args:
        data_dir: Diretório de dados
        
    Returns:
        IndexStatsResponse
    """
    try:
        vectorstore = FAISSVectorStore(
            index_path=str(Path(data_dir) / "vectorstore"),
            embedding_dim=768
        )
        
        stats = vectorstore.get_stats()
        documents = vectorstore.get_all_documents()
        
        return IndexStatsResponse(
            total_vectors=stats["total_vectors"],
            embedding_dim=stats["embedding_dim"],
            total_chunks=stats["total_chunks"],
            unique_documents=stats["unique_documents"],
            documents=documents
        )
    
    except Exception as e:
        logger.error(f"Erro ao obter estatísticas: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao obter estatísticas: {str(e)}"
        )

"""
Vector store usando FAISS para armazenamento e busca de embeddings.
Suporta persistência em disco e reindexação incremental.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import numpy as np
import pickle

try:
    import faiss
except ImportError:
    raise ImportError("faiss-cpu é necessário. Instale com: pip install faiss-cpu")

from .splitter import TextChunk

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """Vector store baseado em FAISS com persistência em disco."""
    
    def __init__(self, index_path: str, embedding_dim: int = 768):
        """
        Inicializa o vector store.
        
        Args:
            index_path: Caminho para salvar/carregar o índice
            embedding_dim: Dimensionalidade dos embeddings
        """
        self.index_path = Path(index_path)
        self.embedding_dim = embedding_dim
        self.index = None
        self.chunks_data = []  # Lista de chunks para rastreabilidade
        self.id_to_chunk = {}  # Mapeia índice FAISS para chunk
        
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Carrega índice existente ou cria um novo."""
        index_file = self.index_path / "faiss_index"
        metadata_file = self.index_path / "metadata.json"
        chunks_file = self.index_path / "chunks.pkl"
        
        if index_file.exists() and metadata_file.exists():
            try:
                logger.info("Carregando índice FAISS existente...")
                self.index = faiss.read_index(str(index_file))
                
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    self.id_to_chunk = json.load(f)
                
                if chunks_file.exists():
                    with open(chunks_file, 'rb') as f:
                        self.chunks_data = pickle.load(f)
                
                logger.info(f"Índice carregado com {self.index.ntotal} vetores")
            
            except Exception as e:
                logger.warning(f"Erro ao carregar índice: {e}. Criando novo índice...")
                self._create_new_index()
        else:
            self._create_new_index()
    
    def _create_new_index(self):
        """Cria um novo índice FAISS."""
        logger.info("Criando novo índice FAISS...")
        
        # Usa produto interno; embeddings são normalizados para efetuar similaridade coseno
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        self.chunks_data = []
        self.id_to_chunk = {}
    
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray) -> None:
        """
        Adiciona chunks e seus embeddings ao índice.
        
        Args:
            chunks: Lista de TextChunk
            embeddings: Array numpy com embeddings (shape: [n_chunks, embedding_dim])
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Número de chunks e embeddings não coincide")
        
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        # Normaliza para usar similaridade coseno com IndexFlatIP
        faiss.normalize_L2(embeddings)
        
        logger.info(f"Adicionando {len(chunks)} chunks ao índice...")
        
        # Obtém o ID inicial
        start_id = self.index.ntotal
        
        # Adiciona embeddings ao índice
        self.index.add(embeddings)
        
        # Armazena metadados dos chunks
        for i, chunk in enumerate(chunks):
            chunk_id = start_id + i
            
            # Serializa o chunk para armazenamento
            chunk_data = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "content": chunk.content,
                "start_pos": chunk.start_pos,
                "end_pos": chunk.end_pos,
                "page_number": chunk.page_number,
                "chunk_number": chunk.chunk_number,
                "metadata": chunk.metadata
            }
            
            self.chunks_data.append(chunk_data)
            self.id_to_chunk[str(chunk_id)] = chunk.chunk_id
        
        logger.info(f"Total de {self.index.ntotal} vetores no índice")
    
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Dict, float]]:
        """
        Busca os k chunks mais similares a um query embedding.
        
        Args:
            query_embedding: Embedding do query (shape: [embedding_dim])
            k: Número de resultados a retornar
            
        Returns:
            Lista de tuplas (chunk_data, distância)
        """
        # Verifica se o índice está vazio
        if self.index.ntotal == 0:
            logger.warning("Índice FAISS está vazio - nenhum documento foi indexado")
            return []
        
        if query_embedding.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Dimensionalidade do query ({query_embedding.shape[0]}) "
                f"não coincide com o índice ({self.embedding_dim})"
            )
        
        # Garante array 2D antes de normalizar
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        # Normaliza query para similaridade coseno
        faiss.normalize_L2(query_embedding)
        
        # Busca
        distances, indices = self.index.search(query_embedding, k=min(k, self.index.ntotal))
        
        results = []
        # distances é 2D: (1, k). Iterar na primeira linha.
        for idx, distance in zip(indices[0], distances[0]):
            if idx != -1:  # -1 indica resultado inválido
                chunk_data = self.chunks_data[idx]
                results.append((chunk_data, float(distance)))
        
        return results
    
    def delete_by_doc_id(self, doc_id: str) -> None:
        """
        Remove todos os chunks de um documento.
        
        Args:
            doc_id: ID do documento a remover
        """
        logger.info(f"Removendo documento: {doc_id}")
        
        # Encontra índices dos chunks do documento
        indices_to_remove = [
            i for i, chunk_data in enumerate(self.chunks_data)
            if chunk_data["doc_id"] == doc_id
        ]
        
        if not indices_to_remove:
            logger.warning(f"Documento {doc_id} não encontrado no índice")
            return
        
        # Remove chunks
        for i in sorted(indices_to_remove, reverse=True):
            del self.chunks_data[i]
        
        # Reconstrói o índice sem os chunks removidos
        self._rebuild_index()
        
        logger.info(f"Documento {doc_id} removido. Total de vetores: {self.index.ntotal}")
    
    def _rebuild_index(self) -> None:
        """Reconstrói o índice FAISS a partir dos dados atuais."""
        logger.info("Reconstruindo índice FAISS...")
        
        if not self.chunks_data:
            self._create_new_index()
            return
        
        # Extrai embeddings
        embeddings = []
        for chunk_data in self.chunks_data:
            # Recupera o embedding da posição original
            # Aqui assume que temos acesso aos embeddings através de alguma cache
            # Por enquanto, vamos reconstruir logicamente mantendo a ordem
            embeddings.append(None)  # Placeholder
        
        # Recria o índice
        self._create_new_index()
        self.id_to_chunk = {}
        
        # Nota: Este método requer uma forma de recuperar embeddings originais
        # Isso será melhorado na integração com chain.py
    
    def save(self) -> None:
        """Salva o índice em disco."""
        logger.info(f"Salvando índice em {self.index_path}...")
        
        try:
            # Salva índice FAISS
            index_file = self.index_path / "faiss_index"
            faiss.write_index(self.index, str(index_file))
            
            # Salva metadados
            metadata_file = self.index_path / "metadata.json"
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.id_to_chunk, f, ensure_ascii=False, indent=2)
            
            # Salva chunks
            chunks_file = self.index_path / "chunks.pkl"
            with open(chunks_file, 'wb') as f:
                pickle.dump(self.chunks_data, f)
            
            logger.info("Índice salvo com sucesso")
        
        except Exception as e:
            logger.error(f"Erro ao salvar índice: {e}")
            raise
    
    def get_stats(self) -> Dict:
        """Retorna estatísticas do índice."""
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "total_chunks": len(self.chunks_data),
            "unique_documents": len(set(c["doc_id"] for c in self.chunks_data))
        }
    
    def get_all_documents(self) -> List[str]:
        """Retorna lista de todos os doc_ids indexados."""
        return list(set(c["doc_id"] for c in self.chunks_data))

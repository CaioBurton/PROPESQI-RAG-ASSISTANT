"""
Gerador de embeddings usando sentence-transformers.
Cria embeddings locais multilíngues para o corpus.
"""

import logging
from typing import List, Optional
import numpy as np
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("sentence-transformers é necessário. Instale com: pip install sentence-transformers")

logger = logging.getLogger(__name__)


class EmbeddingsGenerator:
    """Gerador de embeddings locais usando sentence-transformers."""
    
    # Modelos disponíveis e seus tamanhos de embedding
    AVAILABLE_MODELS = {
        "multilingual-e5-large-instruct": {
            "name": "intfloat/multilingual-e5-large-instruct",
            "dim": 1024,
            "description": "Modelo E5 multilíngue otimizado para instruções (RECOMENDADO para RAG e busca semântica)"
        },
        "multilingual-e5-large": {
            "name": "intfloat/multilingual-e5-large",
            "dim": 1024,
            "description": "Modelo E5 multilíngue base - bom para tarefas gerais"
        },
        "multilingual": {
            "name": "sentence-transformers/distiluse-base-multilingual-cased-v2",
            "dim": 768,
            "description": "Model multilíngue otimizado para múltiplos idiomas"
        },
        "portuguese": {
            "name": "intfloat/multilingual-e5-large-instruct",
            "dim": 1024,
            "description": "Alias para multilingual-e5-large-instruct (compatibilidade)"
        },
        "small": {
            "name": "all-MiniLM-L6-v2",
            "dim": 384,
            "description": "Modelo pequeno e rápido (menor precisão)"
        }
    }
    
    def __init__(
        self,
        model_name: str = "multilingual-e5-large-instruct",
        device: str = "cuda",
        cache_folder: Optional[str] = None
    ):
        """
        Inicializa o gerador de embeddings.
        
        Args:
            model_name: Nome do modelo a usar (multilingual-e5-large, multilingual, small)
            device: Dispositivo para computação (cuda, cpu, auto)
            cache_folder: Pasta para cache dos modelos
        """
        # Auto-detect GPU ou força CUDA
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except:
                device = "cpu"
        elif device == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    logger.warning("CUDA não disponível, usando CPU")
                    device = "cpu"
                else:
                    logger.info(f"GPU detectada: {torch.cuda.get_device_name(0)}")
            except:
                logger.warning("PyTorch não encontrado, usando CPU")
                device = "cpu"
        
        if model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Modelo inválido: {model_name}. "
                f"Opções: {', '.join(self.AVAILABLE_MODELS.keys())}"
            )
        
        self.model_name = model_name
        self.device = device
        
        model_info = self.AVAILABLE_MODELS[model_name]
        self.model_path = model_info["name"]
        self.embedding_dim = model_info["dim"]
        
        logger.info(f"Carregando modelo de embeddings: {self.model_name}")
        logger.info(f"Descrição: {model_info['description']}")
        logger.info(f"Dispositivo: {device.upper()}")
        logger.info(f"Dimensionalidade: {self.embedding_dim}")
        
        try:
            cache_args = {}
            if cache_folder:
                cache_args["cache_folder"] = cache_folder
            
            self.model = SentenceTransformer(self.model_path, device=device, **cache_args)
            logger.info(f"✅ Modelo carregado com sucesso")
        
        except Exception as e:
            logger.error(f"Erro ao carregar modelo de embeddings: {e}")
            raise
    
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Codifica textos em embeddings.
        
        Args:
            texts: Lista de textos para codificar
            batch_size: Tamanho do batch para processamento
            
        Returns:
            Array numpy com embeddings (shape: [n_texts, embedding_dim])
        """
        try:
            logger.info(f"Codificando {len(texts)} textos com batch_size={batch_size}...")
            
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            
            logger.info(f"✅ Embeddings gerados com shape: {embeddings.shape}")
            
            return embeddings
        
        except Exception as e:
            logger.error(f"Erro ao codificar textos: {e}")
            raise
    
    def encode_single(self, text: str) -> np.ndarray:
        """
        Codifica um único texto em embedding.
        
        Args:
            text: Texto para codificar
            
        Returns:
            Array numpy com embedding (shape: [embedding_dim])
        """
        embedding = self.model.encode(
            [text], 
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding[0]
    
    def similarity(self, embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        """
        Calcula similaridade coseno entre dois conjuntos de embeddings.
        
        Args:
            embeddings1: Array de embeddings (shape: [n1, embedding_dim])
            embeddings2: Array de embeddings (shape: [n2, embedding_dim])
            
        Returns:
            Matriz de similaridades (shape: [n1, n2])
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        return cosine_similarity(embeddings1, embeddings2)
    
    def get_embedding_dim(self) -> int:
        """Retorna a dimensionalidade dos embeddings."""
        return self.embedding_dim
    
    @staticmethod
    def get_available_models() -> dict:
        """Retorna dicionário com modelos disponíveis."""
        return EmbeddingsGenerator.AVAILABLE_MODELS
    
    def save_model(self, path: str):
        """
        Salva o modelo localmente.
        
        Args:
            path: Caminho para salvar o modelo
        """
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            self.model.save(path)
            logger.info(f"Modelo salvo em: {path}")
        except Exception as e:
            logger.error(f"Erro ao salvar modelo: {e}")
            raise

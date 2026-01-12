"""
Splitter de documentos com suporte a metadados.
Divide documentos em chunks mantendo informações de contexto.
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Representa um chunk de texto com metadados."""
    
    content: str
    chunk_id: str
    doc_id: str
    start_pos: int
    end_pos: int
    page_number: Optional[int] = None
    chunk_number: int = 0
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class DocumentSplitter:
    """Splitter de documentos em chunks com metadados."""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n\n"
    ):
        """
        Inicializa o splitter.
        
        Args:
            chunk_size: Tamanho máximo de cada chunk em caracteres
            chunk_overlap: Número de caracteres de sobreposição entre chunks
            separator: Separador preferido para dividir o texto
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
    
    def split_document(self, document: Dict) -> List[TextChunk]:
        """
        Divide um documento em chunks.
        
        Args:
            document: Dicionário com 'id', 'content' e 'metadata'
            
        Returns:
            Lista de chunks com metadados
        """
        doc_id = document["id"]
        content = document["content"]
        doc_metadata = document.get("metadata", {})
        
        logger.info(f"Dividindo documento: {doc_id}")
        
        # Tenta dividir pelo separador preferido primeiro
        chunks = self._split_by_separator(content)
        
        # Se os chunks ainda forem muito grandes, divide novamente
        if any(len(chunk) > self.chunk_size for chunk in chunks):
            chunks = self._refine_chunks(chunks)
        
        # Cria objetos TextChunk
        text_chunks = []
        start_pos = 0
        chunk_number = 0
        
        for chunk_content in chunks:
            end_pos = start_pos + len(chunk_content)
            chunk_id = f"{doc_id}_chunk_{chunk_number:03d}"
            
            # Propaga metadados do documento
            chunk_metadata = doc_metadata.copy()
            chunk_metadata["tamanho_chunk"] = len(chunk_content)
            
            text_chunk = TextChunk(
                content=chunk_content,
                chunk_id=chunk_id,
                doc_id=doc_id,
                start_pos=start_pos,
                end_pos=end_pos,
                chunk_number=chunk_number,
                metadata=chunk_metadata
            )
            
            text_chunks.append(text_chunk)
            chunk_number += 1
            start_pos = end_pos - self.chunk_overlap
        
        logger.info(f"Documento {doc_id} dividido em {len(text_chunks)} chunks")
        
        return text_chunks
    
    def _split_by_separator(self, text: str) -> List[str]:
        """
        Divide o texto pelo separador preferido.
        
        Args:
            text: Texto a dividir
            
        Returns:
            Lista de strings
        """
        if self.separator not in text:
            return [text]
        
        splits = text.split(self.separator)
        
        # Reagrupa splits pequenos
        good_splits = []
        separator_len = len(self.separator)
        
        good_split = ""
        for s in splits:
            if len(good_split) + len(s) + separator_len <= self.chunk_size:
                good_split += s + self.separator
            else:
                if good_split:
                    good_splits.append(good_split.rstrip(self.separator))
                good_split = s + self.separator
        
        if good_split:
            good_splits.append(good_split.rstrip(self.separator))
        
        return [s for s in good_splits if s]
    
    def _refine_chunks(self, chunks: List[str]) -> List[str]:
        """
        Refina chunks que ainda são muito grandes.
        
        Args:
            chunks: Lista de chunks
            
        Returns:
            Lista de chunks refinados
        """
        refined = []
        
        for chunk in chunks:
            if len(chunk) <= self.chunk_size:
                refined.append(chunk)
            else:
                # Divide por pontos finais
                sub_chunks = self._split_by_sentences(chunk)
                refined.extend(sub_chunks)
        
        return refined
    
    def _split_by_sentences(self, text: str) -> List[str]:
        """
        Divide texto por sentenças.
        
        Args:
            text: Texto a dividir
            
        Returns:
            Lista de strings
        """
        import re
        
        # Padrão para detectar fim de sentença em português
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        good_splits = []
        good_split = ""
        
        for sentence in sentences:
            if len(good_split) + len(sentence) + 1 <= self.chunk_size:
                good_split += sentence + " "
            else:
                if good_split:
                    good_splits.append(good_split.strip())
                good_split = sentence + " "
        
        if good_split:
            good_splits.append(good_split.strip())
        
        return [s for s in good_splits if s]
    
    def split_documents(self, documents: List[Dict]) -> List[TextChunk]:
        """
        Divide múltiplos documentos.
        
        Args:
            documents: Lista de documentos
            
        Returns:
            Lista de todos os chunks
        """
        all_chunks = []
        
        for document in documents:
            chunks = self.split_document(document)
            all_chunks.extend(chunks)
        
        logger.info(f"Total de {len(all_chunks)} chunks criados")
        
        return all_chunks

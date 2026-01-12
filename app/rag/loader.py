"""
Carregador de documentos PDF.
Responsável por ler PDFs e aplicar OCR quando necessário.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import json
from datetime import datetime

from .ocr import OCRProcessor, clean_text

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Carregador de documentos PDF."""
    
    def __init__(self, tesseract_path: Optional[str] = None, poppler_path: Optional[str] = None):
        """
        Inicializa o carregador de documentos.
        
        Args:
            tesseract_path: Caminho para o executável do Tesseract (opcional)
            poppler_path: Caminho para os binários do Poppler (opcional)
        """
        self.ocr_processor = OCRProcessor(tesseract_path, poppler_path)
        self.loaded_documents = []
    
    def load_document(
        self,
        file_path: str,
        doc_type: str = "documento",
        year: Optional[int] = None,
        source_url: Optional[str] = None
    ) -> Dict:
        """
        Carrega um documento PDF.
        
        Args:
            file_path: Caminho do arquivo PDF
            doc_type: Tipo de documento (edital, resolução, portaria, relatório)
            year: Ano do documento (extraído automaticamente se não informado)
            source_url: URL da fonte do documento
            
        Returns:
            Dicionário com metadados e conteúdo do documento
        """
        try:
            path = Path(file_path)
            
            if not path.exists():
                raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
            
            if not path.suffix.lower() == '.pdf':
                raise ValueError(f"Arquivo deve ser PDF: {file_path}")
            
            logger.info(f"Carregando documento: {path.name}")
            
            # Extrai texto do PDF
            text = self.ocr_processor.process_pdf(file_path)
            text = clean_text(text)
            
            # Cria metadados
            doc_id = path.stem  # Nome do arquivo sem extensão
            metadata = {
                "doc_id": doc_id,
                "filename": path.name,
                "tipo_documento": doc_type,
                "ano": year or self._extract_year_from_text(text),
                "fonte": source_url or f"upload://{path.name}",
                "data_carregamento": datetime.now().isoformat(),
                "tamanho_caracteres": len(text)
            }
            
            document = {
                "id": doc_id,
                "content": text,
                "metadata": metadata
            }
            
            self.loaded_documents.append(document)
            logger.info(f"Documento carregado com sucesso: {doc_id}")
            
            return document
        
        except Exception as e:
            logger.error(f"Erro ao carregar documento: {e}")
            raise
    
    def load_documents_from_directory(
        self,
        directory: str,
        doc_type: str = "documento",
        recursive: bool = False
    ) -> List[Dict]:
        """
        Carrega todos os PDFs de um diretório.
        
        Args:
            directory: Caminho do diretório
            doc_type: Tipo de documento
            recursive: Se deve buscar em subdiretórios
            
        Returns:
            Lista de documentos carregados
        """
        path = Path(directory)
        
        if not path.is_dir():
            raise NotADirectoryError(f"Diretório não encontrado: {directory}")
        
        pattern = "**/*.pdf" if recursive else "*.pdf"
        pdf_files = list(path.glob(pattern))
        
        logger.info(f"Encontrados {len(pdf_files)} arquivos PDF")
        
        documents = []
        for pdf_file in pdf_files:
            try:
                doc = self.load_document(str(pdf_file), doc_type=doc_type)
                documents.append(doc)
            except Exception as e:
                logger.error(f"Erro ao processar {pdf_file}: {e}")
                continue
        
        return documents
    
    @staticmethod
    def _extract_year_from_text(text: str) -> Optional[int]:
        """
        Tenta extrair o ano do texto do documento.
        
        Args:
            text: Texto do documento
            
        Returns:
            Ano encontrado ou None
        """
        import re
        
        # Procura por padrão de ano (1900-2100)
        match = re.search(r'\b(19|20)\d{2}\b', text)
        
        if match:
            year = int(match.group(0))
            if 1900 <= year <= 2100:
                return year
        
        return None
    
    def get_loaded_documents(self) -> List[Dict]:
        """Retorna lista de documentos carregados."""
        return self.loaded_documents
    
    def clear(self):
        """Limpa a lista de documentos carregados."""
        self.loaded_documents.clear()

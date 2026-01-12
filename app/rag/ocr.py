"""
OCR processor for scanned PDFs using Tesseract.
Detecta se um PDF é scaneado e aplica OCR se necessário.
"""

import logging
from pathlib import Path
from typing import Optional
import io

import pytesseract
from pdf2image import convert_from_path, convert_from_bytes
from PIL import Image
import PyPDF2
import platform
import os

logger = logging.getLogger(__name__)


class OCRProcessor:
    """Processador OCR para PDFs escaneados."""
    
    def __init__(self, tesseract_path: Optional[str] = None, poppler_path: Optional[str] = None):
        """
        Inicializa o processador OCR.
        
        Args:
            tesseract_path: Caminho para o executável do Tesseract (opcional)
            poppler_path: Caminho para o binário do Poppler (opcional, Windows)
        """
        # Configura Tesseract
        if tesseract_path:
            pytesseract.pytesseract.pytesseract_cmd = tesseract_path
        elif platform.system() == 'Windows':
            # Auto-detectar Tesseract no Windows
            possible_paths = [
                r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    logger.info(f"Tesseract configurado em: {path}")
                    break

        # Configura Poppler (para pdf2image)
        self.poppler_path = poppler_path
        if platform.system() == 'Windows' and not self.poppler_path:
            # Se não foi passado, tenta usar variável de ambiente
            env_poppler = os.environ.get('POPPLER_PATH')
            if env_poppler and os.path.exists(env_poppler):
                self.poppler_path = env_poppler
                logger.info(f"Poppler configurado via env POPPLER_PATH: {self.poppler_path}")
            else:
                logger.warning("Poppler não configurado. Defina settings.poppler_path ou env POPPLER_PATH. pdf2image requer Poppler no Windows.")
    
    def is_scanned_pdf(self, pdf_path: str) -> bool:
        """
        Detecta se um PDF é escaneado (sem texto extraível).
        
        Args:
            pdf_path: Caminho do arquivo PDF
            
        Returns:
            True se é PDF escaneado, False se tem texto extraível
        """
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # Tenta extrair texto das primeiras 5 páginas
                text_found = False
                for i, page in enumerate(pdf_reader.pages[:min(5, len(pdf_reader.pages))]):
                    text = page.extract_text().strip()
                    if text and len(text) > 100:  # Se encontrou bastante texto
                        text_found = True
                        break
                
                return not text_found
        
        except Exception as e:
            logger.warning(f"Erro ao detectar se PDF é escaneado: {e}")
            return False
    
    def extract_text_with_ocr(self, pdf_path: str, language: str = 'por+eng') -> str:
        """
        Extrai texto de PDF escaneado usando OCR.
        
        Args:
            pdf_path: Caminho do arquivo PDF
            language: Idioma(s) para OCR (padrão: português + inglês)
            
        Returns:
            Texto extraído do PDF
        """
        try:
            logger.info(f"Aplicando OCR ao PDF: {pdf_path}")
            
            # Converte PDF para imagens (Poppler necessário no Windows)
            convert_kwargs = {}
            if self.poppler_path:
                convert_kwargs["poppler_path"] = self.poppler_path

            images = None
            try:
                images = convert_from_path(pdf_path, **convert_kwargs)
            except Exception as e:
                logger.warning(f"Falha ao converter com pdf2image: {e}. Tentando fallback com PyMuPDF...")
                # Fallback com PyMuPDF (fitz)
                try:
                    images = self._render_images_with_pymupdf(pdf_path)
                except Exception as fe:
                    logger.error(f"Fallback PyMuPDF falhou: {fe}")
                    raise
            
            extracted_text = []
            for i, image in enumerate(images):
                logger.info(f"Processando página {i+1}/{len(images)}")
                try:
                    # Aplica OCR à imagem
                    text = pytesseract.image_to_string(image, lang=language)
                    extracted_text.append(text)
                except Exception as e:
                    logger.error(f"Erro ao processar página {i+1}: {e}")
                    continue
            
            return "\n\n".join(extracted_text)
        
        except Exception as e:
            if "poppler" in str(e).lower():
                logger.error("Erro ao extrair texto com OCR: Poppler não encontrado e fallback falhou. Instale o Poppler ou o pacote PyMuPDF.")
            else:
                logger.error(f"Erro ao extrair texto com OCR: {e}")
            raise

    def _render_images_with_pymupdf(self, pdf_path: str, dpi: int = 200):
        """
        Renderiza páginas de um PDF em imagens usando PyMuPDF (fitz), evitando Poppler.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise RuntimeError("PyMuPDF (fitz) não está instalado. Instale com 'pip install pymupdf'.")

        doc = fitz.open(pdf_path)
        images = []
        try:
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            for page in doc:
                pix = page.get_pixmap(matrix=mat)
                mode = "RGBA" if pix.alpha else "RGB"
                img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                images.append(img)
        finally:
            doc.close()
        return images
    
    def extract_text_normal(self, pdf_path: str) -> str:
        """
        Extrai texto de PDF com texto nativo (não escaneado).
        
        Args:
            pdf_path: Caminho do arquivo PDF
            
        Returns:
            Texto extraído do PDF
        """
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                extracted_text = []
                
                for i, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        extracted_text.append(text)
                
                return "\n\n".join(extracted_text)
        
        except Exception as e:
            logger.error(f"Erro ao extrair texto do PDF: {e}")
            raise
    
    def process_pdf(self, pdf_path: str) -> str:
        """
        Processa um PDF, detectando se é escaneado e aplicando OCR se necessário.
        
        Args:
            pdf_path: Caminho do arquivo PDF
            
        Returns:
            Texto extraído do PDF
        """
        logger.info(f"Iniciando processamento do PDF: {pdf_path}")
        
        is_scanned = self.is_scanned_pdf(pdf_path)
        
        if is_scanned:
            logger.info("PDF detectado como escaneado. Aplicando OCR...")
            text = self.extract_text_with_ocr(pdf_path)
        else:
            logger.info("PDF detectado como texto nativo. Extraindo texto diretamente...")
            text = self.extract_text_normal(pdf_path)
        
        return text


def clean_text(text: str) -> str:
    """
    Limpa texto extraído removendo caracteres desnecessários.
    
    Args:
        text: Texto bruto
        
    Returns:
        Texto limpo
    """
    # Remove múltiplos espaços em branco
    text = " ".join(text.split())
    
    # Remove linhas vazias múltiplas
    lines = text.split('\n')
    lines = [line.strip() for line in lines if line.strip()]
    text = '\n'.join(lines)
    
    return text

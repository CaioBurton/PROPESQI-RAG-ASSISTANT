# PROPESQI RAG Assistant

Assistente virtual com Retrieval-Augmented Generation (RAG) para consultar documentos institucionais. Backend em FastAPI, frontend em Streamlit, embeddings locais com intfloat/multilingual-e5-large.

## Requisitos
- Python 3.10+
- Tesseract OCR (opcional, para PDFs escaneados)
- Poppler (opcional, melhora conversão de PDF em imagem no Windows) ou PyMuPDF (fallback já incluído)

## Configuração
1. Crie o ambiente:
```bash
python -m venv venv
./venv/Scripts/activate  # Windows
pip install -r requirements.txt
```
2. Configure variáveis:
```bash
copy .env.example .env  # Windows
# Edite .env e adicione GOOGLE_API_KEY (se usar Gemini)
```
3. Diretórios de dados:
```bash
mkdir -p data/raw data/processed data/vectorstore
```

## Execução
- Backend (FastAPI):
```bash
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```
- Frontend (Streamlit):
```bash
streamlit run app/ui/streamlit_app.py
```

## Upload e Chat
- Upload: aba “📤 Upload de Documentos” na UI
- Chat: aba “💬 Chat”; ajuste o top‑k conforme necessário

## Notas de Quota/Desempenho
- gemini-2.5-flash-lite reduz custo/latência
- top_k_documents=3 e max_tokens=512 por padrão
- Embeddings locais (E5‑large) evitam consumo de APIs externas

## Troubleshooting
- Poppler ausente no Windows: o OCR usa fallback PyMuPDF automaticamente
- Tesseract ausente: PDFs escaneados não terão texto até instalar Tesseract

## Licença
Uso interno acadêmico; ajuste conforme necessidade.

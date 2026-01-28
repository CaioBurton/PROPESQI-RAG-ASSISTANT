# PROPESQI RAG Assistant

Assistente virtual com Retrieval-Augmented Generation (RAG) para consultar documentos institucionais. Backend em FastAPI, frontend em Streamlit, embeddings locais com intfloat/multilingual-e5-large.

## Requisitos
- Python 3.10+
- Tesseract OCR (opcional, para PDFs escaneados)
- PyMuPDF (incluído, para conversão de PDF em imagem)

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
## Aceleração por GPU (Embeddings)
Para acelerar a geração de embeddings com GPU (CUDA):

- No arquivo de configuração, o dispositivo já está como `cuda` por padrão (`settings.embedding_device = "cuda"`). Você também pode usar `"auto"` para detecção automática.
- Ajuste o tamanho de lote para melhor throughput na GPU em `settings.embedding_batch_size` (ex.: 64–128).

Instalação do PyTorch com CUDA (Windows):

1) Verifique sua versão suportada em https://pytorch.org/get-started/locally/
2) Exemplo (CUDA 12.1):
```powershell
# Dentro do seu venv
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

Validação rápida:
```powershell
python - << 'PY'
import torch
print('CUDA disponível:', torch.cuda.is_available())
if torch.cuda.is_available():
	print('GPU:', torch.cuda.get_device_name(0))
PY
```

Observações:
- O projeto usa `sentence-transformers` e já passa `device='cuda'` quando disponível.
- FAISS permanece em CPU (faiss-cpu) — a aceleração principal aqui é no cálculo dos embeddings.
- Se `torch.cuda.is_available()` retornar False, instale o PyTorch com CUDA apropriado ao seu driver/NVIDIA e versão do Python.

## Upload e Chat
- Upload: aba “📤 Upload de Documentos” na UI
- Chat: aba “💬 Chat”; ajuste o top‑k conforme necessário

## Notas de Quota/Desempenho
- gemini-2.5-flash-lite reduz custo/latência
- top_k_documents=3 e max_tokens=512 por padrão
- Embeddings locais (E5‑large) evitam consumo de APIs externas

## Troubleshooting
- Tesseract ausente: PDFs escaneados não terão texto até instalar Tesseract

## Licença
Uso interno acadêmico; ajuste conforme necessidade.

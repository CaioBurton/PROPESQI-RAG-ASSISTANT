# Script de instalação para PROPESQI RAG

Write-Host "🔧 Ativando ambiente virtual..." -ForegroundColor Cyan
& ".\venv\Scripts\Activate.ps1"

Write-Host "📦 Instalando dependências..." -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "`n✅ Instalação concluída!" -ForegroundColor Green
Write-Host "Execute 'python test_setup.py' para validar" -ForegroundColor Yellow

#!/usr/bin/env python
"""
Script para inicializar o projeto PROPESQI RAG Assistant.
Prepara o ambiente e inicia os serviços necessários.
"""

import os
import sys
import subprocess
import time
from pathlib import Path
import platform


def check_python_version():
    """Verifica se a versão do Python é suficiente."""
    if sys.version_info < (3, 10):
        print("❌ Erro: Python 3.10+ é necessário")
        print(f"   Versão atual: {sys.version}")
        sys.exit(1)
    
    print(f"✅ Python {sys.version.split()[0]} detectado")


def check_env_file():
    """Verifica se arquivo .env existe."""
    if not Path(".env").exists():
        print("⚠️  Arquivo .env não encontrado")
        
        # Cria a partir do exemplo
        if Path(".env.example").exists():
            print("   Criando .env a partir de .env.example...")
            Path(".env").write_text(Path(".env.example").read_text())
            print("✅ .env criado. Adicione sua GOOGLE_API_KEY!")
        else:
            print("❌ Arquivo .env.example não encontrado")
            sys.exit(1)
    else:
        print("✅ Arquivo .env encontrado")


def check_tesseract():
    """Verifica se Tesseract OCR está instalado."""
    try:
        result = subprocess.run(
            ["tesseract", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            print("✅ Tesseract OCR detectado")
            return True
    except FileNotFoundError:
        pass
    
    print("⚠️  Tesseract OCR não detectado no PATH")
    print("   Instruções de instalação:")
    
    system = platform.system()
    if system == "Windows":
        print("   - Download: https://github.com/UB-Mannheim/tesseract/wiki")
        print("   - Instale e adicione ao PATH: C:\\Program Files\\Tesseract-OCR")
    elif system == "Darwin":  # macOS
        print("   - Execute: brew install tesseract")
    else:  # Linux
        print("   - Execute: sudo apt-get install tesseract-ocr")
    
    return False


def create_data_directories():
    """Cria diretórios de dados necessários."""
    dirs = [
        "data/raw",
        "data/processed",
        "data/vectorstore"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("✅ Diretórios de dados criados")


def show_menu():
    """Mostra menu de opções."""
    print("\n" + "="*60)
    print("PROPESQI RAG Assistant - Menu de Inicialização")
    print("="*60)
    print("\nEscolha uma opção:")
    print("1 - Instalar/atualizar dependências")
    print("2 - Iniciar apenas o Backend (FastAPI)")
    print("3 - Iniciar apenas o Frontend (Streamlit)")
    print("4 - Iniciar ambos (Backend + Frontend)")
    print("5 - Verificar saúde da aplicação")
    print("0 - Sair")
    print("-"*60)


def install_requirements():
    """Instala dependências do projeto."""
    print("\n📦 Instalando dependências...")
    
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            check=True
        )
        print("✅ Dependências instaladas com sucesso")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Erro ao instalar dependências: {e}")
        return False


def start_backend():
    """Inicia o servidor FastAPI."""
    print("\n🚀 Iniciando Backend (FastAPI)...")
    print("   URL: http://localhost:8000")
    print("   Docs: http://localhost:8000/docs")
    print("   ReDoc: http://localhost:8000/redoc")
    print("\n   Pressione Ctrl+C para parar\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "app.api.main:app",
            "--reload",
            "--host", "0.0.0.0",
            "--port", "8000"
        ])
    except KeyboardInterrupt:
        print("\n\n✋ Backend parado")


def start_frontend():
    """Inicia o Streamlit."""
    print("\n🚀 Iniciando Frontend (Streamlit)...")
    print("   URL: http://localhost:8501")
    print("\n   Pressione Ctrl+C para parar\n")
    
    try:
        subprocess.run([
            "streamlit", "run",
            "app/ui/streamlit_app.py"
        ])
    except FileNotFoundError:
        print("❌ Streamlit não encontrado. Execute: pip install streamlit")
    except KeyboardInterrupt:
        print("\n\n✋ Frontend parado")


def start_both():
    """Inicia Backend e Frontend em paralelo."""
    import threading
    
    print("\n🚀 Iniciando Backend e Frontend...")
    print("\nBackend: http://localhost:8000")
    print("Frontend: http://localhost:8501")
    print("\nPressione Ctrl+C para parar\n")
    
    # Thread do backend
    backend_thread = threading.Thread(target=start_backend, daemon=True)
    backend_thread.start()
    
    # Aguarda o backend iniciar
    time.sleep(5)
    
    # Thread do frontend
    frontend_thread = threading.Thread(target=start_frontend, daemon=True)
    frontend_thread.start()
    
    try:
        # Mantém as threads rodando
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n✋ Aplicação parada")


def check_health():
    """Verifica a saúde da aplicação."""
    import requests
    
    print("\n🔍 Verificando saúde da aplicação...")
    
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ API respondendo")
            
            if data.get("rag_chain_ready"):
                print("   ✅ RAG Chain pronto")
            else:
                print("   ❌ RAG Chain não pronto")
            
            if data.get("vectorstore_ready"):
                print("   ✅ Vector Store pronto")
            else:
                print("   ❌ Vector Store não pronto")
        else:
            print(f"❌ API retornou status {response.status_code}")
    
    except requests.exceptions.ConnectionError:
        print("❌ Não foi possível conectar à API")
        print("   Certifique-se de que o Backend está rodando")
    except Exception as e:
        print(f"❌ Erro ao verificar saúde: {e}")


def main():
    """Função principal."""
    # Verificações iniciais
    check_python_version()
    check_env_file()
    create_data_directories()
    
    tesseract_ok = check_tesseract()
    
    if not tesseract_ok:
        print("\n⚠️  Aviso: Sem Tesseract OCR, PDFs escaneados não funcionarão")
        response = input("\nDeseja continuar mesmo assim? (s/n): ")
        if response.lower() != 's':
            sys.exit(0)
    
    # Loop do menu
    while True:
        show_menu()
        
        choice = input("Opção: ").strip()
        
        if choice == "1":
            install_requirements()
        elif choice == "2":
            start_backend()
        elif choice == "3":
            start_frontend()
        elif choice == "4":
            start_both()
        elif choice == "5":
            check_health()
        elif choice == "0":
            print("\n👋 Até logo!")
            sys.exit(0)
        else:
            print("\n❌ Opção inválida")


if __name__ == "__main__":
    main()

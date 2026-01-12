"""
Script para reconstruir o índice vetorial usando GPU
"""
import requests
import sys

def rebuild_index():
    """Reconstrói o índice vetorial do zero."""
    url = "http://localhost:8000/api/reindex"
    payload = {"from_scratch": True}
    
    print("🔄 Iniciando reconstrução do índice vetorial...")
    print("   Usando GPU para gerar embeddings")
    print()
    
    try:
        response = requests.post(url, json=payload, timeout=300)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Índice reconstruído com sucesso!")
            print(f"   Mensagem: {result.get('message', 'N/A')}")
            print(f"   Total de chunks: {result.get('total_chunks', 'N/A')}")
            print(f"   Total de documentos: {result.get('total_docs', 'N/A')}")
        else:
            print(f"❌ Erro: {response.status_code}")
            print(f"   Detalhes: {response.text}")
            sys.exit(1)
            
    except requests.exceptions.ConnectionError:
        print("❌ Erro: Não foi possível conectar ao servidor")
        print("   Certifique-se de que o backend está rodando (python run.py -> opção 2)")
        sys.exit(1)
        
    except requests.exceptions.Timeout:
        print("❌ Erro: Timeout na requisição")
        print("   A reconstrução está demorando muito. Verifique os logs do servidor.")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")
        sys.exit(1)

if __name__ == "__main__":
    rebuild_index()

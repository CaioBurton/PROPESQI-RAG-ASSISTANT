"""
Interface web com Streamlit para o PROPESQI RAG Assistant.
"""

import streamlit as st
import requests
import json
from typing import Optional, List
from pathlib import Path
import time

# Configuração da página
st.set_page_config(
    page_title="PROPESQI RAG Assistant",
    page_icon=None,
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Inicializa session state
if "top_k" not in st.session_state:
    st.session_state.top_k = 3  # Valor padrão: Balanceado
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# CSS customizado (suporte a tema claro/escuro)
st.markdown("""
    <style>
    [data-testid="stMetricValue"] {
        font-size: 20px;
    }
    .source-box {
        background-color: rgba(10, 79, 151, 0.08);
        color: inherit;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        border: 1px solid rgba(10, 79, 151, 0.25);
        border-left: 4px solid #0A4F97;
    }
    .answer-box {
        background-color: rgba(10, 79, 151, 0.08);
        color: inherit;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
        border: 1px solid rgba(10, 79, 151, 0.25);
    }
    .footer-muted {
        color: rgba(0, 0, 0, 0.6);
    }

    /* Dark mode overrides */
    @media (prefers-color-scheme: dark) {
        .source-box {
            background-color: rgba(10, 79, 151, 0.18);
            border: 1px solid rgba(10, 79, 151, 0.35);
            border-left: 4px solid #0A4F97;
        }
        .answer-box {
            background-color: rgba(10, 79, 151, 0.12);
            border: 1px solid rgba(10, 79, 151, 0.30);
        }
        .footer-muted {
            color: rgba(255, 255, 255, 0.7);
        }
        a { color: #0A4F97; }
    }
    </style>
""", unsafe_allow_html=True)

# URL da API
API_BASE_URL = "http://localhost:8000"


def call_api(endpoint: str, method: str = "GET", json_data: dict = None, files = None):
    """Chama endpoint da API."""
    url = f"{API_BASE_URL}{endpoint}"
    
    try:
        if method == "GET":
            response = requests.get(url, timeout=30)
        elif method == "POST":
            response = requests.post(url, json=json_data, files=files, timeout=30)
        elif method == "DELETE":
            response = requests.delete(url, timeout=30)
        else:
            return None
        
        if response.status_code in [200, 201]:
            return response.json()
        else:
            st.error(f"Erro da API: {response.status_code} - {response.text}")
            return None
    
    except requests.exceptions.ConnectionError:
        st.error("Erro: Não foi possível conectar à API. Certifique-se de que o servidor está rodando em http://localhost:8000")
        return None
    except requests.exceptions.Timeout:
        st.error("Erro: Timeout na conexão com a API")
        return None
    except Exception as e:
        st.error(f"Erro ao chamar API: {str(e)}")
        return None


# Abas principais
tab1, tab2, tab3 = st.tabs(["Chat", "Upload de Documentos", "Administração"])

# TAB 1: CHAT
with tab1:
    st.header("Assistente PROPESQI")
    
    st.write("""
    Faça perguntas sobre os documentos oficiais da PROPESQI (resoluções, editais, portarias e relatórios).
    O assistente responderá com base apenas nas informações presentes nos documentos carregados.
    """)
    
    # Campo de pergunta
    question = st.text_area(
        "Sua pergunta:",
        placeholder="Ex: Quais são os requisitos para participar do edital 2024?",
        height=100,
        label_visibility="collapsed"
    )
    
    # Botão de envio
    if st.button("Enviar Pergunta", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Por favor, digite uma pergunta")
        else:
            with st.spinner("Processando pergunta..."):
                history_payload = st.session_state.chat_history[-5:]
                result = call_api(
                    "/api/chat",
                    method="POST",
                    json_data={
                        "question": question,
                        "top_k": st.session_state.top_k,
                        "history": history_payload
                    }
                )
            
            if result:
                # Resposta
                st.markdown("### Resposta")
                st.markdown(f'<div class="answer-box">{result.get("answer", "Sem resposta")}</div>', 
                           unsafe_allow_html=True)

                # Atualiza histórico local
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": result.get("answer", "")
                })

                # Fontes
                sources = result.get("sources", [])
                if sources:
                    st.markdown("### Referências")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Documentos Usados", result.get("num_documents_used", 0))
                    
                    for i, source in enumerate(sources, 1):
                        with st.expander(f"Fonte {i}: {source.get('filename', 'Desconhecido')}"):
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.write(f"**Tipo:** {source.get('tipo_documento', 'N/A')}")
                            with col2:
                                st.write(f"**Ano:** {source.get('ano', 'N/A')}")
                            with col3:
                                st.write(f"**ID:** {source.get('doc_id', 'N/A')}")
                            
                            st.write(f"**Fonte:** {source.get('fonte', 'N/A')}")


# TAB 2: UPLOAD
with tab2:
    st.header("Upload de Documentos")
    
    st.write("""
    Carregue documentos PDF para serem indexados e utilizados no assistente.
    O sistema detectará automaticamente se o PDF é escaneado e aplicará OCR se necessário.
    """)
    
    # Formulário de upload
    with st.form("upload_form"):
        st.subheader("Informações do Documento")
        
        col1, col2 = st.columns(2)
        with col1:
            doc_type = st.selectbox(
                "Tipo de Documento:",
                ["edital", "resolução", "portaria", "relatório", "documento"]
            )
        
        with col2:
            year = st.number_input(
                "Ano (opcional):",
                min_value=1990,
                max_value=2100,
                value=2024,
                step=1
            )
        
        source_url = st.text_input(
            "URL da Fonte (opcional):",
            placeholder="Ex: https://www.ufpi.br/..."
        )
        
        uploaded_file = st.file_uploader(
            "Selecione o arquivo PDF:",
            type="pdf"
        )
        
        submitted = st.form_submit_button("Fazer Upload", use_container_width=True)
        
        if submitted:
            if uploaded_file is None:
                st.error("Por favor, selecione um arquivo PDF")
            else:
                with st.spinner("Processando arquivo..."):
                    # Prepara dados para upload
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    
                    # Chama API
                    result = call_api(
                        "/api/upload",
                        method="POST",
                        files=files,
                        json_data={
                            "doc_type": doc_type,
                            "year": year if year else None,
                            "source_url": source_url if source_url else None
                        }
                    )
                
                if result and result.get("success"):
                    st.success(f"{result.get('message', 'Arquivo carregado com sucesso')}")
                    st.info(f"ID do Documento: `{result.get('doc_id', 'N/A')}`")
                    
                    # Atualiza estatísticas
                    time.sleep(1)
                    st.rerun()


# TAB 3: ADMINISTRAÇÃO
with tab3:
    st.header("Administração")
    
    # Subabas
    admin_tab1, admin_tab2, admin_tab3, admin_tab4 = st.tabs(["Configurações", "Estatísticas", "Reindexação", "Deletar Documento"])
    
    # Configurações
    with admin_tab1:
        st.subheader("Configurações do Sistema")
        
        st.write("Configure o comportamento do assistente.")
        
        # Seletor de modo de busca
        retrieval_mode = st.selectbox(
            "Modo de busca",
            options=["Rápido (2 docs)", "Balanceado (3 docs)", "Completo (5 docs)"],
            index=[2, 3, 5].index(st.session_state.top_k),
            help="Controla quantos documentos são consultados. Mais documentos = respostas mais completas, mas mais lentas e custosas."
        )
        
        # Mapear para número e salvar
        mode_map = {
            "Rápido (2 docs)": 2,
            "Balanceado (3 docs)": 3,
            "Completo (5 docs)": 5
        }
        st.session_state.top_k = mode_map[retrieval_mode]
        
        st.success(f"Configurado para consultar **{st.session_state.top_k} documentos** por pergunta")
        
        st.divider()
        
        # Status da API
        st.subheader("Status da Conexão")
        result = call_api("/health")
        if result:
            col1, col2 = st.columns(2)
            with col1:
                rag_status = "Pronto" if result.get("rag_chain_ready") else "Erro"
                st.metric("RAG Chain", rag_status)
            with col2:
                vs_status = "Pronto" if result.get("vectorstore_ready") else "Erro"
                st.metric("Vector Store", vs_status)
        else:
            st.error("API desconectada")
    
    # Estatísticas
    with admin_tab2:
        st.subheader("Estatísticas do Índice")
        
        # Botão de atualização
        if st.button("Atualizar Estatísticas", use_container_width=True):
            st.rerun()
        
        stats = call_api("/api/stats")
        
        if stats:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Vetores Indexados", stats.get("total_vectors", 0))
                st.metric("Chunks Total", stats.get("total_chunks", 0))
            with col2:
                st.metric("Documentos Únicos", stats.get("unique_documents", 0))
                st.metric("Dimensionalidade", stats.get("embedding_dim", 0))
            
            st.divider()
            
            # Lista de documentos
            docs = stats.get("documents", [])
            if docs:
                st.write(f"**Documentos Indexados ({len(docs)}):**")
                for doc in docs:
                    st.caption(f"• {doc}")
            else:
                st.info("Nenhum documento indexado")
        else:
            st.warning("Não foi possível carregar estatísticas")
    
    # Reindexação
    with admin_tab3:
        st.subheader("Reindexar Documentos")
        
        st.write("""
        Use esta opção para reindexar todos os documentos carregados.
        Útil após adicionar vários novos documentos ou para reconstruir o índice.
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Reindexar (Incremental)", use_container_width=True):
                with st.spinner("Reindexando documentos..."):
                    result = call_api(
                        "/api/reindex",
                        method="POST",
                        json_data={"from_scratch": False}
                    )
                
                if result and result.get("success"):
                    st.success(f"{result.get('message', 'Reindexação concluída')}")
                    st.rerun()
        
        with col2:
            if st.button("Reindexar (Do Zero)", use_container_width=True):
                if st.checkbox("Tenho certeza de que desejo reconstruir tudo"):
                    with st.spinner("Reconstruindo índice..."):
                        result = call_api(
                            "/api/reindex",
                            method="POST",
                            json_data={"from_scratch": True}
                        )
                    
                    if result and result.get("success"):
                        st.success(f"{result.get('message', 'Índice reconstruído')}")
                        st.rerun()
    
    # Deletar Documento
    with admin_tab4:
        st.subheader("Deletar Documento")
        
        st.write("Remove um documento indexado da base.")
        
        # Obtém lista de documentos
        stats = call_api("/api/stats")
        
        if stats and stats.get("documents"):
            doc_id = st.selectbox(
                "Selecione o documento a deletar:",
                stats.get("documents", [])
            )
            
            if st.button("Deletar Documento", type="secondary", use_container_width=True):
                if st.checkbox("Confirmar exclusão"):
                    with st.spinner(f"Deletando {doc_id}..."):
                        result = call_api(
                            f"/api/delete/{doc_id}",
                            method="DELETE"
                        )
                    
                    if result and result.get("success"):
                        st.success(f"{result.get('message', 'Documento deletado')}")
                        st.rerun()
        else:
            st.info("Nenhum documento indexado")


# Footer
st.divider()
st.markdown("""
    <div class='footer-muted' style='text-align: center; font-size: 12px; margin-top: 20px;'>
        <p>PROPESQI RAG Assistant v0.1.0 | 
        <a href='http://localhost:8000/docs' target='_blank'>API Docs</a> | 
        <a href='http://localhost:8000/redoc' target='_blank'>ReDoc</a></p>
    </div>
""", unsafe_allow_html=True)

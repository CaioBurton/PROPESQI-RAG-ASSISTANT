"""
RAG Chain usando LangChain com suporte a LLM local ou remota.
Recupera documentos relevantes e passa para a LLM gerar respostas.
"""

import logging
from typing import Dict, List, Tuple, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .embeddings import EmbeddingsGenerator
from .vectorstore import FAISSVectorStore
from .llm import LLMProvider, create_llm_provider

logger = logging.getLogger(__name__)


class RAGChain:
    """RAG Chain com suporte a LLM local (Ollama) ou remota (Gemini)."""
    
    def __init__(
        self,
        vectorstore: FAISSVectorStore,
        embeddings_generator: EmbeddingsGenerator,
        llm_provider: str = "local",
        llm_config: Optional[Dict] = None,
        top_k: int = 5,
    ):
        """
        Inicializa a RAG chain.
        
        Args:
            vectorstore: Instância do FAISS vector store
            embeddings_generator: Gerador de embeddings
            llm_provider: Tipo de provider ("local" ou "gemini")
            llm_config: Configurações específicas da LLM (opcional)
            top_k: Número de documentos a recuperar
            
        Examples:
            # Com Ollama local
            chain = RAGChain(
                vectorstore=vs,
                embeddings_generator=eg,
                llm_provider="local",
                llm_config={
                    "base_url": "http://localhost:11434",
                    "model": "mistral"
                }
            )
            
            # Com Google Gemini
            chain = RAGChain(
                vectorstore=vs,
                embeddings_generator=eg,
                llm_provider="gemini",
                llm_config={
                    "api_key": "sk-...",
                    "model_name": "gemini-2.5-flash"
                }
            )
        """
        self.vectorstore = vectorstore
        self.embeddings_generator = embeddings_generator
        self.top_k = top_k
        
        # Configuração padrão da LLM
        if llm_config is None:
            llm_config = {}
        
        # Configura valores padrão
        if llm_provider == "local":
            default_config = {
                "base_url": "http://localhost:11434",
                "model": "mistral",
                "temperature": 0.3,
                "max_tokens": 1024,
            }
            default_config.update(llm_config)
            llm_config = default_config
        else:
            default_config = {
                "temperature": 0.3,
                "max_tokens": 1024,
            }
            default_config.update(llm_config)
            llm_config = default_config
        
        logger.info(f"Inicializando RAG Chain com provider: {llm_provider}")
        
        # Cria o provider de LLM
        self.llm_provider = create_llm_provider(llm_provider, **llm_config)
        
        logger.info(f"RAG Chain inicializada com sucesso ({self.llm_provider.get_name()})")
    
    def _format_context(self, retrieved_chunks: List[Dict]) -> str:
        """
        Formata os chunks recuperados como contexto para a LLM.
        
        Args:
            retrieved_chunks: Lista de chunks recuperados
            
        Returns:
            String formatada com contexto
        """
        context_parts = []
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            metadata = chunk.get("metadata", {})
            doc_id = chunk.get("doc_id", "desconhecido")
            
            # Formata as informações do documento
            doc_info = f"\n[Documento {i}: {metadata.get('filename', doc_id)}]"
            doc_info += f"\nTipo: {metadata.get('tipo_documento', 'N/A')}"
            doc_info += f"\nAno: {metadata.get('ano', 'N/A')}"
            
            content = f"{doc_info}\nConteúdo:\n{chunk['content']}\n"
            context_parts.append(content)
        
        return "\n---\n".join(context_parts)
    
    def retrieve(self, query: str) -> List[Tuple[Dict, float]]:
        """
        Recupera chunks relevantes para uma query.
        
        Args:
            query: Pergunta do usuário
            
        Returns:
            Lista de tuplas (chunk, score)
        """
        logger.info(f"Recuperando documentos para query: {query[:100]}...")
        
        # Gera embedding da query
        query_embedding = self.embeddings_generator.encode_single(query)
        
        # Busca no vector store
        results = self.vectorstore.search(query_embedding, k=self.top_k)
        
        logger.info(f"Encontrados {len(results)} documentos relevantes")
        
        return results
    
    def generate_response(
        self,
        query: str,
        retrieved_chunks: List[Dict]
    ) -> Tuple[str, List[Dict]]:
        """
        Gera resposta usando a query e os chunks recuperados.
        
        Args:
            query: Pergunta do usuário
            retrieved_chunks: Chunks recuperados pelo retrieve()
            
        Returns:
            Tupla (resposta, chunks_usados)
        """
        if not retrieved_chunks:
            return (
                "Não encontrei informações relevantes nos documentos oficiais da PROPESQI.",
                []
            )
        
        logger.info("Gerando resposta com LLM...")
        
        # Formata contexto
        context = self._format_context(retrieved_chunks)
        
        # Cria mensagens para a LLM
        system_message = SystemMessage(content="""Você é um assistente virtual da PROPESQI/UFPI (Pró-Reitoria de Pesquisa e Inovação da Universidade Federal do Piauí).

Você deve responder perguntas APENAS com base nos documentos oficiais fornecidos (resoluções, editais, portarias e relatórios).

INSTRUÇÕES IMPORTANTES:
0. Responda de forma objetiva, clara e bem formatada. Use listas numeradas ou marcadores para organizar as informações, quando necessário.
Certifique-se de que a resposta esteja completa.
1. Responda sempre em português formal
2. Se a informação não estiver nos documentos fornecidos, responda: "Não encontrei essa informação nos documentos oficiais da PROPESQI."
3. Priorize documentos mais recentes quando houver informações conflitantes
4. Cite sempre a fonte (tipo de documento, ano) ao responder
5. Não invente, deduza ou suponha informações não presentes nos documentos
6. Se a pergunta for sobre algo fora do escopo de PROPESQI, explique educadamente que você é especializado apenas em documentos da PROPESQI""")
        
        user_message = HumanMessage(content=f"""Documentos:
{context}

Pergunta: {query}

Responda com base APENAS nos documentos acima.""")
        
        try:
            # Gera resposta com a LLM
            messages = [system_message, user_message]
            answer = self.llm_provider.invoke(messages)
            
            logger.info("Resposta gerada com sucesso")
            
            return answer, retrieved_chunks
        
        except Exception as e:
            logger.error(f"Erro ao gerar resposta: {e}")
            raise
    
    def query(self, question: str) -> Dict:
        """
        Pipeline completo: recupera e gera resposta.
        
        Args:
            question: Pergunta do usuário
            
        Returns:
            Dicionário com resposta e referências
        """
        logger.info(f"Processando query: {question}")
        
        # Recupera documentos
        retrieved_results = self.retrieve(question)
        
        if not retrieved_results:
            return {
                "answer": "Não encontrei informações relevantes nos documentos oficiais da PROPESQI.",
                "sources": [],
                "scores": []
            }
        
        # Extrai chunks e scores
        retrieved_chunks = [chunk_data for chunk_data, _ in retrieved_results]
        scores = [score for _, score in retrieved_results]
        
        # Gera resposta
        answer, _ = self.generate_response(question, retrieved_chunks)
        
        # Formata fontes
        sources = []
        seen_docs = set()
        
        for chunk_data in retrieved_chunks:
            doc_id = chunk_data["doc_id"]
            if doc_id not in seen_docs:
                metadata = chunk_data.get("metadata", {})
                sources.append({
                    "doc_id": doc_id,
                    "filename": metadata.get("filename", doc_id),
                    "tipo_documento": metadata.get("tipo_documento", "N/A"),
                    "ano": metadata.get("ano", "N/A"),
                    "fonte": metadata.get("fonte", "N/A")
                })
                seen_docs.add(doc_id)
        
        return {
            "answer": answer,
            "sources": sources,
            "num_documents_used": len(set(c["doc_id"] for c in retrieved_chunks)),
            "scores": scores[:len(sources)]
        }

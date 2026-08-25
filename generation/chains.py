from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.documents import Document
from typing import List, Optional, Any
import logging

from generation.prompts import RAG_PROMPT_TEMPLATE
from core.llm_factory import get_llm
from config.settings import RETRIEVAL_K

logger = logging.getLogger("rag_pipeline")

class RAGChain:
    """LangChain LCEL tabanlı RAG zinciri sarmalayıcısı."""
    def __init__(self, lcel_chain, retriever):
        self._chain = lcel_chain
        self.retriever = retriever

    def invoke(self, inputs: dict) -> dict:
        query = inputs.get("query", inputs)
        return self._chain.invoke(query)

def _format_docs(docs: List[Document]) -> str:
    """Alınan Document listesini tek bir bağlam metnine dönüştürür."""
    return "\n\n".join(d.page_content for d in docs)

def build_rag_chain(retriever: Any, k: int = RETRIEVAL_K) -> RAGChain:
    """ParentDocumentRetriever ile LCEL tabanlı RAG zincirini oluşturur."""
    logger.info("RAG zinciri oluşturuluyor...")
    llm = get_llm(verbose=True)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=RAG_PROMPT_TEMPLATE,
    )

    lcel_chain = RunnableParallel(
        result=(
            {"context": retriever | _format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        ),
        source_documents=retriever,
    )
    
    return RAGChain(lcel_chain, retriever)
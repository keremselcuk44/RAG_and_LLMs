from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from typing import List, Any
import logging

from generation.prompts import RAG_PROMPT_TEMPLATE
from core.llm_factory import get_llm
from config.settings import RETRIEVAL_K

logger = logging.getLogger("rag_pipeline")


class RAGChain:
    """RAG zinciri sarmalayıcısı: tek retrieval + tek generation."""

    def __init__(self, retriever: Any, llm: Any, prompt: PromptTemplate):
        self.retriever = retriever
        self._answer_chain = prompt | llm | StrOutputParser()

    def invoke(self, inputs: dict) -> dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = self.retriever.invoke(query)          # retrieval SADECE bir kez
        context = _format_docs(docs)
        answer = self._answer_chain.invoke({"context": context, "question": query})
        return {"result": answer, "source_documents": docs}


def _format_docs(docs: List[Document]) -> str:
    """Alınan Document listesini tek bir bağlam metnine dönüştürür."""
    return "\n\n".join(d.page_content for d in docs)


def build_rag_chain(retriever: Any, k: int = RETRIEVAL_K) -> RAGChain:
    """ParentDocumentRetriever ile RAG zincirini oluşturur."""
    logger.info("RAG zinciri oluşturuluyor...")
    llm = get_llm(verbose=False)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=RAG_PROMPT_TEMPLATE,
    )
    return RAGChain(retriever, llm, prompt)

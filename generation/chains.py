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
        # StrOutputParser YOK: yanıt mesajının response_metadata'sı (Ollama'nın
        # prompt_eval_count'u) kırpma denetimi için korunur.
        self._answer_chain = prompt | llm
        self._prompt = prompt

    def invoke(self, inputs: dict) -> dict:
        query = inputs.get("query", inputs) if isinstance(inputs, dict) else inputs
        docs = self.retriever.invoke(query)          # retrieval SADECE bir kez
        context = _format_docs(docs)
        msg = self._answer_chain.invoke({"context": context, "question": query})
        answer = StrOutputParser().invoke(msg)
        meta = getattr(msg, "response_metadata", None) or {}
        return {"result": answer, "source_documents": docs,
                "prompt_eval_count": meta.get("prompt_eval_count"),
                "prompt_chars": len(self._prompt.format(context=context, question=query))}


def _format_docs(docs: List[Document]) -> str:
    """Alınan Document listesini tek bir bağlam metnine dönüştürür.

    KÖK NEDEN DÜZELTMESİ — eskiden bu fonksiyon yalnızca `page_content`
    birleştiriyordu. Sonuç: RAG prompt'u "Always mention the relevant file names
    if they are visible in the context" diyor, jüri rubriği dosya adlarını
    açıkça ödüllendiriyor ve PayApp referans cevaplarının %75'i dosya adı
    içeriyor — ama bağlamda hiçbir dosya adı GÖRÜNMÜYORDU (ölçüm: altın dosya
    adlarının 0/25'i bağlam metninde geçiyordu). RAG koşulu rubriğin bu
    bileşenini kazanmaya yapısal olarak muktedir değildi.

    Artık her parça açık bir `[n] FILE: <yol>` başlığıyla etiketlenir. Başlık
    metadata'dan gelir, yani INJECT_PATH_HEADER kapalı olsa bile çalışır.
    """
    return "\n\n".join(format_docs_list(docs))


def format_docs_list(docs: List[Document]) -> List[str]:
    """`_format_docs`'un parça listesi hâli.

    Koşucular (`main.py`, `compare_models.py`) `retrieved_contexts` sütununa
    bunu yazar; böylece CSV'ye kaydedilen bağlam, modele GERÇEKTEN giden
    bağlamla birebir aynı olur. Eskiden ham `page_content` kaydediliyordu ve
    RAGAS, modelin gördüğünden farklı bir metni puanlıyordu.
    """
    parts = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        rel = meta.get("relative_path") or meta.get("file_name") or meta.get("source") or "bilinmiyor"
        body = d.page_content
        # İndeksleme sırasında enjekte edilen header'ı tekrarlamayalım
        for marker in (f"// file: {rel}\n", f"# file: {rel}\n", f"<!-- file: {rel} -->\n"):
            if body.startswith(marker):
                body = body[len(marker):]
                break
        parts.append(f"[{i}] FILE: {rel}\n{body}")
    return parts


def build_rag_chain(retriever: Any, k: int = RETRIEVAL_K) -> RAGChain:
    """ParentDocumentRetriever ile RAG zincirini oluşturur."""
    logger.info("RAG zinciri oluşturuluyor...")
    llm = get_llm(verbose=False)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=RAG_PROMPT_TEMPLATE,
    )
    return RAGChain(retriever, llm, prompt)

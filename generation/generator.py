import time
import logging
from typing import Dict, Any, Optional
from generation.chains import RAGChain
from generation.prompts import VANILLA_PROMPT_TEMPLATE

logger = logging.getLogger("rag_pipeline")

def generate_rag_answer(
    chain: RAGChain,
    query: str,
    metadata_filter: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Sorguyu RAG üzerinden çalıştırır ve yapılandırılmış metrikleri döner."""
    t0 = time.time()
    try:
        # Spesifik bir modüle (ör. Models, ViewModels) odaklanmak için metadata filtresi
        if metadata_filter:
            chain.retriever.search_kwargs["filter"] = metadata_filter
        else:
            chain.retriever.search_kwargs.pop("filter", None)

        result = chain.invoke({"query": query})
    except Exception as exc:
        logger.error(f"[RAG] Zincir hatası: {exc}")
        return {"query": query, "answer": f"HATA: {exc}", "source_chunks": [], "source_summaries": [],
                "latency_s": time.time() - t0, "prompt_eval_count": None, "prompt_chars": None}

    latency = time.time() - t0
    source_docs = result.get("source_documents", [])
    
    summaries = []
    for doc in source_docs:
        meta = doc.metadata
        summaries.append({
            "file": meta.get("file_name", "bilinmiyor"),
            "path": meta.get("relative_path", meta.get("source", "?")),
            "language": meta.get("language", "?"),
            "preview": doc.page_content[:200].replace("\n", " "),
        })

    return {
        "query": query,
        "answer": result["result"],
        "source_chunks": source_docs,
        "source_summaries": summaries,
        "latency_s": latency,
        # Kırpma denetimi (PREREGISTRATION.md §4): Ollama'nın gerçekten
        # değerlendirdiği prompt token sayısı ve gönderilen prompt uzunluğu.
        "prompt_eval_count": result.get("prompt_eval_count"),
        "prompt_chars": result.get("prompt_chars"),
    }

def generate_vanilla_answer(llm: Any, query: str) -> Dict[str, Any]:
    """Referans noktası: Retrieval olmadan saf LLM cevabı üretir."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_template(VANILLA_PROMPT_TEMPLATE)
    chain = prompt | llm

    t0 = time.time()
    pec = None
    try:
        msg = chain.invoke({"question": query})
        answer = StrOutputParser().invoke(msg)
        pec = (getattr(msg, "response_metadata", None) or {}).get("prompt_eval_count")
    except Exception as exc:
        answer = f"HATA: {exc}"

    return {
        "query": query,
        "answer": answer,
        "latency_s": time.time() - t0,
        "prompt_eval_count": pec,
        "prompt_chars": len(VANILLA_PROMPT_TEMPLATE.format(question=query)),
    }
import shutil
from pathlib import Path
from typing import List, Tuple, Any, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.stores import InMemoryStore

# langchain 1.x: ParentDocumentRetriever langchain_classic'e taşındı
try:
    from langchain_classic.retrievers import ParentDocumentRetriever
except ImportError:  # eski langchain 0.2.x geriye dönük uyumluluk
    from langchain.retrievers import ParentDocumentRetriever

from config.settings import (
    CHROMA_PERSIST_DIR, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP, RETRIEVAL_K, INDEX_BATCH_SIZE,
)
from core.llm_factory import get_embeddings
import logging

logger = logging.getLogger("rag_pipeline")

def _detect_language(documents: List[Document]) -> Optional[Language]:
    """Belgelerin uzantısına bakarak projenin ana dilini otomatik tespit eder."""
    if not documents:
        return None
    
    # Hız için sadece ilk 50 belgeyi tarayarak projenin ağırlıklı dilini bul
    from collections import Counter
    ext_counts: Counter = Counter(
        doc.metadata.get("extension", Path(doc.metadata.get("source", "")).suffix).lower()
        for doc in documents[:200]
    )
    ext_to_lang = {
        ".go": Language.GO, ".cs": Language.CSHARP, ".py": Language.PYTHON,
        ".js": Language.JS, ".ts": Language.JS, ".cpp": Language.CPP, ".h": Language.CPP,
    }
    for ext, _ in ext_counts.most_common():
        if ext in ext_to_lang:
            return ext_to_lang[ext]
    return None

def create_parent_document_retriever(
    documents: List[Document],
    collection_name: str = "code_knowledge",
    force_rebuild: bool = False,
) -> Tuple[Any, Chroma, Any]:
    """
    Dinamik Dil Tespiti ile Parent-Child chunking stratejisi.
    """
    embeddings = get_embeddings()
    p_dir = Path(CHROMA_PERSIST_DIR).resolve()

    if force_rebuild and p_dir.exists():
        shutil.rmtree(p_dir, ignore_errors=True)
        logger.info(f"Vektör veritabanı temizlendi: {p_dir}")

    vs = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(p_dir),
    )
    store = InMemoryStore()

    # 1. Projenin dilini otomatik tespit et
    project_lang = _detect_language(documents)

    # 2. Tespit edilen dile göre LangChain parçalayıcılarını ayarla
    if project_lang:
        logger.info(f"Proje dili tespit edildi: {project_lang}. Dinamik parçalayıcı kullanılıyor.")
        child_splitter = RecursiveCharacterTextSplitter.from_language(
            language=project_lang,
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP
        )
        parent_splitter = RecursiveCharacterTextSplitter.from_language(
            language=project_lang,
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP
        )
    else:
        logger.info("Spesifik bir dil tespit edilemedi. Varsayılan (Python ağırlıklı) parçalayıcı kullanılıyor.")
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP,
            separators=["\nclass ", "\ndef ", "\n    ", "\n", " "]
        )
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP,
            separators=["\n\n", "\n"]
        )

    retriever = ParentDocumentRetriever(
        vectorstore=vs,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": RETRIEVAL_K},
    )

    if documents:
        # Chroma'nın tek seferlik upsert için üst batch limiti var. Büyük kod
        # tabanlarında (Kubernetes gibi) child chunk sayısı bunu aşabildiği için
        # parent belgeleri küçük gruplar halinde ekliyoruz (INDEX_BATCH_SIZE).
        batch = max(1, INDEX_BATCH_SIZE)
        total = len(documents)
        logger.info(f"ParentDocumentRetriever: {total} belge, {batch}'lik gruplar halinde indeksleniyor...")
        for i in range(0, total, batch):
            retriever.add_documents(documents[i:i + batch])
            logger.info(f"  → {min(i + batch, total)}/{total} belge indekslendi.")
        logger.info("İndeksleme tamamlandı.")

    return retriever, vs, store
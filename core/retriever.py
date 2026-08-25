import shutil
from pathlib import Path
from typing import List, Tuple, Any, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.stores import InMemoryStore

# Hatalı try-except bloğu yerine doğrudan kararlı yol
from langchain.retrievers import ParentDocumentRetriever

from config.settings import (
    CHROMA_PERSIST_DIR, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP, RETRIEVAL_K
)
from core.llm_factory import get_embeddings
import logging

logger = logging.getLogger("rag_pipeline")

def create_parent_document_retriever(
    documents: List[Document],
    collection_name: str = "code_knowledge",
    force_rebuild: bool = False,
) -> Tuple[Any, Chroma, Any]:
    """
    Plan B İyileştirmesi: Büyük kod dosyalarının mantıksal bütünlüğünü korumak için
    Parent-Child chunking stratejisini uygular.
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

    # Alt parçalar: Sadece vektör araması (retrieval) için
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        separators=["\nclass ", "\ndef ", "\n    ", "\n", " "],
    )

    # Üst parçalar: LLM'e bağlam olarak gönderilecek geniş kod blokları
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_CHUNK_OVERLAP,
        separators=["\n\n", "\n"],
    )

    retriever = ParentDocumentRetriever(
        vectorstore=vs,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": RETRIEVAL_K},
    )

    if documents:
        logger.info(f"ParentDocumentRetriever: {len(documents)} belge indeksleniyor...")
        retriever.add_documents(documents)
        logger.info("İndeksleme tamamlandı.")

    return retriever, vs, store
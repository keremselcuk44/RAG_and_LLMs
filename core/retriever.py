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
    INJECT_PATH_HEADER, HYBRID_RETRIEVAL, RETRIEVAL_POOL,
)
from core.llm_factory import get_embeddings
import logging

logger = logging.getLogger("rag_pipeline")

# Yorum sözdizimi dile göre değişir; header'ın chunk içinde "kod gibi" durması
# gömme kalitesini bozmaz ama tutarlı olması için uzantıya göre seçiyoruz.
_COMMENT_PREFIX = {
    ".py": "#", ".go": "//", ".cs": "//",
    ".xaml": "<!--", ".xml": "<!--",
}


def path_header(doc: Document) -> str:
    """Chunk'ın başına eklenecek köken (provenance) satırı.

    Retrieval tarafında dosya adını ARANABİLİR, generation tarafında
    GÖRÜNÜR yapar. Bu olmadan retrieved_contexts yalnızca page_content
    taşıyor ve modele hiçbir dosya adı ulaşmıyordu.
    """
    rel = doc.metadata.get("relative_path") or doc.metadata.get("file_name", "?")
    ext = (doc.metadata.get("extension") or "").lower()
    c = _COMMENT_PREFIX.get(ext, "//")
    return f"{c} file: {rel} -->\n" if c == "<!--" else f"{c} file: {rel}\n"


def _decorate_with_path(docs: List[Document]) -> List[Document]:
    """Her parçanın başına kendi dosya yolunu ekler (varsa tekrarlamaz)."""
    out = []
    for d in docs:
        hdr = path_header(d)
        body = d.page_content
        if body.startswith(hdr):
            out.append(d)                     # parent'tan devralınmış
            continue
        out.append(Document(page_content=hdr + body, metadata=dict(d.metadata)))
    return out


class PathHeaderRecursiveSplitter(RecursiveCharacterTextSplitter):
    """RecursiveCharacterTextSplitter + ÜRETİLEN HER PARÇAYA yol header'ı.

    KRİTİK: header'ı belgenin tamamına bir kez eklemek YETMEZ — o zaman yalnızca
    her dosyanın İLK parçası yolu taşır. `FirebaseService.cs` 800'lük parent
    boyutunda ~60 parçaya bölünüyor; retrieval kazancının ölçüldüğü koşul
    (Recall@10 0.700 → 0.900, GoldPrec 0.170 → 0.368) HER child chunk'ın yolu
    taşıdığı koşuldu.

    ParentDocumentRetriever hem parent hem child için `split_documents()`
    çağırıyor ve bu çağrılar metadata'yı taşıyor — doğru kanca noktası burası.
    (Pydantic `ParentDocumentRetriever` alanlarında gerçek bir `TextSplitter`
    örneği beklediği için sarmalayıcı değil ALT SINIF olmak zorunda.)
    """

    def split_documents(self, documents: List[Document]) -> List[Document]:
        return _decorate_with_path(super().split_documents(documents))


def _detect_language(documents: List[Document]) -> Optional[Language]:
    """Belgelerin uzantısına bakarak projenin ağırlıklı dilini tespit eder.

    ÖNEMLİ SINIRLAMA (ölçülmüş, bkz. rapor §3):
    LangChain'in C# ayraç listesi girinti varyantı içermiyor ('\\npublic ',
    '\\nclass ' … ama '\\n    public ' YOK). Gerçek C# kodunda üyeler girintili
    olduğu için bu ayraçlar pratikte HİÇ eşleşmiyor ve parçalayıcı sessizce
    karakter-seviyesi bölmeye ('\\n\\n', '\\n', ' ') düşüyor. XAML/XML ise
    Language enum'unda hiç YOK (Language('xml') ValueError veriyor), dolayısıyla
    PayApp'teki 38 XAML dosyası da C# ayraçlarıyla, yani etkin olarak
    karakter-seviyesinde bölünüyor.

    Bu durumu TEST ETTİK: girinti-duyarlı C# ayraçları + XAML'a özel element
    ayraçları yazıldığında Recall@10 0.750 -> 0.700'e DÜŞTÜ (daha fazla ve daha
    küçük parça = daha gürültülü gömme). Bu yüzden ayraçlar bilinçli olarak
    OLDUĞU GİBİ bırakıldı; tek değişiklik durumun loglanması.
    """
    if not documents:
        return None

    from collections import Counter
    ext_counts: Counter = Counter(
        doc.metadata.get("extension", Path(doc.metadata.get("source", "")).suffix).lower()
        for doc in documents
    )
    ext_to_lang = {
        ".go": Language.GO, ".cs": Language.CSHARP, ".py": Language.PYTHON,
        ".js": Language.JS, ".ts": Language.JS, ".cpp": Language.CPP, ".h": Language.CPP,
    }
    # Language enum'unda karşılığı OLMAYAN ama korpusta ağırlığı olan uzantılar
    unsupported = {e: n for e, n in ext_counts.items()
                   if e and e not in ext_to_lang}
    total = sum(ext_counts.values()) or 1
    if unsupported:
        share = 100.0 * sum(unsupported.values()) / total
        logger.warning(
            f"Dil-farkında parçalama kapsamı dışında kalan uzantılar: "
            f"{dict(sorted(unsupported.items(), key=lambda kv: -kv[1]))} "
            f"→ korpusun %{share:.0f}'ı jenerik (karakter-seviyesi) bölünüyor."
        )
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
    # Yol header'ı PARÇALAYICI SEVİYESİNDE enjekte edilir: böylece her parent VE
    # her child chunk kendi dosya yolunu taşır (bkz. PathHeaderRecursiveSplitter).
    Splitter = PathHeaderRecursiveSplitter if INJECT_PATH_HEADER else RecursiveCharacterTextSplitter
    if INJECT_PATH_HEADER:
        logger.info("Dosya yolu header'ı aktif (her parent ve child chunk'a eklenir).")
    else:
        logger.warning(
            "INJECT_PATH_HEADER=0 — chunk'lar dosya adı taşımayacak. Referans "
            "cevapları dosya adı içeren soru setlerinde RAG koşulu jüri "
            "rubriğinin bu bileşenini kazanamaz."
        )

    if project_lang:
        logger.info(f"Proje dili tespit edildi: {project_lang}. Dinamik parçalayıcı kullanılıyor.")
        child_splitter = Splitter.from_language(
            language=project_lang,
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP
        )
        parent_splitter = Splitter.from_language(
            language=project_lang,
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP
        )
    else:
        logger.info("Spesifik bir dil tespit edilemedi. Varsayılan (Python ağırlıklı) parçalayıcı kullanılıyor.")
        child_splitter = Splitter(
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP,
            separators=["\nclass ", "\ndef ", "\n    ", "\n", " "]
        )
        parent_splitter = Splitter(
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP,
            separators=["\n\n", "\n"]
        )

    retriever = ParentDocumentRetriever(
        vectorstore=vs,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        # NOT: top-k child chunk parent'a maplenip tekilleştirildiği için dönen
        # parent sayısı k'dan AZ olabilir (10 child → 7-10 parent gözlemlendi).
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

        # Sağlık kontrolü: Chroma'da gerçekten child vektör var mı? (Sessiz
        # indeksleme hatası, boş bağlamla üretim yapılmasına yol açıyordu.)
        try:
            n_child = vs._collection.count()
            n_parent = len(list(store.yield_keys()))
            logger.info(f"İndeksleme tamamlandı: {n_child} child vektör, {n_parent} parent belge.")
            if n_child == 0 or n_parent == 0:
                logger.error(
                    f"İNDEKS BOŞ (child={n_child}, parent={n_parent}) — RAG koşulu "
                    f"boş bağlamla çalışacak. Koleksiyon adı / persist dizini kontrol edin."
                )
        except Exception as exc:
            logger.warning(f"İndeks sağlık kontrolü yapılamadı: {exc}")

    # Hibrit getirim istenmişse dense retriever'ı BM25 ile harmanlanmış olanla
    # değiştir (aynı Chroma koleksiyonu ve aynı docstore üzerinde çalışır).
    if HYBRID_RETRIEVAL and documents:
        from core.hybrid import build_hybrid_retriever
        logger.info("Hibrit getirim aktif: dense + BM25 (RRF füzyonu).")
        retriever = build_hybrid_retriever(
            vs, store, k=RETRIEVAL_K, pool=RETRIEVAL_POOL, use_bm25=True
        )

    return retriever, vs, store
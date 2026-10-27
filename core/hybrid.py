"""
================================================================================
core/hybrid.py — Hibrit (dense + BM25) parent-document getirimi
================================================================================
NEDEN GEREKLİ

Yalnızca-dense getirim, `TrustedUtcNow`, `EnsureFcmTokenFreshAsync`,
`PendingPayments` gibi SPESİFİK tanımlayıcıları kaçırabiliyor: all-MiniLM-L6-v2
genel amaçlı bir cümle gömme modeli, bir CamelCase tanımlayıcıyı nadir bir
alt-sözcük dizisi olarak görüyor ve sorgudaki doğal dil ifadesiyle
("güvenilir UTC zamanı") yüksek benzerlik üretmiyor.

BM25 bu durumda tamamlayıcıdır: tanımlayıcı sorguda birebir geçiyorsa
sözlüksel eşleşme onu kesin yakalar. İki sıralamayı Reciprocal Rank Fusion
(RRF) ile birleştiriyoruz — ölçekten bağımsız olduğu için dense benzerlik ile
BM25 skorunu normalize etme/ağırlık ayarlama derdi yok.

TASARIM NOTU
Child chunk'ları yeniden bölmüyoruz; doğrudan Chroma'dan geri okuyoruz
(`vectorstore.get`). Böylece BM25 ile dense TAM OLARAK aynı child kümesi
üzerinde çalışır ve id defteri tutma gereği kalmaz.
================================================================================
"""
import re
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

import logging

logger = logging.getLogger("rag_pipeline")

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")


def code_tokens(text: str) -> List[str]:
    """Kod-farkında tokenizasyon.

    Tanımlayıcıyı hem bütün hâliyle hem de CamelCase/snake_case parçalarıyla
    yayar; böylece "TrustedUtcNow" sorgusundaki "trusted utc now" ifadesiyle de
    eşleşir. Bu olmadan BM25'in kod üzerinde faydası çok sınırlı kalıyor.
    """
    out: List[str] = []
    for w in _IDENT.findall(text):
        out.append(w.lower())
        parts = _CAMEL.findall(w)
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
    return out


class HybridParentRetriever(BaseRetriever):
    """Dense + BM25 → RRF → parent'a maple → dedup → top-k.

    ParentDocumentRetriever ile aynı sözleşme: `invoke(query)` parent
    belgelerin listesini döner.
    """

    vectorstore: Any
    docstore: Any
    k: int = 10
    pool: int = 40
    id_key: str = "doc_id"
    rrf_k: int = 60
    use_bm25: bool = True

    _child_texts: List[str] = []
    _child_pids: List[str] = []
    _bm25: Optional[Any] = None

    model_config = {"arbitrary_types_allowed": True}

    def build_lexical_index(self) -> "HybridParentRetriever":
        """Chroma'daki child chunk'lardan BM25 indeksini kurar."""
        if not self.use_bm25:
            return self
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning(
                "rank_bm25 kurulu değil (pip install rank-bm25) — hibrit getirim "
                "devre dışı, yalnızca dense kullanılacak."
            )
            self.use_bm25 = False
            return self

        try:
            raw = self.vectorstore.get(include=["documents", "metadatas"])
        except Exception as exc:
            logger.warning(f"Chroma'dan child chunk'lar okunamadı: {exc} — dense'e düşülüyor.")
            self.use_bm25 = False
            return self

        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        texts, pids = [], []
        for t, m in zip(docs, metas):
            pid = (m or {}).get(self.id_key)
            if t and pid is not None:
                texts.append(t)
                pids.append(pid)

        if not texts:
            logger.warning("BM25 için child chunk bulunamadı — dense'e düşülüyor.")
            self.use_bm25 = False
            return self

        object.__setattr__(self, "_child_texts", texts)
        object.__setattr__(self, "_child_pids", pids)
        object.__setattr__(self, "_bm25", BM25Okapi([code_tokens(t) for t in texts]))
        logger.info(f"BM25 sözlüksel indeks kuruldu: {len(texts)} child chunk.")
        return self

    # ── iç yardımcılar ────────────────────────────────────────────────
    def _dense_pids(self, query: str) -> List[str]:
        hits = self.vectorstore.similarity_search(query, k=self.pool)
        return [h.metadata.get(self.id_key) for h in hits]

    def _lexical_pids(self, query: str) -> List[str]:
        import numpy as np
        scores = np.asarray(self._bm25.get_scores(code_tokens(query)))
        order = (-scores).argsort()[: self.pool]
        return [self._child_pids[i] for i in order]

    def _fuse(self, ranked_lists: List[List[str]]) -> List[str]:
        """Reciprocal Rank Fusion: skor = Σ 1/(rrf_k + rank)."""
        score: Dict[str, float] = {}
        for lst in ranked_lists:
            seen = set()
            for rank, pid in enumerate(lst):
                if pid is None or pid in seen:
                    continue
                seen.add(pid)
                score[pid] = score.get(pid, 0.0) + 1.0 / (self.rrf_k + rank)
        return [pid for pid, _ in sorted(score.items(), key=lambda kv: -kv[1])]

    # ── BaseRetriever arayüzü ─────────────────────────────────────────
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        lists = [self._dense_pids(query)]
        if self.use_bm25 and self._bm25 is not None:
            lists.append(self._lexical_pids(query))

        ordered = self._fuse(lists) if len(lists) > 1 else [
            p for p in lists[0] if p is not None
        ]

        # parent'a maple (dedup sırayı korur), eksik parent'ları sessizce atma
        out: List[Document] = []
        want = ordered[: self.k * 4] or []
        fetched = self.docstore.mget(want)
        missing = 0
        for pid, doc in zip(want, fetched):
            if doc is None:
                missing += 1
                continue
            out.append(doc)
            if len(out) >= self.k:
                break
        if missing:
            # Eski/bayat vektörler docstore'da karşılığı olmayan parent'a işaret
            # ediyorsa ParentDocumentRetriever bunları SESSİZCE düşürür ve
            # bağlam beklenenden küçük olur. Artık görünür.
            logger.warning(
                f"Docstore'da karşılığı olmayan {missing} parent id atlandı "
                f"(bayat Chroma koleksiyonu olabilir — --rebuild ile çözülür)."
            )
        return out


def build_hybrid_retriever(vectorstore, docstore, k: int = 10, pool: int = 40,
                           use_bm25: bool = True) -> HybridParentRetriever:
    r = HybridParentRetriever(
        vectorstore=vectorstore, docstore=docstore,
        k=k, pool=pool, use_bm25=use_bm25,
    )
    return r.build_lexical_index()

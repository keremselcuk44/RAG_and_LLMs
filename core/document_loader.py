import os
from pathlib import Path
from typing import List, Optional, Sequence
from langchain_core.documents import Document
from config.settings import (
    SUPPORTED_EXTENSIONS, IGNORED_DIRS, EXCLUDED_EXTENSIONS,
    EXCLUDED_FILENAME_PATTERNS, EXCLUDED_FILENAME_PREFIXES,
    MAX_FILES, INCLUDE_SUBDIRS, IGNORED_PATH_PREFIXES,
)
import logging

logger = logging.getLogger("rag_pipeline")

EXTENSION_TO_LANGUAGE = {
    ".cs": "csharp", ".xaml": "xml", ".xml": "xml", ".py": "python", ".go": "go"
}

# İzin verilen uzantılar config/settings.py'den gelir (.cs, .xaml, .go ...)


def _content_sha256(documents: List[Document]) -> str:
    import hashlib
    h = hashlib.sha256()
    for d in sorted(documents, key=lambda d: d.metadata["relative_path"]):
        h.update(d.metadata["relative_path"].encode("utf-8") + b"\0")
        h.update(d.page_content.replace("\r\n", "\n").encode("utf-8") + b"\0")
    return h.hexdigest()


def corpus_manifest(documents: List[Document], folder_path: str,
                    subdirs: Optional[Sequence[str]] = None) -> dict:
    """İndekslenen korpusun yeniden-üretilebilir tanımını döner.

    NEDEN: Kubernetes koşusunda kullanılan `INCLUDE_SUBDIRS` kapsamı hiçbir
    yere kaydedilmediği için, sonradan o korpus üzerinde Recall@k ölçümü
    YAPILAMADI (bkz. ROOT_CAUSE_REPORT.md §8.1). Sonuçların yanına korpusun
    kök yolu, kapsamı, dosya sayısı ve varsa git commit'i yazılır.
    """
    import subprocess
    from collections import Counter

    folder = Path(folder_path).resolve()
    sha = None
    dirty = None
    try:
        sha = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip() or None
        st = subprocess.run(["git", "-C", str(folder), "status", "--porcelain"],
                            capture_output=True, text=True, timeout=10).stdout
        dirty = bool(st.strip())
    except Exception:
        pass

    ext_counts = Counter(d.metadata.get("extension", "?") for d in documents)

    # Embedding yapılandırması İNDEKSİ BELİRLER: model değişince vektör uzayı
    # da değişir, asimetrik prefix değişince sorgu-belge hizalaması değişir.
    # Manifest bunları kaydetmezse bir koşunun retrieval sayıları yeniden
    # üretilemez (bkz. ROOT_CAUSE_REPORT.md §4 — prefix'siz ablasyon sorunu).
    from config import settings as _cfg
    _emb_model = {
        "local": _cfg.LOCAL_EMBEDDING_MODEL,
        "ollama": _cfg.OLLAMA_EMBEDDING_MODEL,
        "gemini": _cfg.GEMINI_EMBEDDING_MODEL,
    }.get(_cfg.EMBEDDING_PROVIDER, _cfg.EMBEDDING_MODEL)
    _qp, _dp = _cfg.resolve_embed_prefixes(_emb_model)

    man = {
        "embedding": {
            "provider": _cfg.EMBEDDING_PROVIDER,
            "model": _emb_model,
            "query_prefix": _qp,
            "doc_prefix": _dp,
            "child_chunk": [_cfg.CHILD_CHUNK_SIZE, _cfg.CHILD_CHUNK_OVERLAP],
            "parent_chunk": [_cfg.PARENT_CHUNK_SIZE, _cfg.PARENT_CHUNK_OVERLAP],
            "retrieval_k": _cfg.RETRIEVAL_K,
            "inject_path_header": _cfg.INJECT_PATH_HEADER,
            "hybrid": _cfg.HYBRID_RETRIEVAL,
        },
        "root": str(folder),
        "subdirs": list(subdirs) if subdirs else [],
        "n_files": len(documents),
        "extensions": dict(sorted(ext_counts.items(), key=lambda kv: -kv[1])),
        "total_chars": sum(len(d.page_content) for d in documents),
        "git_commit": sha,
        "git_dirty": dirty,
        # İçerik özeti: (göreli yol, metin) çiftlerinin sha256'sı. .git'i
        # olmayan bir kopyada (Kaggle'a zip ile yüklenen PayApp) korpusun
        # ön-kayıtlı korpusla birebir aynı olduğunu doğrulamanın tek yolu.
        # Metin Python'un universal-newline okumasından geldiği için CRLF/LF
        # farkından etkilenmez.
        "content_sha256": _content_sha256(documents),
        "files": sorted(d.metadata["relative_path"] for d in documents),
    }
    if dirty:
        logger.warning(
            f"Korpus deposu KİRLİ (commit'lenmemiş değişiklik var): {folder}. "
            f"Yeniden-üretilebilirlik için korpusu bir commit'e sabitleyin."
        )
    logger.info(
        f"Embedding: {man['embedding']['provider']}:{man['embedding']['model']} "
        f"(query_prefix={man['embedding']['query_prefix']!r})"
    )
    logger.info(
        f"Korpus manifesti: {man['n_files']} dosya, {man['total_chars']} karakter, "
        f"uzantılar={man['extensions']}, commit={sha[:8] if sha else 'yok'}"
        f"{' (kirli)' if dirty else ''}, subdirs={man['subdirs'] or 'tüm repo'}"
    )
    return man


def _iter_files(roots: Sequence[Path]):
    """IGNORED_DIRS'i budayan, symlink dizinlerini TAKİP ETMEYEN dosya gezici.

    Kubernetes repo'sunda vendor/ -> staging/ symlink'leri olduğu için
    followlinks=False kritik (aksi halde her şey çiftlenir / döngüye girer).
    """
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            # Alt dizin taramasını yerinde buda (os.walk bunu dikkate alır)
            dirnames[:] = [
                d for d in dirnames
                if d not in IGNORED_DIRS and not os.path.islink(os.path.join(dirpath, d))
            ]
            for fname in filenames:
                fp = Path(dirpath) / fname
                if not fp.is_symlink():
                    yield fp


def load_code_files(
    folder_path: str,
    subdirs: Optional[Sequence[str]] = None,
    max_files: Optional[int] = None,
) -> List[Document]:
    """Sadece iş mantığını içeren dosyaları okur, derleme çıktılarını (obj, bin) atlar.

    subdirs   : repo köküne göreli alt dizinler (ör. ["pkg/scheduler"]). Verilmezse
                config.INCLUDE_SUBDIRS, o da boşsa tüm repo taranır.
    max_files : 0/None = sınırsız. Verilmezse config.MAX_FILES kullanılır.
    """
    folder = Path(folder_path).resolve()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Geçerli bir klasör bulunamadı: {folder}")

    sel = list(subdirs) if subdirs is not None else INCLUDE_SUBDIRS
    if sel:
        roots = []
        for s in sel:
            p = (folder / s).resolve()
            if p.is_dir():
                roots.append(p)
            else:
                logger.warning(f"Alt dizin bulunamadı, atlanıyor: {p}")
        if not roots:
            raise FileNotFoundError(f"Belirtilen alt dizinlerin hiçbiri yok: {sel}")
        logger.info(f"Kapsam sınırlı: {[str(r.relative_to(folder)) for r in roots]}")
    else:
        roots = [folder]

    cap = MAX_FILES if max_files is None else max_files
    documents: List[Document] = []
    scanned = 0
    skipped_prefix = 0
    skipped_generated = 0

    for file_path in _iter_files(roots):
        ext = file_path.suffix.lower()
        if ext in EXCLUDED_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
            continue

        # Test ve otomatik üretilmiş dosyaları atla (Go / Python / C#).
        # Alt-dize desenleri ile ÖN EK desenleri ayrı: bkz. config/settings.py
        name = file_path.name
        if (any(pat in name for pat in EXCLUDED_FILENAME_PATTERNS)
                or name.startswith(EXCLUDED_FILENAME_PREFIXES)):
            skipped_generated += 1
            continue

        # Şablon iskeleti dizinlerini atla (MAUI Platforms/ ve Properties/).
        # Göreli yol repo köküne göre hesaplanır, --subdirs kapsamından bağımsız.
        try:
            rel_from_root = str(file_path.relative_to(folder)).replace("\\", "/")
        except ValueError:
            rel_from_root = file_path.name
        if IGNORED_PATH_PREFIXES and rel_from_root.startswith(IGNORED_PATH_PREFIXES):
            skipped_prefix += 1
            continue

        try:
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = file_path.read_text(encoding="latin-1")

            if len(content.strip()) < 20:
                continue

            # POSIX ayırıcıya normalize et: Windows'ta ters eğik çizgi gelirdi
            # ("Services\FirebaseService.cs"), oysa referans cevaplar ve soru
            # metinleri düz eğik çizgi kullanıyor ("Services/FirebaseService.cs").
            # Dosya yolu artık bağlama basıldığı için (bkz. generation/chains.py)
            # bu fark modelin ürettiği yolun referansla eşleşmesini engelliyordu.
            relative_path = str(file_path.relative_to(folder)).replace("\\", "/")
            doc = Document(
                page_content=content,
                metadata={
                    "source": str(file_path),
                    "file_name": file_path.name,
                    "relative_path": relative_path,
                    "extension": ext,
                    "language": EXTENSION_TO_LANGUAGE.get(ext, "bilinmiyor"),
                },
            )
            documents.append(doc)
            scanned += 1
            if cap and scanned >= cap:
                logger.warning(f"MAX_FILES={cap} sınırına ulaşıldı, tarama durduruldu.")
                break
        except Exception as exc:
            logger.warning(f"Okunamadı {file_path}: {exc}")

    # Deterministik indeksleme için sırala
    documents.sort(key=lambda d: d.metadata["relative_path"])
    logger.info(f"{len(documents)} geçerli kod dosyası başarıyla yüklendi.")
    if skipped_prefix or skipped_generated:
        logger.info(
            f"Korpus dışı bırakıldı → şablon iskeleti: {skipped_prefix}, "
            f"üretilmiş/test: {skipped_generated} "
            f"(prefix filtresi: {list(IGNORED_PATH_PREFIXES) or 'yok'})"
        )
    return documents

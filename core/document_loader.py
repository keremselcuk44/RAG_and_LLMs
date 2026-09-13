import os
from pathlib import Path
from typing import List, Optional, Sequence
from langchain_core.documents import Document
from config.settings import (
    SUPPORTED_EXTENSIONS, IGNORED_DIRS, EXCLUDED_EXTENSIONS,
    EXCLUDED_FILENAME_PATTERNS, MAX_FILES, INCLUDE_SUBDIRS,
)
import logging

logger = logging.getLogger("rag_pipeline")

EXTENSION_TO_LANGUAGE = {
    ".cs": "csharp", ".xaml": "xml", ".xml": "xml", ".py": "python", ".go": "go"
}

# İzin verilen uzantılar config/settings.py'den gelir (.cs, .xaml, .go ...)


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

    for file_path in _iter_files(roots):
        ext = file_path.suffix.lower()
        if ext in EXCLUDED_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
            continue

        # Test ve otomatik üretilmiş dosyaları atla (Go/Kubernetes)
        if any(pat in file_path.name for pat in EXCLUDED_FILENAME_PATTERNS):
            continue

        try:
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = file_path.read_text(encoding="latin-1")

            if len(content.strip()) < 20:
                continue

            relative_path = str(file_path.relative_to(folder))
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
    return documents

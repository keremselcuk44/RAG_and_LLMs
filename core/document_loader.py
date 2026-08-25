from pathlib import Path
from typing import List
from langchain_core.documents import Document
from config.settings import SUPPORTED_EXTENSIONS, IGNORED_DIRS, EXCLUDED_EXTENSIONS
import logging

logger = logging.getLogger("rag_pipeline")

EXTENSION_TO_LANGUAGE = {
    ".cs": "csharp", ".xaml": "xml", ".xml": "xml", ".py": "python"
}

# Sadece .cs ve .xaml dosyalarının okunmasına izin veriyoruz
SUPPORTED_EXTENSIONS = {".cs", ".xaml"}

def load_code_files(folder_path: str) -> List[Document]:
    """Sadece iş mantığını içeren dosyaları okur, derleme çıktılarını (obj, bin) atlar."""
    folder = Path(folder_path).resolve()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Geçerli bir klasör bulunamadı: {folder}")

    documents: List[Document] = []
    
    for file_path in folder.rglob("*"):
        if file_path.is_dir():
            continue

        # Dizin ve Uzantı Filtrelemesi
        if any(part in IGNORED_DIRS for part in file_path.parts):
            continue
            
        ext = file_path.suffix.lower()
        if ext in EXCLUDED_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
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
        except Exception as exc:
            logger.warning(f"Okunamadı {file_path}: {exc}")

    logger.info(f"{len(documents)} geçerli kod dosyası başarıyla yüklendi.")
    return documents
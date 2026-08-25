import os
from pathlib import Path

# ── 1. SAĞLAYICI AYARLARI ───────────────────────────────────────────────────
PROVIDER = "ollama"           # "ollama", "openai", "gemini"
EMBEDDING_PROVIDER = "local"  # "local", "openai", "gemini"

# Model Seçimleri
OLLAMA_CHAT_MODEL = "qwen2.5-coder:7b"
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
#

CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

GEMINI_CHAT_MODEL = "gemini-2.0-flash"
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"

# ── 2. RETRIEVAL (RAG) AYARLARI ──────────────────────────────────────────────
RETRIEVAL_K = 10
CHILD_CHUNK_SIZE = 300       # Plan B: Hassas retrieval için küçültüldü
CHILD_CHUNK_OVERLAP = 50
PARENT_CHUNK_SIZE = 1500     # Plan B: Bağlam bütünlüğü için büyük bırakıldı
PARENT_CHUNK_OVERLAP = 200
TEMPERATURE = 0.1
CHROMA_PERSIST_DIR = "./chroma_db"

# ── 3. DOSYA FİLTRELEME (Problem 1 Çözümü) ───────────────────────────────────
SUPPORTED_EXTENSIONS = {
    ".cs", ".xaml", ".xml",  # C# .NET MAUI odaklı
}

IGNORED_DIRS = {
    "obj", "bin", "Debug", "Release",
    ".git", ".vs", ".idea", ".vscode",
    "__pycache__", "node_modules", "dist", "build",
}

EXCLUDED_EXTENSIONS = {
    ".json", ".lock", ".log", ".tmp", ".user", ".suo", ".sln", ".csproj",
}
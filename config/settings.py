import os


def _env_str(key: str, default: str) -> str:
    val = os.getenv(key)
    return val.strip() if val and val.strip() else default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, "").strip())
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "").strip())
    except (TypeError, ValueError):
        return default


# ── 1. SAĞLAYICI AYARLARI ───────────────────────────────────────────────────
# Artık hepsi ortam değişkeninden ezilebilir (Kaggle/Colab hücrelerinde pratik).
PROVIDER = _env_str("PROVIDER", "ollama")                 # "ollama", "openai", "gemini"
EMBEDDING_PROVIDER = _env_str("EMBEDDING_PROVIDER", "local")  # "local", "openai", "gemini"

# Model Seçimleri
OLLAMA_CHAT_MODEL = _env_str("OLLAMA_MODEL", "qwen2.5-coder:7b")
LOCAL_EMBEDDING_MODEL = _env_str("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CHAT_MODEL = _env_str("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = _env_str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

GEMINI_CHAT_MODEL = _env_str("GEMINI_CHAT_MODEL", "gemini-2.0-flash")
GEMINI_EMBEDDING_MODEL = _env_str("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")

# Yerel embedding cihazı: "auto" ise CUDA varsa GPU, yoksa CPU seçilir.
EMBED_DEVICE = _env_str("EMBED_DEVICE", "auto")
EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 64)

# ── 2. RETRIEVAL (RAG) AYARLARI ──────────────────────────────────────────────
RETRIEVAL_K = _env_int("RETRIEVAL_K", 10)
CHILD_CHUNK_SIZE = _env_int("CHILD_CHUNK_SIZE", 300)       # Plan B: Hassas retrieval için küçültüldü
CHILD_CHUNK_OVERLAP = _env_int("CHILD_CHUNK_OVERLAP", 50)
PARENT_CHUNK_SIZE = _env_int("PARENT_CHUNK_SIZE", 1500)   # Plan B: Bağlam bütünlüğü için büyük bırakıldı
PARENT_CHUNK_OVERLAP = _env_int("PARENT_CHUNK_OVERLAP", 200)
TEMPERATURE = _env_float("TEMPERATURE", 0.1)
CHROMA_PERSIST_DIR = _env_str("CHROMA_PERSIST_DIR", "./chroma_db")

# İndeksleme sırasında Chroma'ya kaç parent belge birden gönderilsin.
INDEX_BATCH_SIZE = _env_int("INDEX_BATCH_SIZE", 50)

# ── 3. KAPSAM / ÖLÇEK KONTROLÜ ──────────────────────────────────────────────
# Büyük repolarda (Kubernetes gibi) testi yönetilebilir tutmak için.
#   MAX_FILES      : 0 = sınırsız. >0 ise ilk N dosyadan sonrası atlanır.
#   INCLUDE_SUBDIRS: virgülle ayrılmış, repo köküne göreli alt dizinler
#                    (ör. "pkg/scheduler,pkg/controller"). Boşsa tüm repo taranır.
MAX_FILES = _env_int("MAX_FILES", 0)
INCLUDE_SUBDIRS = [
    s.strip().replace("\\", "/").strip("/")
    for s in _env_str("INCLUDE_SUBDIRS", "").split(",")
    if s.strip()
]

# ── 4. DOSYA FİLTRELEME ─────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {
    ".cs", ".xaml", ".xml",  # C# .NET MAUI odaklı
    ".go",                   # Go (Kubernetes vb.)
    ".py",                   # Python
}
# İhtiyaç halinde ortamdan uzantı ekle: RAG_EXTRA_EXTENSIONS=".md,.rst"
SUPPORTED_EXTENSIONS |= {
    e if e.startswith(".") else f".{e}"
    for e in (x.strip().lower() for x in _env_str("RAG_EXTRA_EXTENSIONS", "").split(","))
    if e
}

IGNORED_DIRS = {
    "obj", "bin", "Debug", "Release",
    ".git", ".vs", ".idea", ".vscode",
    "__pycache__", "node_modules", "dist", "build",
    "vendor", "testdata", "third_party", "_output", "hack",  # Go / Kubernetes gürültüsü
}
# NOT: Kubernetes'te gerçek kaynak staging/src/k8s.io/* altındadır; vendor/ oraya
# symlink'lidir. vendor zaten IGNORED, symlink dizinleri de takip edilmiyor
# (os.walk followlinks=False), bu yüzden 'staging' HARİÇ TUTULMAZ — API kodu oradadır.

EXCLUDED_EXTENSIONS = {
    ".json", ".lock", ".log", ".tmp", ".user", ".suo", ".sln", ".csproj",
}

# Go projelerinde test ve otomatik üretilmiş dosyaları dokümantasyon dışı bırak
EXCLUDED_FILENAME_PATTERNS = ("_test.go", "zz_generated", ".pb.go", "generated.pb.go")

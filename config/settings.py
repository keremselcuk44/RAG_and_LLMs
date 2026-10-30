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
# ÖN-KAYITLI KARAR (PREREGISTRATION.md §3): all-MiniLM-L6-v2 — yayınlanan
# baz çizgisi. bge-base-en-v1.5'e geçiş GERİ ALINDI.
#
# NEDEN: bge'nin PayApp'teki recall kazancı (0.600 -> 0.800, 15 soru) altın
# etiketleri üreten regex'in bir hatasına dayanıyordu (`X.xaml.cs` -> `X.xaml`).
# Sabitlenmiş elle etiketlerle (gold/payapp.json, 20 soru, aynı korpus) bge
# recall'u DÜŞÜRÜYOR: MiniLM 0.850 -> bge 0.750; Kubernetes'te eşit (0.833),
# urllib3'te ikisi de 1.000. Tutarlı tek kazanç MRR. Uçtan uca PayApp
# RAG−vanilla farkı da bge ile +1.00'dan +0.30'a iniyor
# (ROOT_CAUSE_REPORT.md §12.2, §12.3, §12.5a).
# bge-base + önek tam koşudan SONRA yalnız retrieval-only ablasyon olarak
# raporlanır: LOCAL_EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 python run_retrieval_eval.py ...
# Önek mekanizması (EMBED_PREFIX_REGISTRY) kodda kalır; simetrik MiniLM'de
# devre dışıdır.
#
# NOT — arctic-embed de benimsenmedi. Code-To-Paper'ın en iyi modeli (0.92
# faithfulness) ve MTEB'de birinci olmasına rağmen BİZİM kod korpusunda
# MiniLM'den DAHA KÖTÜ ölçüldü (Recall@10 0.600, AllGold 0.439). MTEB düz
# metin sıralaması kod/tanımlayıcı getirimine taşınmıyor; model seçimi
# ölçümle yapılmalı, benchmark sıralamasıyla değil.
LOCAL_EMBEDDING_MODEL = _env_str("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OLLAMA_EMBEDDING_MODEL = _env_str("OLLAMA_EMBEDDING_MODEL", "snowflake-arctic-embed")

CHAT_MODEL = _env_str("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = _env_str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

GEMINI_CHAT_MODEL = _env_str("GEMINI_CHAT_MODEL", "gemini-2.0-flash")
GEMINI_EMBEDDING_MODEL = _env_str("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")

# Yerel embedding cihazı: "auto" ise CUDA varsa GPU, yoksa CPU seçilir.
EMBED_DEVICE = _env_str("EMBED_DEVICE", "auto")
EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 64)

# ── 1b. ASİMETRİK EMBEDDING TALİMATI (query / passage prefix) ───────────────
# bge-*, e5-*, snowflake-arctic-* ve nomic-embed-text ASİMETRİK retrieval
# modelleridir: sorgu ile belge AYRI talimat öneki ile kodlanmak üzere
# eğitilmişlerdir. Önek verilmezse sorgu, modelin hiç görmediği bir dağılımdan
# gelir ve geri getirim belirgin biçimde bozulur.
#
# NEDEN EKLENDİ: ROOT_CAUSE_REPORT.md §4'teki embedding ablasyonu bu önekleri
# UYGULAMADAN yapılmıştı; e5-base-v2 bu yüzden mevcut modelin ALTINDA ölçüldü
# (Recall 0.700, GoldPrec 0.145) ve "embedding modeli ikincil" sonucuna varıldı.
# O ölçüm asimetrik modelleri sakatlanmış hâlde test ettiği için geçersizdi.
#
# Öneki modelin kendisi belirler; aşağıdaki tablo model adına göre otomatik
# seçer. Ortamdan ezmek için: EMBED_QUERY_PREFIX / EMBED_DOC_PREFIX
# (prefix'i bilinçli KAPATMAK için "none" yaz — boş string "verilmemiş" sayılır).
EMBED_PREFIX_REGISTRY = {
    # model adı alt-dizesi (küçük harf) -> (query öneki, belge öneki)
    "bge-": ("Represent this sentence for searching relevant passages: ", ""),
    "arctic-embed": ("Represent this sentence for searching relevant passages: ", ""),
    "e5-": ("query: ", "passage: "),
    "nomic-embed": ("search_query: ", "search_document: "),
    "gte-": ("", ""),
    "all-minilm": ("", ""),      # simetrik
    "all-mpnet": ("", ""),       # simetrik
}
_QP = _env_str("EMBED_QUERY_PREFIX", "__auto__")
_DP = _env_str("EMBED_DOC_PREFIX", "__auto__")
EMBED_QUERY_PREFIX = None if _QP == "__auto__" else ("" if _QP.lower() in {"none", "off", "-"} else _QP)
EMBED_DOC_PREFIX = None if _DP == "__auto__" else ("" if _DP.lower() in {"none", "off", "-"} else _DP)


def resolve_embed_prefixes(model_name: str):
    """(query_prefix, doc_prefix) — ortam ezmesi varsa onu, yoksa tabloyu kullanır."""
    name = (model_name or "").lower()
    auto_q, auto_d = "", ""
    for key, (q, d) in EMBED_PREFIX_REGISTRY.items():
        if key in name:
            auto_q, auto_d = q, d
            break
    return (
        auto_q if EMBED_QUERY_PREFIX is None else EMBED_QUERY_PREFIX,
        auto_d if EMBED_DOC_PREFIX is None else EMBED_DOC_PREFIX,
    )


# ── 2. RETRIEVAL (RAG) AYARLARI ──────────────────────────────────────────────
RETRIEVAL_K = _env_int("RETRIEVAL_K", 10)
CHILD_CHUNK_SIZE = _env_int("CHILD_CHUNK_SIZE", 300)       # Plan B: Hassas retrieval için küçültüldü
CHILD_CHUNK_OVERLAP = _env_int("CHILD_CHUNK_OVERLAP", 50)
# 1500 -> 800: ablasyonda Recall@10 değişmiyor (parent boyutu 800-2500 arası
# recall'a etkisiz) ama dönen her parent'ın altın dosyadan gelme oranı
# (GoldPrec@10) artıyor: 0.355 -> 0.386. Daha küçük parent = aynı 10 slotta
# daha az alakasız metin.
PARENT_CHUNK_SIZE = _env_int("PARENT_CHUNK_SIZE", 800)
PARENT_CHUNK_OVERLAP = _env_int("PARENT_CHUNK_OVERLAP", 100)
TEMPERATURE = _env_float("TEMPERATURE", 0.1)
# Ollama bağlam penceresi AÇIKÇA verilir. Varsayılan sürüme göre değişir
# (yerelde 4096) ve aşan prompt'u BAŞTAN kırpar — RAG prompt'unda talimatlar
# ve en üst sıradaki parçalar baştadır, yani sessizce silinirler.
# Ölçüldü (ROOT_CAUSE_REPORT.md §12.1): 5841 token'lık prompt 2050'ye kırpıldı.
OLLAMA_NUM_CTX = _env_int("OLLAMA_NUM_CTX", 8192)
CHROMA_PERSIST_DIR = _env_str("CHROMA_PERSIST_DIR", "./chroma_db")

# ── 2b. PROVENANCE (DOSYA YOLU) ENJEKSİYONU ─────────────────────────────────
# Chunk metninin başına "// file: <relative_path>" satırı eklenir.
#
# NEDEN: Referans cevapların %75'i (PayApp) kaynak dosya adı içeriyor ve jüri
# rubriği dosya adlarını AÇIKÇA ödüllendiriyor ("including specific
# file/class/identifier names"). Ama retrieved_contexts yalnızca page_content
# taşıdığı için, altın dosya adlarının %0'ı modele ulaşıyordu — RAG koşulu
# rubriğin bu bileşenini kazanmaya yapısal olarak muktedir değildi.
# Ölçülen etki (PayApp, 20 soru, pinlenmiş korpus, GERÇEK pipeline uçtan uca):
#   Recall@10 0.700 -> 0.900, GoldPrec@10 0.170 -> 0.367, MRR 0.453 -> 0.607
#   ve altın dosya adının bağlamda görünürlüğü %0 -> %90.
INJECT_PATH_HEADER = _env_str("INJECT_PATH_HEADER", "1") not in {"0", "false", "False"}

# ── 2c. HİBRİT GETİRİM (dense + BM25) ───────────────────────────────────────
# TrustedUtcNow gibi spesifik tanımlayıcıları yakalamak için sözlüksel arama.
HYBRID_RETRIEVAL = _env_str("HYBRID_RETRIEVAL", "0") not in {"0", "false", "False"}
# Parent'a maplemeden önce kaç child çekilsin (dedup sonrası k parent kalır).
RETRIEVAL_POOL = _env_int("RETRIEVAL_POOL", 40)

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

# .NET MAUI şablon iskeleti: Platforms/* ve Properties/* dosyaları proje
# oluşturulurken Visual Studio tarafından üretilir, iş mantığı içermez.
# Korpusun yalnızca %3'ü (61/2003 child chunk) olmalarına rağmen 20 sorunun
# 6'sında top-10'a giriyorlardı: çok kısa + jenerik oldukları için gömme
# uzayında "hub" davranıp her sorguya orta-yüksek benzerlik veriyorlar.
# Çıkarılınca (PayApp, retrieval-only, 89 dosyalık anlık görüntü):
# Recall@10 0.900 -> 0.950. (92 dosyalık pinlenmiş korpusta kazanç
# GoldPrec'te görünüyor: 0.333 -> 0.351.)
# Virgüllü liste ile ezilebilir:  RAG_IGNORED_PREFIXES="Platforms/,Properties/"
# Filtreyi tamamen KAPATMAK için "none" yaz (boş string işe yaramaz: _env_str
# boş değeri "verilmemiş" sayıp varsayılana döner — A/B testinde taban çizgisini
# sessizce bozduğu için bu sentinel eklendi).
_prefix_raw = _env_str("RAG_IGNORED_PREFIXES", "Platforms/,Properties/")
IGNORED_PATH_PREFIXES = () if _prefix_raw.strip().lower() in {"none", "off", "-"} else tuple(
    s.strip().replace("\\", "/").strip("/") + "/"
    for s in _prefix_raw.split(",")
    if s.strip()
)
# NOT: Kubernetes'te gerçek kaynak staging/src/k8s.io/* altındadır; vendor/ oraya
# symlink'lidir. vendor zaten IGNORED, symlink dizinleri de takip edilmiyor
# (os.walk followlinks=False), bu yüzden 'staging' HARİÇ TUTULMAZ — API kodu oradadır.

EXCLUDED_EXTENSIONS = {
    ".json", ".lock", ".log", ".tmp", ".user", ".suo", ".sln", ".csproj",
}

# Test ve otomatik üretilmiş dosyaları dokümantasyon dışı bırak.
#   Go/Kubernetes : _test.go, zz_generated, *.pb.go
#   Python/urllib3: test_*.py, *_test.py, conftest.py
#   C#/.NET MAUI  : *.g.cs / *.g.i.cs / *.Designer.cs / AssemblyInfo.cs
#                   (XAML derleyicisinin ürettiği kod-arkası dosyalar; normalde
#                    obj/ altında olurlar ama bazı şablonlar proje köküne de koyar)
#   Kimlik bilgisi: *.Secret.cs (PayApp'te .gitignore'daki Constants.Secret.cs
#                   Firebase Web API anahtarını tutar). Korpus çalışma klasöründen
#                   okunsa bile indekse girmesin — Amendment 5.
# Alt-dize (substring) olarak eşleşenler — hepsi nokta içerdiği için güvenli.
EXCLUDED_FILENAME_PATTERNS = (
    "_test.go", "zz_generated", ".pb.go", "generated.pb.go",
    "_test.py", "conftest.py",
    ".g.cs", ".g.i.cs", ".Designer.cs", "AssemblyInfo.cs",
    ".Secret.cs",
)
# ÖN EK olarak eşleşenler — alt-dize olarak kullanılamazlar.
# ("test_" alt-dize sayılsa "latest_config.py" gibi meşru dosyalar da
#  sessizce korpus dışı kalırdı: "latest_" dizisi "test_" içeriyor.)
EXCLUDED_FILENAME_PREFIXES = ("test_",)

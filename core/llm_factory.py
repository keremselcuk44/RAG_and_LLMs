import os
import logging
from langchain_core.embeddings import Embeddings
from config.settings import (
    PROVIDER, EMBEDDING_PROVIDER, TEMPERATURE, OLLAMA_NUM_CTX,
    OLLAMA_CHAT_MODEL, CHAT_MODEL, GEMINI_CHAT_MODEL,
    LOCAL_EMBEDDING_MODEL, EMBEDDING_MODEL, GEMINI_EMBEDDING_MODEL,
    OLLAMA_EMBEDDING_MODEL, EMBED_DEVICE, EMBED_BATCH_SIZE,
    resolve_embed_prefixes,
)

logger = logging.getLogger("rag_pipeline")


def _resolve_device(requested: str) -> str:
    """EMBED_DEVICE='auto' ise ortamı yoklayıp cuda/cpu seçer."""
    if requested and requested.lower() != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"



class PrefixedEmbeddings(Embeddings):
    """Asimetrik retrieval modelleri icin query/passage talimat oneki uygular.

    bge-*, e5-*, snowflake-arctic-* ve nomic-embed-text sorgu ile belgeyi AYRI
    onekle kodlanmak uzere egitilmistir. Onek verilmezse sorgu vektoru modelin
    egitimde hic gormedigi bir dagilimdan gelir; sorgu-belge hizalamasi bozulur.
    Bu sarmalayici oneki DOGRU TARAFA uygular: `embed_query` sorgu onekini,
    `embed_documents` belge onekini kullanir.

    Oneki metne burada ekliyoruz, indeksleme oncesi chunk metnine DEGIL: boylece
    onek gomme girdisine girer ama Chroma'da saklanan dokuman metnini ve
    generation'a giden baglami kirletmez.
    """

    def __init__(self, inner, query_prefix: str = "", doc_prefix: str = ""):
        self._inner = inner
        self.query_prefix = query_prefix or ""
        self.doc_prefix = doc_prefix or ""

    def embed_documents(self, texts):
        if self.doc_prefix:
            texts = [self.doc_prefix + t for t in texts]
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(self.query_prefix + text)

    async def aembed_documents(self, texts):
        if self.doc_prefix:
            texts = [self.doc_prefix + t for t in texts]
        return await self._inner.aembed_documents(texts)

    async def aembed_query(self, text):
        return await self._inner.aembed_query(self.query_prefix + text)

    def __getattr__(self, item):
        return getattr(self._inner, item)


def _maybe_prefix(inner, model_name: str):
    """Model adina gore onek secer; onek gerekmiyorsa sarmalayici EKLEMEZ."""
    qp, dp = resolve_embed_prefixes(model_name)
    if not qp and not dp:
        logger.info(f"Embedding '{model_name}' simetrik — talimat oneki uygulanmiyor.")
        return inner
    logger.info(
        f"Asimetrik embedding '{model_name}': query_prefix={qp!r} doc_prefix={dp!r}"
    )
    return PrefixedEmbeddings(inner, qp, dp)


def get_llm(model_name: str = None, verbose: bool = False):
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        target = model_name or os.getenv("OLLAMA_MODEL", OLLAMA_CHAT_MODEL)
        logger.info(f"Ollama başlatılıyor: {target}")
        return ChatOllama(model=target, temperature=TEMPERATURE, num_ctx=OLLAMA_NUM_CTX, verbose=verbose)

    elif PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        logger.info(f"Gemini başlatılıyor: {GEMINI_CHAT_MODEL}")
        return ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=TEMPERATURE, verbose=verbose)

    else:
        from langchain_openai import ChatOpenAI
        logger.info(f"OpenAI başlatılıyor: {CHAT_MODEL}")
        return ChatOpenAI(model=CHAT_MODEL, temperature=TEMPERATURE, verbose=verbose)


def get_judge_llm(spec: str, temperature: float = 0.0):
    """Hakem (LLM-as-judge / RAGAS) modelini üretir.

    spec 'ollama:qwen2.5-coder:7b' / 'openai:gpt-4o-mini' / 'gemini:...' gibi
    sağlayıcı önekli olabilir; önek yoksa config.PROVIDER kullanılır.
    """
    head, sep, tail = spec.partition(":")
    if sep and head in {"ollama", "openai", "gemini"}:
        provider, model = head, tail
    else:
        provider, model = PROVIDER, spec

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model or OLLAMA_CHAT_MODEL, temperature=temperature, num_ctx=OLLAMA_NUM_CTX)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or GEMINI_CHAT_MODEL, temperature=temperature)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model or CHAT_MODEL, temperature=temperature)


def get_embeddings():
    """Embedding modelini kurar ve gerekiyorsa asimetrik onek sarmalayicisini takar.

    EMBEDDING_PROVIDER: "local" (HuggingFace), "ollama", "gemini", "openai".
    """
    if EMBEDDING_PROVIDER == "local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        device = _resolve_device(EMBED_DEVICE)
        logger.info(f"Yerel embedding: {LOCAL_EMBEDDING_MODEL} (device={device}, batch={EMBED_BATCH_SIZE})")
        inner = HuggingFaceEmbeddings(
            model_name=LOCAL_EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": EMBED_BATCH_SIZE},
        )
        return _maybe_prefix(inner, LOCAL_EMBEDDING_MODEL)

    elif EMBEDDING_PROVIDER == "ollama":
        # Atif verilen calismanin (Code-To-Paper) en iyi modeli
        # snowflake-arctic-embed yerel Ollama uzerinden servis ediliyor.
        from langchain_ollama import OllamaEmbeddings
        logger.info(f"Ollama embedding: {OLLAMA_EMBEDDING_MODEL}")
        inner = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)
        return _maybe_prefix(inner, OLLAMA_EMBEDDING_MODEL)

    elif EMBEDDING_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        logger.info(f"Gemini embedding: {GEMINI_EMBEDDING_MODEL}")
        return GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)

    else:
        from langchain_openai import OpenAIEmbeddings
        logger.info(f"OpenAI embedding: {EMBEDDING_MODEL}")
        return OpenAIEmbeddings(model=EMBEDDING_MODEL)

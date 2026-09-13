import os
import logging
from config.settings import (
    PROVIDER, EMBEDDING_PROVIDER, TEMPERATURE,
    OLLAMA_CHAT_MODEL, CHAT_MODEL, GEMINI_CHAT_MODEL,
    LOCAL_EMBEDDING_MODEL, EMBEDDING_MODEL, GEMINI_EMBEDDING_MODEL,
    EMBED_DEVICE, EMBED_BATCH_SIZE,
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


def get_llm(model_name: str = None, verbose: bool = False):
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        target = model_name or os.getenv("OLLAMA_MODEL", OLLAMA_CHAT_MODEL)
        logger.info(f"Ollama başlatılıyor: {target}")
        return ChatOllama(model=target, temperature=TEMPERATURE, verbose=verbose)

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
        return ChatOllama(model=model or OLLAMA_CHAT_MODEL, temperature=temperature)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or GEMINI_CHAT_MODEL, temperature=temperature)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model or CHAT_MODEL, temperature=temperature)


def get_embeddings():
    if EMBEDDING_PROVIDER == "local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        device = _resolve_device(EMBED_DEVICE)
        logger.info(f"Yerel embedding: {LOCAL_EMBEDDING_MODEL} (device={device}, batch={EMBED_BATCH_SIZE})")
        return HuggingFaceEmbeddings(
            model_name=LOCAL_EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": EMBED_BATCH_SIZE},
        )

    elif EMBEDDING_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        logger.info(f"Gemini embedding: {GEMINI_EMBEDDING_MODEL}")
        return GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)

    else:
        from langchain_openai import OpenAIEmbeddings
        logger.info(f"OpenAI embedding: {EMBEDDING_MODEL}")
        return OpenAIEmbeddings(model=EMBEDDING_MODEL)

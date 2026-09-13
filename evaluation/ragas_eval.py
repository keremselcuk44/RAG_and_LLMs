"""
================================================================================
evaluation/ragas_eval.py
================================================================================
RAGAS metriklerini hesaplar (ragas >= 0.4 API'si).
Yerel modeller (Ollama) için timeout / seri (max_workers=1) ayarları içerir.
Ayrıca "Ensemble Judge" (Çoklu Hakem Ortalaması) mimarisini destekler.
================================================================================
"""

import os
import sys
import json
import types
import warnings
import pandas as pd

# ── KRİTİK SIRA: torch (ve mümkünse sentence-transformers) HER ŞEYDEN ÖNCE ──
# Kaggle'da torch 2.10 + transformers 5.0, torch DOLAYLI import edilince
# "partially initialized module 'torch' has no attribute 'fx'" dairesel import
# hatası veriyor. Doğrudan ve ilk import bunu önler. Ayrıca aşağıdaki _load_ragas
# stub'ları sys.modules'a girmeden önce transformers tam yüklenmiş olmalı.
try:
    import torch  # noqa: F401
except Exception as _e:  # pragma: no cover
    print(f"[ragas_eval] torch ön-yükleme uyarısı: {_e}")
try:
    import sentence_transformers  # noqa: F401
except Exception:  # pragma: no cover
    pass


def _stub_missing(name: str) -> None:
    """Eksik modülü İYİ BİÇİMLİ bir stub ile doldurur (import'un geçmesi için).

    Bazı ragas sürümleri, langchain-community 0.4'te KALDIRILAN alt-modülleri
    (ör. langchain_community.chat_models.vertexai) modül düzeyinde import eder.
    Bu yollar bizim akışımızda (yerel ChatOllama hakem) hiç kullanılmıyor.
    Dunder'lar (`__file__`, `__spec__` …) için AttributeError yükseltiriz ki
    başka kütüphanelerin sys.modules taraması normal davransın.
    """
    if name in sys.modules:
        return
    m = types.ModuleType(name)
    m.__file__ = None
    m.__spec__ = None
    m.__path__ = []
    m.__all__ = []

    def _fake_getattr(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return type(attr, (), {})

    m.__getattr__ = _fake_getattr  # PEP 562
    sys.modules[name] = m


def _load_ragas():
    last_err = None
    for _ in range(20):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from ragas import evaluate, RunConfig
                from ragas.dataset_schema import EvaluationDataset
                from ragas.metrics import (
                    faithfulness, answer_relevancy, context_precision,
                )
            return (evaluate, RunConfig, EvaluationDataset,
                    faithfulness, answer_relevancy, context_precision)
        except ModuleNotFoundError as e:
            name = getattr(e, "name", "") or ""
            if not name.startswith(("langchain_community", "langchain.")):
                raise
            _stub_missing(name)
            last_err = e
    raise ImportError(f"ragas import edilemedi: {last_err}")


(evaluate, RunConfig, EvaluationDataset,
 faithfulness, answer_relevancy, context_precision) = _load_ragas()

# RAGAS <-> LangChain köprü sarmalayıcıları (yerel model kararlılığı için açıkça kullan)
try:
    from ragas.llms import LangchainLLMWrapper
except Exception:  # pragma: no cover
    LangchainLLMWrapper = None
try:
    from ragas.embeddings import LangchainEmbeddingsWrapper
except Exception:  # pragma: no cover
    LangchainEmbeddingsWrapper = None

from core.logger import logger
from core.llm_factory import get_embeddings, get_judge_llm
from config.settings import OLLAMA_CHAT_MODEL


def evaluate_with_ragas(results_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("RAGAS değerlendirmesi başlıyor (yerel modelde uzun sürebilir)...")

    if results_df.empty:
        return results_df

    # ── ragas >= 0.2 kolon adları: user_input / response / retrieved_contexts / reference
    samples = []
    for _, row in results_df.iterrows():
        try:
            ctx = json.loads(row["retrieved_contexts"])
            if not isinstance(ctx, list):
                ctx = [str(ctx)]
        except Exception:
            ctx = [str(row.get("retrieved_contexts", ""))]
        samples.append({
            "user_input": str(row["query"]),
            "response": str(row["rag_answer"]),
            "retrieved_contexts": [str(c) for c in ctx] or [""],
            "reference": str(row.get("expected_answer", "")),
        })
    dataset = EvaluationDataset.from_list(samples)

    try:
        import torch
        logger.info(f"[ragas] torch {torch.__version__} | CUDA görünür: {torch.cuda.is_available()}")
    except Exception as _te:
        logger.warning(f"[ragas] torch kontrolü başarısız: {_te}")

    ragas_embeddings = get_embeddings()
    if LangchainEmbeddingsWrapper is not None:
        ragas_embeddings = LangchainEmbeddingsWrapper(ragas_embeddings)

    # Paralel isteği kapat (yerel model timeout/kararlılık için en kritik nokta)
    custom_run_config = RunConfig(timeout=600, max_workers=1, max_retries=3)

    # ── DİNAMİK / ENSEMBLE HAKEM ──
    judge_env = os.environ.get("RAGAS_JUDGE_MODEL", OLLAMA_CHAT_MODEL).strip()
    if judge_env.lower() == "ensemble":
        judges = ["qwen2.5-coder:7b", "llama3:latest", "deepseek-coder:6.7b"]
        logger.info("🏆 ENSEMBLE JUDGE AKTİF: 3 modelin ortak kararı hesaplanacak.")
    else:
        judges = [judge_env]
        logger.info(f"⚖️ TEKİL HAKEM AKTİF: {judge_env}")

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision"]
    all_eval_results = []

    for judge_model in judges:
        logger.info(f"Hakem {judge_model} değerlendiriyor...")
        try:
            ragas_llm = get_judge_llm(judge_model)
            if LangchainLLMWrapper is not None:
                ragas_llm = LangchainLLMWrapper(ragas_llm)
            result = evaluate(
                dataset=dataset,
                metrics=[faithfulness, answer_relevancy, context_precision],
                llm=ragas_llm,
                embeddings=ragas_embeddings,
                run_config=custom_run_config,
                raise_exceptions=False,
                show_progress=True,
            )
            all_eval_results.append(result.to_pandas())
        except Exception as e:
            import traceback
            logger.error(f"❌ {judge_model} ile değerlendirme başarısız: {e}")
            traceback.print_exc()  # TAM hata izi (stdout)

    # NOT: Başarısız/eksik skorlar NaN olarak BIRAKILIR (0.0'a çevrilmez).
    # Hakem-kayırma (self-preference) analizinde 0.0, gerçek düşük skorla
    # karışıp bir hakemin ortalamasını sahte biçimde düşürür.
    if not all_eval_results:
        for col in metric_cols:
            results_df[f"ragas_{col}"] = float("nan")
        return results_df

    if len(all_eval_results) == 1:
        final_df = all_eval_results[0].reset_index(drop=True)
    else:
        combined = pd.concat(all_eval_results, ignore_index=False)
        final_df = combined[metric_cols].groupby(combined.index).mean().reset_index(drop=True)

    for col in metric_cols:
        if col in final_df.columns:
            vals = list(final_df[col].values)[: len(results_df)]
        else:
            vals = []
        vals += [float("nan")] * (len(results_df) - len(vals))
        results_df[f"ragas_{col}"] = vals

    logger.info("✓ RAGAS metrikleri tabloya eklendi.")
    return results_df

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

# ── NONCOMMITTAL / RED CEVAP TESPİTİ ────────────────────────────────────────
# Tanım evaluation/refusal.py'de (ragas'a bağımlı olmadan üretim aşamasında da
# kullanılabilsin diye). Geriye dönük uyumluluk için buradan da dışa veriliyor.
from evaluation.refusal import is_noncommittal  # noqa: F401


def flag_suspect_faithfulness(df: pd.DataFrame,
                              col: str = "ragas_faithfulness",
                              answer_col: str = "rag_answer",
                              min_len: int = 80) -> pd.DataFrame:
    """faithfulness'taki YANLIŞ SIFIRLARI NaN'a çevirir ve işaretler.

    GEREKÇE (ölçülmüş, bkz. rapor §5):
    `evaluate(..., raise_exceptions=False)` ile çağrıldığında RAGAS, bir
    örnekte ifade çıkarımı veya yargı ayrıştırması başarısız olursa istisna
    fırlatmaz — metriği 0.0 olarak kaydeder. Bu 0.0, "hiçbir iddia bağlamca
    desteklenmiyor" anlamındaki GERÇEK sıfırdan ayırt edilemez.

    Üç projede de tutarlı bir bant ölçtük: reddetmeyen VE insan-rubrikli jüri
    tarafından >=3 puan almış cevapların %11-17'sinde faithfulness tam 0.0.
    Bu satırlar faithfulness ortalamasını aşağı çekiyordu (PayApp 29/60 sıfırın
    yarısı bu türden).

    Modülün 168. satırındaki yorum "başarısız skorlar NaN olarak BIRAKILIR"
    diyor; ama RAGAS'ın kendi iç hatası 0.0 döndürdüğü için bu koruma hiç
    devreye girmiyordu. Bu fonksiyon o niyeti gerçekten uygular.
    """
    if col not in df.columns or answer_col not in df.columns:
        return df
    out = df.copy()
    ans = out[answer_col].astype(str)
    noncommittal = ans.map(is_noncommittal)
    substantive = (~noncommittal) & (ans.str.len() >= min_len)
    suspect = (out[col] == 0.0) & substantive

    out[f"{col}_raw"] = out[col]
    out[f"{col}_suspect"] = suspect
    out["answer_noncommittal"] = noncommittal
    out.loc[suspect, col] = float("nan")

    n = int(suspect.sum())
    if n:
        logger.warning(
            f"[ragas] faithfulness: {n}/{len(out)} satırda tam 0.0 ama cevap esaslı "
            f"(reddetme değil, >={min_len} karakter) → hakem ayrıştırma hatası kabul "
            f"edilip NaN'a çevrildi. Ham değerler '{col}_raw' sütununda korunuyor."
        )
    return out


def _samples(results_df: pd.DataFrame) -> list:
    """ragas >= 0.2 kolon adları: user_input / response / retrieved_contexts / reference"""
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
    return samples


def _run_config():
    # Paralel isteği kapat (yerel model timeout/kararlılık için en kritik nokta)
    return RunConfig(timeout=600, max_workers=1, max_retries=3)


def _judge_wrapper(judge_model: str):
    ragas_llm = get_judge_llm(judge_model)
    return LangchainLLMWrapper(ragas_llm) if LangchainLLMWrapper is not None else ragas_llm


def context_precision_only(results_df: pd.DataFrame, judge_model: str) -> list:
    """YALNIZ context_precision'ı, benzersiz (soru, bağlam, referans) üçlüleri
    üzerinde tek bir evaluate() ile hesaplar; satır sırasıyla değer listesi döner.

    run_ragas_eval.py --fill-missing-cp bunu kullanır (Amendment 4): mevcut
    sonuçlarda NaN kalan context_precision hücrelerini yeniden hesaplamak için.
    Metrik cevaptan bağımsız olduğundan (yukarıdaki tekilleştirme notu) üretici
    model ve faithfulness/answer_relevancy yeniden koşulmaz.
    """
    if results_df.empty:
        return []
    samples = _samples(results_df)
    keys = [(s["user_input"], tuple(s["retrieved_contexts"]), s["reference"]) for s in samples]
    uniq = list(dict.fromkeys(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    first = {}
    for s, k in zip(samples, keys):
        first.setdefault(k, s)
    logger.info(f"[{judge_model}] context_precision: {len(samples)} satır → {len(uniq)} benzersiz üçlü")
    cres = evaluate(dataset=EvaluationDataset.from_list([first[k] for k in uniq]),
                    metrics=[context_precision], llm=_judge_wrapper(judge_model),
                    run_config=_run_config(), raise_exceptions=False,
                    show_progress=True).to_pandas()
    cp = list(cres["context_precision"].values)
    return [cp[pos[k]] for k in keys]


def evaluate_with_ragas(results_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("RAGAS değerlendirmesi başlıyor (yerel modelde uzun sürebilir)...")

    if results_df.empty:
        return results_df

    samples = _samples(results_df)
    dataset = EvaluationDataset.from_list(samples)

    try:
        import torch
        logger.info(f"[ragas] torch {torch.__version__} | CUDA görünür: {torch.cuda.is_available()}")
    except Exception as _te:
        logger.warning(f"[ragas] torch kontrolü başarısız: {_te}")

    ragas_embeddings = get_embeddings()
    if LangchainEmbeddingsWrapper is not None:
        ragas_embeddings = LangchainEmbeddingsWrapper(ragas_embeddings)

    custom_run_config = _run_config()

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

    # ── context_precision ÜRETİCİ MODELDEN BAĞIMSIZ ─────────────────────────
    # RAGAS'ın context_precision'ı yalnızca user_input + retrieved_contexts +
    # reference kullanır, `response`'u KULLANMAZ. Çağıran taraf bu fonksiyona
    # tüm (model × soru) satırlarını birlikte verdiği için aynı hesap her
    # üretici model için bir kez, yani 3 kez yapılıyordu — ve gerçekten de üç
    # model için birebir aynı değerler çıkıyordu (bkz. ROOT_CAUSE_REPORT §6.4).
    # Burada benzersiz (soru, bağlam, referans) üçlüleri üzerinde BİR KEZ
    # hesaplayıp satırlara geri eşliyoruz. CPU-only kurulumda ölçülen RAGAS
    # maliyetinin ~1/3'ünü siler; sayılar değişmez.
    uniq_key = [(s["user_input"], tuple(s["retrieved_contexts"]), s["reference"])
                for s in samples]
    first_idx, key_to_pos = [], {}
    for i, k in enumerate(uniq_key):
        if k not in key_to_pos:
            key_to_pos[k] = len(first_idx)
            first_idx.append(i)
    dedup_possible = len(first_idx) < len(samples)
    if dedup_possible:
        ctx_dataset = EvaluationDataset.from_list([samples[i] for i in first_idx])
        logger.info(
            f"context_precision tekilleştirildi: {len(samples)} satır → "
            f"{len(first_idx)} benzersiz (soru, bağlam) — aynı sonuç, ~"
            f"{100 - 100 * len(first_idx) // max(1, len(samples))}% daha az hakem çağrısı."
        )

    def _common(judge_model: str) -> dict:
        # HER evaluate() ÇAĞRISINA YENİ HAKEM İSTEMCİSİ (Amendment 4).
        # evaluate() her çağrıda asyncio.run ile YENİ bir event loop açıp kapatır;
        # ChatOllama'nın AsyncClient'ı (httpx bağlantı havuzu) ise nesneyle yaşar.
        # Aynı nesne ikinci evaluate()'e verilince havuzda KAPANMIŞ ilk loop'a
        # bağlı keep-alive bağlantılar kalır; her kullanım/kapatma denemesi
        # RuntimeError('Event loop is closed') verir. answer_relevancy her satırda
        # 3 eşzamanlı istek attığı için havuzda 3 bayat bağlantı vardır ve
        # ragas'ın 3 yeniden denemesinin her biri birine düşer → ikinci evaluate()'in
        # İLK işi NaN. (Bağlantıların keep-alive süresi — httpx: 5 sn — dolmuşsa
        # hepsi tek seferde atılır ve hata görünmez; Kaggle'da ara ~3 sn idi.)
        # Sonuç: urllib3 Kaggle koşusunda context_precision her parçanın İLK
        # benzersiz sorusunda (1., 6., 11.) üç hakemde de NaN çıktı.
        return dict(llm=_judge_wrapper(judge_model), embeddings=ragas_embeddings,
                    run_config=custom_run_config, raise_exceptions=False,
                    show_progress=True)

    for judge_model in judges:
        logger.info(f"Hakem {judge_model} değerlendiriyor...")
        try:
            if dedup_possible:
                # cevaba bağlı metrikler: tüm satırlar
                res = evaluate(dataset=dataset, metrics=[faithfulness, answer_relevancy],
                               **_common(judge_model)).to_pandas()
                # cevaba bağlı OLMAYAN metrik: yalnızca benzersiz üçlüler
                cres = evaluate(dataset=ctx_dataset, metrics=[context_precision],
                                **_common(judge_model)).to_pandas()
                cp = list(cres["context_precision"].values)
                res["context_precision"] = [cp[key_to_pos[k]] for k in uniq_key]
            else:
                res = evaluate(
                    dataset=dataset,
                    metrics=[faithfulness, answer_relevancy, context_precision],
                    **_common(judge_model),
                ).to_pandas()
            all_eval_results.append(res)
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

    # Hakem ayrıştırma hatasından gelen yanlış sıfırları ayıkla (yukarıya bkz.)
    results_df = flag_suspect_faithfulness(results_df)

    logger.info("✓ RAGAS metrikleri tabloya eklendi.")
    return results_df

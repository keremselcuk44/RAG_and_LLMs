"""
================================================================================
evaluation/ragas_eval.py
================================================================================
RAGAS metriklerini hesaplar. Yerel modeller (Ollama) için timeout ve 
paralel işlem (concurrency) sorunlarını çözen özel ayarlar içerir.
Ayrıca "Ensemble Judge" (Çoklu Hakem Ortalaması) mimarisini destekler.
"""

import os
import json
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision
)

# Hatalı yollar kalıcı olarak düzeltildi
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings

from core.logger import logger
from core.llm_factory import get_embeddings
from ragas.run_config import RunConfig

def evaluate_with_ragas(results_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("RAGAS değerlendirmesi başlıyor (Bu işlem yerel modelde uzun sürebilir)...")
    
    if results_df.empty:
        return results_df

    # RAGAS'ın beklediği veri formatını hazırlayalım
    data = {
        "question": results_df["query"].tolist(),
        "answer": results_df["rag_answer"].tolist(),
        "contexts": [],
        "ground_truth": results_df["expected_answer"].tolist(),
    }

    for ctx_str in results_df["retrieved_contexts"]:
        try:
            ctx_list = json.loads(ctx_str)
            data["contexts"].append(ctx_list if isinstance(ctx_list, list) else [ctx_list])
        except Exception:
            data["contexts"].append([str(ctx_str)])

    dataset = Dataset.from_dict(data)
    ragas_embeddings = get_embeddings()

    # PARALEL İŞLEMİ KAPATMA (En Kritik Nokta)
    custom_run_config = RunConfig(
        timeout=600, 
        max_workers=1, 
        max_retries=3 # Hata verirse 3 kere daha dene
    )

    # ── YENİ: DİNAMİK VE ENSEMBLE HAKEM YÖNETİMİ ──
    # Çevre değişkeninden (environment variable) hakemi al
    judge_env = os.environ.get("RAGAS_JUDGE_MODEL", "qwen2.5-coder:7b").strip()
    
    if judge_env.lower() == "ensemble":
        # Ensemble modu: Tüm modellerden ortak karar çıkar
        judges = ["qwen2.5-coder:7b", "llama3:latest", "deepseek-coder:6.7b"]
        logger.info("🏆 ENSEMBLE JUDGE AKTİF: 3 farklı modelin ortak jüri kararı hesaplanacak.")
    else:
        # Tekil mod
        judges = [judge_env]
        logger.info(f"⚖️ TEKİL HAKEM AKTİF: {judge_env}")

    all_eval_results = []

    for judge_model in judges:
        logger.info(f"Hakem {judge_model} değerlendiriyor...")
        ragas_llm = ChatOllama(model=judge_model, timeout=600)
        
        try:
            # Değerlendirmeyi çalıştır
            result = evaluate(
                dataset=dataset,
                metrics=[faithfulness, answer_relevancy, context_precision],
                llm=ragas_llm,
                embeddings=ragas_embeddings,
                run_config=custom_run_config,
                raise_exceptions=False
            )
            all_eval_results.append(result.to_pandas())
        except Exception as e:
            logger.error(f"❌ {judge_model} ile değerlendirme başarısız oldu: {e}")

    # Eğer hiçbir model başarılı olamadıysa çökmemesi için sıfırla
    if not all_eval_results:
        results_df["ragas_faithfulness"] = 0.0
        results_df["ragas_answer_relevancy"] = 0.0
        results_df["ragas_context_precision"] = 0.0
        return results_df

    # ── ENSEMBLE (ORTALAMA) HESAPLAMA ──
    if len(all_eval_results) == 1:
        # Tek hakem varsa doğrudan al
        final_df = all_eval_results[0]
    else:
        # Birden fazla hakem varsa birleştir ve sayısal sütunların ortalamasını al
        combined = pd.concat(all_eval_results)
        final_df = combined[['faithfulness', 'answer_relevancy', 'context_precision']].groupby(combined.index).mean()

    # Sonuçları orijinal DataFrame ile birleştir (Eksik verileri sıfırla doldur)
    results_df["ragas_faithfulness"] = final_df["faithfulness"].fillna(0.0).values
    results_df["ragas_answer_relevancy"] = final_df["answer_relevancy"].fillna(0.0).values
    results_df["ragas_context_precision"] = final_df["context_precision"].fillna(0.0).values
    
    logger.info("✓ RAGAS metrikleri başarıyla hesaplandı ve tabloya eklendi.")
    return results_df
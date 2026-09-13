#!/usr/bin/env python3
"""
================================================================================
ragas_standalone.py — TEK hakemle SADECE RAGAS (izole süreç)
================================================================================
RAGAS'ın altındaki torch/transformers/datasets import-sırası çakışmaları ana
değerlendirme akışını (LLM-hakem 1-5 + ROUGE) bozmasın diye RAGAS burada,
kendi taze Python sürecinde çalıştırılır. Her hakem için ayrı çağrılır.

Çıktı sütunları: query, model, ragas_faithfulness, ragas_answer_relevancy,
                 ragas_context_precision, judge_model

Kullanım:
    python ragas_standalone.py --input results_generations.csv \
        --judge qwen2.5-coder:7b --out ragas_qwen2.5-coder_7b.csv
================================================================================
"""

# torch'u HER ŞEYDEN ÖNCE, doğrudan yükle (Kaggle torch 2.10 + transformers 5
# dairesel import 'torch.fx' hatasını önler).
try:
    import torch  # noqa: F401
except Exception:
    pass

import os
import sys
import argparse
import traceback
import pandas as pd

_RAGAS_COLS = ["ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_precision"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Tek hakemle izole RAGAS değerlendirmesi")
    ap.add_argument("--input", required=True, help="Cevapları içeren CSV (ör. results_generations.csv)")
    ap.add_argument("--judge", required=True, help="RAGAS iç LLM-judge modeli")
    ap.add_argument("--out", required=True, help="Yazılacak CSV")
    a = ap.parse_args()

    if not os.path.exists(a.input):
        print(f"[ragas_standalone] Girdi yok: {a.input}", file=sys.stderr)
        return 1

    df = pd.read_csv(a.input)
    need = {"query", "rag_answer", "expected_answer", "retrieved_contexts"}
    missing = need - set(df.columns)
    if missing:
        print(f"[ragas_standalone] Eksik sütunlar: {missing}", file=sys.stderr)
        return 1
    if "model" not in df.columns:
        df["model"] = os.getenv("GEN_MODEL_LABEL", "model")

    os.environ["RAGAS_JUDGE_MODEL"] = a.judge

    from core.logger import logger
    try:
        from evaluation.ragas_eval import evaluate_with_ragas
    except Exception:
        print("[ragas_standalone] evaluate_with_ragas import edilemedi:", file=sys.stderr)
        traceback.print_exc()
        return 2

    parts = []
    # retrieved_contexts modele özgü olduğundan her üreticiyi ayrı değerlendir
    for model, g in df.groupby("model", sort=False):
        g = g.reset_index(drop=True)
        logger.info(f"[ragas_standalone] judge={a.judge} | model={model} | satır={len(g)}")
        try:
            r = evaluate_with_ragas(g.copy())
            block = r[["query", "model"]].copy()
            for c in _RAGAS_COLS:
                block[c] = r[c].values if c in r.columns else float("nan")
        except Exception:
            print(f"[ragas_standalone] {model} için RAGAS başarısız:", file=sys.stderr)
            traceback.print_exc()
            block = g[["query", "model"]].copy()
            for c in _RAGAS_COLS:
                block[c] = float("nan")
        parts.append(block)

    out = pd.concat(parts, ignore_index=True)
    out["judge_model"] = a.judge
    out.to_csv(a.out, index=False, encoding="utf-8")

    filled = int(out[_RAGAS_COLS].notna().any(axis=1).sum())
    logger.info(f"[ragas_standalone] yazıldı: {a.out} | dolu satır: {filled}/{len(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

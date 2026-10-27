#!/usr/bin/env python3
"""
================================================================================
run_retrieval_eval.py — Retrieval-only ölçüm (üretim YOK, LLM YOK)
================================================================================
Korpusu indeksler, soru setindeki her soru için top-k'yı getirir ve metrikleri
YALNIZCA dondurulmuş altın etiketlerden (gold/<proje>.json) hesaplar.

PREREGISTRATION.md §8 aşama B ve §3'teki bge-base ablasyonu bununla koşulur:

    python run_retrieval_eval.py --codebase /kaggle/working/k8s_src --project kubernetes \\
        --subdirs pkg/apis/flowcontrol,pkg/registry/flowcontrol,...
    LOCAL_EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 python run_retrieval_eval.py ... --label bge

Çıktı: retrieval_<proje>_<etiket>.json (metrikler + soru bazında top-k dosyalar
+ korpus manifesti).
================================================================================
"""
try:
    import torch  # noqa: F401  (Kaggle torch 2.10 dairesel import düzeltmesi)
except Exception:
    pass

import argparse
import json
import os
import time

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Retrieval-only ölçüm (dondurulmuş altın etiketlerle)")
    ap.add_argument("--codebase", required=True)
    ap.add_argument("--project", required=True, help="payapp | kubernetes | urllib3 (gold/ ve queries/ anahtarı)")
    ap.add_argument("--subdirs", help="Virgülle ayrılmış alt dizinler")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--label", default=None, help="Çıktı etiketi (varsayılan: embedding modeli)")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    # Chroma dizini kollar arası karışmasın (config import'undan ÖNCE)
    label = a.label or os.getenv("LOCAL_EMBEDDING_MODEL", "default").split("/")[-1]
    os.environ.setdefault("CHROMA_PERSIST_DIR", f"./chroma_retrieval_{a.project}_{label}")

    from config import settings as S
    from core.document_loader import load_code_files, corpus_manifest
    from core.retriever import create_parent_document_retriever
    from evaluation.retrieval_metrics import load_gold, score

    subdirs = [s.strip() for s in a.subdirs.split(",") if s.strip()] if a.subdirs else None
    docs = load_code_files(a.codebase, subdirs=subdirs)
    man = corpus_manifest(docs, a.codebase, subdirs)
    t0 = time.time()
    retriever, _, _ = create_parent_document_retriever(docs, collection_name=f"retr_{a.project}_{label}",
                                                       force_rebuild=True)
    index_s = time.time() - t0

    queries = pd.read_csv(f"queries/{a.project}.csv")["query"].astype(str).tolist()
    retrieved = {q: [d.metadata.get("relative_path", "?") for d in retriever.invoke(q)] for q in queries}
    res = score(retrieved, load_gold(a.project), k=a.k)
    res.update(project=a.project, label=label, embedding_model=S.LOCAL_EMBEDDING_MODEL,
               index_s=round(index_s, 1), manifest=man)
    out = os.path.join(a.outdir, f"retrieval_{a.project}_{label}.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_question", "manifest")},
                     ensure_ascii=False, indent=1))
    print(f"→ {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Amendment 6 (POST HOC, hakem R1): vanilla koşulunu, soruya kod tabanı ön eki ekleyerek
yeniden üretir ve 3 hakemle (aynı rubrik) puanlar. Ön-kayıtlı sonuçlara dokunmaz.

Çıktı: <outdir>/vanilla_prefixed.csv  (+ ara kayıt vanilla_prefixed.partial.csv)
Kesilirse aynı komutla yeniden çalıştır: tamamlanan satırlar atlanır.

Kullanım:
    python run_vanilla_prefixed.py --project kubernetes --outdir results/kubernetes
"""
import os, argparse
import pandas as pd

os.environ.setdefault("PROVIDER", "ollama")
from core.llm_factory import get_llm, get_judge_llm
from generation.generator import generate_vanilla_answer
from evaluation.refusal import is_noncommittal
from evaluation.judge_eval import _score_one
from core.provenance import load_lock

PREFIX = {
    "kubernetes": "About Kubernetes v1.32.0 (API Priority and Fairness, API group flowcontrol.apiserver.k8s.io): ",
    "urllib3":    "About urllib3 2.8.0 (Python HTTP library, Retry mechanism): ",
    "payapp":     "About PayApp (a .NET MAUI expense-sharing app with a Firebase backend): ",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, choices=sorted(PREFIX))
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    lock = load_lock()
    models, judges = list(lock["generators"]), list(lock["judges"])
    os.makedirs(a.outdir, exist_ok=True)
    final = os.path.join(a.outdir, "vanilla_prefixed.csv")
    part = os.path.join(a.outdir, "vanilla_prefixed.partial.csv")
    if os.path.exists(final):
        print(f"⏭ {final} zaten var — atlandı"); return
    q = pd.read_csv(f"queries/{a.project}.csv")
    df = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame()

    # 1) Üretim (model başına; tamamlanan model atlanır)
    for m in models:
        if len(df) and (df.model == m).sum() == len(q):
            print(f"⏭ üretim {m} tamam"); continue
        df = df[df.model != m] if len(df) else df
        os.environ["OLLAMA_MODEL"] = m
        llm = get_llm(verbose=False)
        rows = []
        for i, r in enumerate(q.itertuples(), 1):
            res = generate_vanilla_answer(llm, PREFIX[a.project] + r.query)
            rows.append(dict(model=m, query=r.query, expected_answer=r.expected_answer,
                             prefix=PREFIX[a.project], vanilla_prefixed_answer=res["answer"],
                             vanilla_prefixed_noncommittal=is_noncommittal(res["answer"]),
                             prompt_eval_count=res["prompt_eval_count"],
                             latency_s=round(res["latency_s"], 3)))
            print(f"  [{m}] {i}/{len(q)}")
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        df.to_csv(part, index=False, encoding="utf-8")

    # 2) Jüri: her model her cevabı puanlar (3x3); tamamlanan hakem sütunu atlanır
    for j in judges:
        col = f"judge_{j}"
        if col in df.columns and df[col].notna().all():
            print(f"⏭ hakem {j} tamam"); continue
        jl = get_judge_llm(j)
        scores = []
        for i, r in enumerate(df.itertuples(), 1):
            s, _ = _score_one(jl, r.query, r.expected_answer, str(r.vanilla_prefixed_answer))
            scores.append(s)
            if i % 12 == 0:
                print(f"  [hakem {j}] {i}/{len(df)}")
        df[col] = scores
        df.to_csv(part, index=False, encoding="utf-8")

    df.to_csv(final, index=False, encoding="utf-8")
    jc = [f"judge_{j}" for j in judges]
    df["mean_judge"] = df[jc].mean(axis=1)
    print(df.groupby("model").agg(n=("query", "size"), mean_judge=("mean_judge", "mean"),
                                  refusal=("vanilla_prefixed_noncommittal", "mean")).round(3))
    print(f"✅ {final}")


if __name__ == "__main__":
    main()

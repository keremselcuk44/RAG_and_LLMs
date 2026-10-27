"""
================================================================================
evaluation/retrieval_metrics.py
================================================================================
Retrieval metrikleri — YALNIZCA dondurulmuş altın etiketlerden (gold/<proje>.json).

    Recall@k     : altın dosyalardan HERHANGİ biri top-k'da mı (soru ortalaması)
    GoldPrec@k   : top-k parçaların altın dosyadan gelme oranı
    MRR          : ilk altın isabetin 1/rank'ı (yoksa 0)
    AllGold@k    : altın dosyaların top-k'da bulunan oranı

Altın etiketler PREREGISTRATION.md §7'de dondurulmuştur. Referans metninden
regex ile etiket türetmek (eski gold.py) YASAK: `X.xaml.cs` adlarını `X.xaml`
olarak yakalıyordu ve sonucu −0.100…+0.200 arasında oynatıyordu
(ROOT_CAUSE_REPORT §12.3).

Kullanım (üretim CSV'sinden, yeniden indeksleme olmadan):
    python -m evaluation.retrieval_metrics --input results_generations.csv --gold gold/payapp.json
================================================================================
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

GOLD_DIR = Path(__file__).resolve().parent.parent / "gold"
_FILE_TAG = re.compile(r"^\[\d+\] FILE: (.+)$", re.M)


def load_gold(project_or_path: str) -> Dict[str, List[str]]:
    """{soru metni: [altın göreli yollar]} — soru metniyle eşlenir, sıra ile değil."""
    p = Path(project_or_path)
    if not p.exists():
        p = GOLD_DIR / f"{project_or_path}.json"
    data = json.load(open(p, encoding="utf-8"))
    return {q["query"].strip(): list(q["gold"]) for q in data["questions"]}


def files_from_contexts(retrieved_contexts) -> List[str]:
    """retrieved_contexts (JSON liste veya liste) → sıralı dosya yolları.

    generation.chains.format_docs_list her parçayı `[n] FILE: <yol>` ile
    başlattığı için yol, modelin gördüğü metnin kendisinden okunur.
    """
    ctx = json.loads(retrieved_contexts) if isinstance(retrieved_contexts, str) else retrieved_contexts
    out = []
    for c in ctx or []:
        m = _FILE_TAG.search(str(c))
        out.append(m.group(1).strip() if m else "?")
    return out


def score(retrieved: Dict[str, List[str]], gold: Dict[str, List[str]], k: int = 10) -> dict:
    """retrieved: {soru metni: sıralı dosya yolları}. Altını olmayan sorular atlanır."""
    per_q, agg = [], dict(rec=0.0, gp=0.0, mrr=0.0, allg=0.0, n=0)
    missing = [q for q in gold if q not in {r.strip() for r in retrieved}]
    norm = {q.strip(): f for q, f in retrieved.items()}
    for q, g in gold.items():
        if q not in norm or not g:
            continue
        files = norm[q][:k]
        gs = set(g)
        hits = [f in gs for f in files]
        rank = next((i + 1 for i, h in enumerate(hits) if h), None)
        row = dict(query=q, files=files, gold=g, hit=bool(rank), rank=rank,
                   gold_prec=sum(hits) / max(1, len(files)),
                   all_gold=len(gs & set(files)) / len(gs))
        per_q.append(row)
        agg["n"] += 1
        agg["rec"] += row["hit"]
        agg["gp"] += row["gold_prec"]
        agg["mrr"] += 1.0 / rank if rank else 0.0
        agg["allg"] += row["all_gold"]
    n = max(1, agg["n"])
    return {
        "n": agg["n"], "k": k,
        f"Recall@{k}": round(agg["rec"] / n, 3), f"GoldPrec@{k}": round(agg["gp"] / n, 3),
        "MRR": round(agg["mrr"] / n, 3), f"AllGold@{k}": round(agg["allg"] / n, 3),
        "missed": [r["query"][:80] for r in per_q if not r["hit"]],
        "gold_questions_not_in_input": len(missing),
        "per_question": per_q,
    }


def score_generations_csv(csv_path: str, gold_path: str, k: int = 10) -> dict:
    """Üretim CSV'sinden: her soru için bağlam modeller arası aynı olmalı (deterministik)."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    retrieved, inconsistent = {}, 0
    for q, g in df.groupby("query", sort=False):
        lists = {tuple(files_from_contexts(c)) for c in g["retrieved_contexts"]}
        if len(lists) > 1:
            inconsistent += 1
        retrieved[str(q)] = list(next(iter(lists)))
    res = score(retrieved, load_gold(gold_path), k=k)
    res["queries_with_model_dependent_context"] = inconsistent
    return res


def main():
    ap = argparse.ArgumentParser(description="Dondurulmuş altın etiketlerle retrieval metrikleri")
    ap.add_argument("--input", required=True, help="results_generations.csv (retrieved_contexts sütunu)")
    ap.add_argument("--gold", required=True, help="gold/<proje>.json veya proje adı")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", help="JSON çıktı yolu (opsiyonel)")
    a = ap.parse_args()
    res = score_generations_csv(a.input, a.gold, a.k)
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

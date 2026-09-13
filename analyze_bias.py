#!/usr/bin/env python3
"""
================================================================================
analyze_bias.py — Hakem-kayırması (self-preference) analizi
================================================================================
`results_judged_by_*.csv` (ve varsa `results_comparison_judge_*.csv`) dosyalarını
birleştirir ve her metrik için:

  1) üretici(model) × hakem(judge) ortalama puan pivotu
  2) Kayırma farkı  Δ_diag = ort(judge==model) − ort(judge!=model)   (hakem başına)
  3) Confound'suz kayırma:  bias(G) = skor(judge=G, model=G)
        − ort_{J}  skor(judge=J, model=G)
     (yani "bir model kendi hakemiyken, ortalama hakeme göre kendini ne kadar
      yukarı çekiyor" — 'bazı modeller zaten daha iyi' etkisini eler)

Kullanım:
    python analyze_bias.py [klasör]        # varsayılan: .
================================================================================
"""

import sys
import glob
import os
import pandas as pd

# Windows konsolu (cp1254) Unicode'da patlamasın
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

METRICS = [
    "judge_rag_score", "judge_vanilla_score",
    "judge_rag_score_norm", "judge_vanilla_score_norm",
    "ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_precision",
    "rag_rouge_l_f1",
]


def _load(folder: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(folder, "results_judged_by_*.csv")))
    files += sorted(glob.glob(os.path.join(folder, "results_comparison_judge_*.csv")))
    if not files:
        raise FileNotFoundError(
            f"{folder} içinde results_judged_by_*.csv / results_comparison_judge_*.csv yok."
        )
    frames = []
    for f in files:
        d = pd.read_csv(f)
        if "judge_model" not in d.columns:
            # dosya adından hakem çıkar
            base = os.path.basename(f)
            d["judge_model"] = (base.replace("results_judged_by_", "")
                                    .replace("results_comparison_judge_", "")
                                    .replace(".csv", "").replace("_", ":", 1))
        if "model" not in d.columns:
            d["model"] = "model"
        frames.append(d)
        print(f"  + {f}  ({len(d)} satır)")
    df = pd.concat(frames, ignore_index=True)
    # aynı (model, judge, query) birden çok dosyada varsa ortala
    return df


def _norm_name(s: str) -> str:
    return str(s).replace("_", ":", 1) if ":" not in str(s) else str(s)


def analyze(folder: str = ".") -> None:
    print(f"[analyze_bias] Okunuyor: {folder}")
    df = _load(folder)
    df["model"] = df["model"].map(_norm_name)
    df["judge_model"] = df["judge_model"].map(_norm_name)

    models = sorted(df["model"].unique())
    judges = sorted(df["judge_model"].unique())
    print(f"\nÜreticiler : {models}")
    print(f"Hakemler   : {judges}")

    present = [m for m in METRICS if m in df.columns and df[m].notna().any()]
    if not present:
        print("Analiz edilebilir metrik yok."); return

    for metric in present:
        print("\n" + "=" * 72)
        print(f"METRİK: {metric}")
        print("=" * 72)

        pivot = df.pivot_table(index="model", columns="judge_model",
                               values=metric, aggfunc="mean")
        print("\nÜretici × Hakem ortalama:")
        print(pivot.round(3).to_string())

        # (2) köşegen vs köşegen-dışı — hakem başına
        rows = []
        for J in judges:
            sub = df[df["judge_model"] == J]
            own = sub[sub["model"] == J][metric].mean()
            oth = sub[sub["model"] != J][metric].mean()
            if pd.notna(own) and pd.notna(oth):
                rows.append((J, round(own, 3), round(oth, 3), round(own - oth, 3)))
        if rows:
            print("\nKayırma (hakem başına):  own = judge kendi üretimini puanlıyor")
            print(pd.DataFrame(rows, columns=["judge", "own", "others", "delta(own-others)"]).to_string(index=False))

        # (3) confound'suz: model kendi hakemiyle vs tüm hakemlerin ortalaması
        rows2 = []
        for G in models:
            if G not in judges:
                continue
            self_score = pivot.loc[G, G] if (G in pivot.index and G in pivot.columns) else float("nan")
            avg_over_judges = pivot.loc[G].mean() if G in pivot.index else float("nan")
            if pd.notna(self_score) and pd.notna(avg_over_judges):
                rows2.append((G, round(self_score, 3), round(avg_over_judges, 3),
                              round(self_score - avg_over_judges, 3)))
        if rows2:
            print("\nConfound'suz kayırma:  bias(G) = skor(judge=G,model=G) − ort_J skor(judge=J,model=G)")
            print(pd.DataFrame(rows2, columns=["model", "self_judge", "avg_judge", "bias"]).to_string(index=False))

    # özet dosyası
    out = os.path.join(folder, "bias_summary_long.csv")
    keep = ["model", "judge_model", "query"] + present
    df[[c for c in keep if c in df.columns]].to_csv(out, index=False, encoding="utf-8")
    print(f"\n✓ Uzun-form özet: {out}")


if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else ".")

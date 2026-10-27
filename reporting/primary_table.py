"""
================================================================================
reporting/primary_table.py — Ön-kayıtlı BİRİNCİL tablo (PREREGISTRATION.md §6)
================================================================================
Rubrikli jüri puanı (1-5) üzerinden, üretici model × hakem bazında:

    RAG, vanilla        : ortalama puan
    fark_ham            : RAG − vanilla, tüm satırlar
    fark_ret_haric      : RAG − vanilla, vanilla cevabı ret (noncommittal) OLAN
                          satırlar çıkarılarak (eşli çıkarma: o sorunun RAG
                          puanı da çıkarılır)
    n, n_ret_haric      : satır sayıları
    ret_orani_rag       : RAG cevaplarının ret oranı
    ret_orani_vanilla   : vanilla cevaplarının ret oranı

NEDEN vanilla reddi ile: deepseek-coder:6.7b vanilla koşulda bilgi eksikliğinden
değil persona reddinden ("I'm sorry, but as an AI…") puan kaybediyor ve bu,
prompt düzeyinde düzeltilemiyor (ROOT_CAUSE_REPORT §12.6). RAG reddi ("I cannot
find this information…") ise prompt'un TALİMAT ettiği meşru bir sonuçtur ve
sistemin başarısızlığıdır; o yüzden RAG retleri çıkarılmaz, yalnız oranı
raporlanır.

Ret tanımı: evaluation.refusal.is_noncommittal (ön-kayıtlı regex). Üretim
CSV'sinde `rag_noncommittal` / `vanilla_noncommittal` sütunları yoksa (eski
CSV) burada hesaplanır.
================================================================================
"""
import pandas as pd

from evaluation.refusal import is_noncommittal

MIN_N = 5


def _ensure_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for kosul in ("rag", "vanilla"):
        col = f"{kosul}_noncommittal"
        if col not in out.columns:
            out[col] = out[f"{kosul}_answer"].astype(str).map(is_noncommittal)
        else:
            out[col] = out[col].astype(str).str.lower().isin({"true", "1"})
    return out


def primary_table(df: pd.DataFrame, by=("model", "judge_model")) -> pd.DataFrame:
    """df: results_evaluated.csv biçimi (judge_rag_score, judge_vanilla_score)."""
    df = _ensure_flags(df)
    by = [c for c in by if c in df.columns]
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        g = g.dropna(subset=["judge_rag_score", "judge_vanilla_score"])
        k = g[~g["vanilla_noncommittal"]]
        rows.append({
            **dict(zip(by, key)),
            "n": len(g),
            "RAG": g["judge_rag_score"].mean(),
            "vanilla": g["judge_vanilla_score"].mean(),
            "fark_ham": g["judge_rag_score"].mean() - g["judge_vanilla_score"].mean(),
            "n_ret_haric": len(k),
            "fark_ret_haric": (k["judge_rag_score"].mean() - k["judge_vanilla_score"].mean())
                              if len(k) else float("nan"),
            "ret_orani_rag": g["rag_noncommittal"].mean(),
            "ret_orani_vanilla": g["vanilla_noncommittal"].mean(),
            # PREREGISTRATION.md §6: ret-hariç n < 5 olan hücre yorumlanmaz
            "yetersiz_n": len(k) < MIN_N,
        })
    return pd.DataFrame(rows).round(3)


def write_primary_tables(df: pd.DataFrame, outdir: str = ".") -> dict:
    """Hakem bazında ve hakemler ortalaması (model başına) iki tablo yazar."""
    import os
    paths = {}
    t1 = primary_table(df, by=("model", "judge_model"))
    paths["model_x_hakem"] = os.path.join(outdir, "primary_table_model_x_judge.csv")
    t1.to_csv(paths["model_x_hakem"], index=False, encoding="utf-8")
    t2 = primary_table(df, by=("model",))
    paths["model"] = os.path.join(outdir, "primary_table_model.csv")
    t2.to_csv(paths["model"], index=False, encoding="utf-8")
    return {"paths": paths, "model_x_hakem": t1, "model": t2}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Ön-kayıtlı birincil tablo")
    ap.add_argument("--input", default="results_evaluated.csv")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    res = write_primary_tables(pd.read_csv(a.input), a.outdir)
    print(res["model"].to_string(index=False))
    print()
    print(res["model_x_hakem"].to_string(index=False))

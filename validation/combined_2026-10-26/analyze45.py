"""Kombine doğrulama sonuçlarını eski koşu ile aynı dilimde karşılaştırır.

Eski taban: yayınlanan results_evaluated CSV'leri, AYNI 5 soru, AYNI 3 üretici,
AYNI 2 hakem (qwen2.5-coder:7b, llama3:latest) — yani yalnızca pipeline değişti.
"""
import os, sys, json
from pathlib import Path
import pandas as pd
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\kerem\Desktop\RAG")
from evaluation.ragas_eval import is_noncommittal

pd.set_option("display.width", 200)
JUDGES = ["qwen2.5-coder:7b", "llama3:latest"]
OLD = {
    "payapp": r"C:\Users\kerem\Downloads\results_evaluated (2).csv",
    "kubernetes": r"C:\Users\kerem\Desktop\kubernetes test\results_evaluated (1).csv",
    "urllib3": r"C:\Users\kerem\Downloads\results_evaluated (1).csv",
}
QCSV = {p: rf"C:\Users\kerem\Desktop\RAG\queries\{p}.csv" for p in OLD}

gen = pd.concat([pd.read_json(HERE / f"gen_{p}_bge.jsonl", lines=True) for p in OLD], ignore_index=True)
jud = pd.read_json(HERE / "judged45.jsonl", lines=True)
new = jud.merge(gen[["project", "model", "qid", "gold_hit", "gold_name_in_context", "rag_noncommittal",
                     "van_noncommittal", "rag_prompt_tokens", "rag_answer", "vanilla_answer"]],
                on=["project", "model", "qid"])
SEL = {p: sorted(gen.loc[gen.project == p, "qid"].unique()) for p in OLD}

old_rows = []
for p, f in OLD.items():
    d = pd.read_csv(f)
    qmap = {q.strip(): i for i, q in enumerate(pd.read_csv(QCSV[p])["query"].astype(str), 1)}
    d["qid"] = d["query"].astype(str).str.strip().map(qmap)
    assert d["qid"].notna().all(), f"{p}: eski sorular güncel CSV'ye eşlenemedi"
    d["project"] = p
    old_rows.append(d)
old_all = pd.concat(old_rows, ignore_index=True)
old_all["rag_noncommittal"] = old_all["rag_answer"].astype(str).map(is_noncommittal)
old_all["van_noncommittal"] = old_all["vanilla_answer"].astype(str).map(is_noncommittal)
old = old_all[old_all.apply(lambda r: r["qid"] in SEL[r["project"]], axis=1) & old_all.judge_model.isin(JUDGES)]
old = old.rename(columns={"judge_model": "judge", "judge_rag_score": "rag", "judge_vanilla_score": "van"})


def table(df, by):
    g = df.groupby(by).agg(RAG=("rag", "mean"), VAN=("van", "mean"), n=("rag", "size"),
                           rag_refuse=("rag_noncommittal", "mean"), van_refuse=("van_noncommittal", "mean"))
    g["DIFF"] = g["RAG"] - g["VAN"]
    return g[["n", "RAG", "VAN", "DIFF", "rag_refuse", "van_refuse"]].round(3)


print("\n### PROJE (3 model x 2 hakem x 5 soru)")
a, b = table(old, "project"), table(new, "project")
print(pd.concat({"ESKI": a, "YENI": b}, axis=1).to_string())
print("\n### PROJE x MODEL")
print(pd.concat({"ESKI": table(old, ["project", "model"]), "YENI": table(new, ["project", "model"])}, axis=1).to_string())
print("\n### PROJE x HAKEM")
print(pd.concat({"ESKI": table(old, ["project", "judge"]), "YENI": table(new, ["project", "judge"])}, axis=1).to_string())
print("\n### SORU BAZINDA (model+hakem ortalaması)")
qa = table(old, ["project", "qid"])[["RAG", "VAN", "DIFF"]]
qb = new.groupby(["project", "qid"]).agg(RAG=("rag", "mean"), VAN=("van", "mean"), goldhit=("gold_hit", "mean"),
                                          name_vis=("gold_name_in_context", "mean"))
qb["DIFF"] = qb["RAG"] - qb["VAN"]
print(pd.concat({"ESKI": qa, "YENI": qb.round(3)}, axis=1).to_string())

print("\n### PayApp, yalnız qwen üretici (§9.3 ile birebir aynı dilim)")
print(table(new[(new.project == "payapp") & (new.model == "qwen2.5-coder:7b")], "judge").to_string())
print(table(new[(new.project == "payapp") & (new.model == "qwen2.5-coder:7b")], "project").to_string())

print("\n### deepseek-coder VANILLA reddetme (regex, cevap başına bir kez)")
og = old_all.drop_duplicates(["project", "model", "query"])
for p in OLD:
    o_all = og[(og.project == p) & (og.model == "deepseek-coder:6.7b")]
    o_sel = o_all[o_all.qid.isin(SEL[p])]
    n_ = gen[(gen.project == p) & (gen.model == "deepseek-coder:6.7b")]
    print(f"  {p:11s} ESKI tüm sorular {o_all.van_noncommittal.mean():.2f} ({o_all.van_noncommittal.sum()}/{len(o_all)}) | "
          f"ESKI aynı 5 soru {o_sel.van_noncommittal.mean():.2f} ({o_sel.van_noncommittal.sum()}/{len(o_sel)}) | "
          f"YENI {n_.van_noncommittal.mean():.2f} ({n_.van_noncommittal.sum()}/{len(n_)})")
print("  tüm modeller YENI vanilla reddetme:", gen.groupby("model").van_noncommittal.mean().round(2).to_dict())
print("  tüm modeller YENI RAG reddetme   :", gen.groupby("model").rag_noncommittal.mean().round(2).to_dict())

print("\n### hakem parse hatası (None):", int(jud.rag.isna().sum() + jud.van.isna().sum()))
print("### hakemler arası uyum (aynı cevap): r(RAG)=%.2f r(VAN)=%.2f" % (
    jud.pivot_table(index=["project", "model", "qid"], columns="judge", values="rag").corr().iloc[0, 1],
    jud.pivot_table(index=["project", "model", "qid"], columns="judge", values="van").corr().iloc[0, 1]))
print("### RAG prompt token:", gen.groupby("project").rag_prompt_tokens.agg(["mean", "max"]).to_dict())
new.to_csv(HERE / "combined45_judged.csv", index=False)

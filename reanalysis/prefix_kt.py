"""Amendment 6 reanalysis: key-term recall of the prefixed vanilla answers (Tables VII and XI) and Holm
correction for the nine model-level "RAG - vanilla + prefix" differences.

Usage (from the repository root):  python reanalysis/prefix_kt.py
Writes reanalysis/out/prefix_kt.json. Reuses the key-term rules of analysis2.py, which it imports in a
temporary working directory so that the released files in reanalysis/out/ are not overwritten."""
import sys, os, json, re, io, contextlib, shutil, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
_tmp = tempfile.mkdtemp(); shutil.copy(os.path.join(HERE, "out", "results.json"), _tmp)
shutil.copy(os.path.join(HERE, "out", "span_check.csv"), _tmp); os.chdir(_tmp)
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
_buf = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
with contextlib.redirect_stdout(_buf):
    import analysis2 as a2          # reuses key_terms/present, KT, A (with kt)
import itertools
def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (n - k) * p[i])); adj[i] = run
    return adj
def signflip_p(d, nmc=200000):
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=n))) if n <= 20 else rng.choice([-1, 1], size=(nmc, n))
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())
from load import *
rng = np.random.default_rng(20261202)
RES = os.path.join(REPO, "outputs", "amendment6")
SUB = {"Kubernetes": "kubernetes", "urllib3": "urllib3", "PayApp": "payapp"}
JC = {"judge_qwen2.5-coder:7b": "Qwen2.5-Coder", "judge_llama3:latest": "Llama 3", "judge_deepseek-coder:6.7b": "DeepSeek-Coder"}
rows = []
for s in ALL:
    df = pd.read_csv(os.path.join(RES, SUB[s], "vanilla_prefixed.csv")); m = qids(s)
    for r in df.itertuples(index=False):
        rd = r._asdict(); ans = "" if pd.isna(r.vanilla_prefixed_answer) else str(r.vanilla_prefixed_answer)
        q = m[r.query]; terms = a2.KT[f"{s}|{q}"]
        rows.append(dict(system=s, qid=q, gen=GEN[r.model], cond="Prefix", answer=ans,
                         refusal=bool(r.vanilla_prefixed_noncommittal),
                         kt=np.mean([a2.present(t, ans) for t in terms]) if terms else np.nan))
P = pd.DataFrame(rows)
# judge scores
sc = []
for s in ALL:
    df = pd.read_csv(os.path.join(RES, SUB[s], "vanilla_prefixed.csv")); m = qids(s)
    df["mscore"] = df[list(JC)].mean(1); df["qid"] = df["query"].map(m); df["gen"] = df.model.map(GEN); df["system"] = s
    sc.append(df[["system", "qid", "gen", "mscore"]])
P = P.merge(pd.concat(sc), on=["system", "qid", "gen"])
A = a2.A[["system", "qid", "gen", "cond", "kt", "mscore", "refusal"]]
L = pd.concat([A, P[A.columns]])
def bs(d, B=10000):
    d = np.asarray(d, float); i = rng.integers(0, len(d), (B, len(d))); mm = d[i].mean(1)
    return round(float(np.percentile(mm, 2.5)), 2), round(float(np.percentile(mm, 97.5)), 2)
out = []
for s in ALL:
    d = L[L.system == s]
    for g in MODELS + ["All models"]:
        dd = d if g == "All models" else d[d.gen == g]
        k = dd.groupby(["qid", "cond"]).kt.mean().unstack().dropna()
        j = dd.groupby(["qid", "cond"]).mscore.mean().unstack()
        dr = (j.RAG - j.Prefix).values
        out.append(dict(system=s, model=g, nq_kt=len(k), kt_rag=round(k.RAG.mean(), 3), kt_van=round(k.Vanilla.mean(), 3),
                        kt_pre=round(k.Prefix.mean(), 3), kt_pre_eff=round((k.Prefix - k.Vanilla).mean(), 3),
                        kt_pre_eff_ci=bs(k.Prefix - k.Vanilla), kt_rag_pre=round((k.RAG - k.Prefix).mean(), 3),
                        kt_rag_pre_ci=bs(k.RAG - k.Prefix),
                        judge_rag_pre=round(dr.mean(), 3), p_perm=signflip_p(dr) if g != "All models" else None))
# ---- Table VII (rubric): three-judge means, refusal rates, prefix effect and RAG - prefix with percentile CIs
rng7 = np.random.default_rng(20261202)
def bs7(d, B=200000):
    d = np.asarray(d, float); i = rng7.integers(0, len(d), (B, len(d))); mm = d[i].mean(1)
    return round(float(np.percentile(mm, 2.5)), 2), round(float(np.percentile(mm, 97.5)), 2)
t7 = []
for s in ALL:
    d = L[L.system == s]
    for g in MODELS + ["All models"]:
        dd = d if g == "All models" else d[d.gen == g]
        j = dd.groupby(["qid", "cond"]).mscore.mean().unstack()   # "All models": question-level cluster bootstrap
        ref = dd.groupby("cond").refusal.mean()
        t7.append(dict(system=s, model=g, rag=round(j.RAG.mean(), 2), vanilla=round(j.Vanilla.mean(), 2),
                       prefix=round(j.Prefix.mean(), 2), refusal_van=round(100 * ref.Vanilla), refusal_pre=round(100 * ref.Prefix),
                       prefix_effect=round((j.Prefix - j.Vanilla).mean(), 2), prefix_effect_ci=bs7(j.Prefix - j.Vanilla),
                       rag_minus_prefix=round((j.RAG - j.Prefix).mean(), 2), rag_minus_prefix_ci=bs7(j.RAG - j.Prefix)))
T7 = pd.DataFrame(t7); print("=== Table VII"); print(T7.to_string())
O = pd.DataFrame(out); mm = O.model != "All models"; O.loc[mm, "p_holm"] = holm(O.loc[mm, "p_perm"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(O.to_string())
# judge leniency on generic prefixed answers
for s in ALL:
    for c in ("Vanilla", "Prefix"):
        d = L[(L.system == s) & (L.cond == c) & ~L.refusal].dropna(subset=["kt"])
        print(s, c, "nonref", len(d), "kt0", int((d.kt == 0).sum()), "judge|kt0", round(d[d.kt == 0].mscore.mean(), 2),
              "judge|kt>0", round(d[d.kt > 0].mscore.mean(), 2), "mean judge", round(d.mscore.mean(), 2))
json.dump(dict(table=O.to_dict("records"), table7=T7.to_dict("records")), open(os.path.join(HERE, "out", "prefix_kt.json"), "w"), default=str, indent=1)

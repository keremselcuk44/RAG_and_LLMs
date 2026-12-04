"""Key-fact metric, refusal audit dump, span-level gold check, RAGAS details, figure data."""
import sys, json, re, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from scipy import stats
from load import *

rng = np.random.default_rng(7)
OUT = json.load(open("results.json", encoding="utf-8"))
J = pd.concat([judge_long(s) for s in ALL]); A = pd.concat([answers(s) for s in ALL])
qmean = J.groupby(["system", "qid", "gen", "cond"]).score.mean().rename("mscore").reset_index()
A = A.merge(qmean, on=["system", "qid", "gen", "cond"])

# ------------------------------------------------------------------ key terms
STOP_CAPS = {"API", "GA", "HTTP", "HTTPS", "ID", "IDS", "UI", "MVVM", "SSL", "TLS", "XSS", "SQL",
             "JWT", "FCM", "AND", "OR", "THE", "JSON", "URL", "DB"}


KT_STOP = {"i.e", "e.g", "com", "k8s", "io"}


def key_terms(ref, question):
    ref = re.sub(r"(?<=\d),(?=\d{3})", "", ref)
    terms = set()
    for m in re.finditer(r"[\w./\\-]+\.(?:cs|xaml|go|py)\b", ref):
        terms.add(os.path.basename(m.group(0)))
    for m in re.finditer(r"#[0-9A-Fa-f]{6}\b", ref):
        terms.add(m.group(0))
    for m in re.finditer(r"\b[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+\b", ref):
        tok = m.group(0)
        if not re.search(r"\.(cs|xaml|go|py)$", tok):
            terms.add(tok.split(".")[-1] if len(tok.split(".")[-1]) > 2 else tok)
    for m in re.finditer(r"\b[A-Za-z_]\w*\b", ref):
        t = m.group(0)
        if (re.search(r"[a-z][A-Z]|[A-Z][a-z]+[A-Z]", t) or "_" in t.strip("_") or t.startswith("_")
                or (re.search(r"\d", t) and re.search(r"[A-Za-z]", t))):
            terms.add(t)
        elif t.isupper() and len(t) >= 3 and t not in STOP_CAPS:
            terms.add(t)
    for m in re.finditer(r"\b[A-Z][a-z]+-[A-Z][a-z]+\b", ref):
        terms.add(m.group(0))
    for m in re.finditer(r"(?<![\w.#])\d+(?:\.\d+)?(?![\w.])", ref):
        terms.add(m.group(0))
    ql = question.lower()
    keep = set()
    for t in terms:
        if t.lower() in KT_STOP or t.lower().rstrip(".") in KT_STOP:
            continue
        if t.lower() in ql:
            continue
        if re.fullmatch(r"\d+", t) and re.search(rf"(?<!\d){t}(?!\d)", question):
            continue
        keep.add(t)
    return sorted(keep)


def present(term, ans):
    a = ans.lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", term):
        return re.search(rf"(?<![\d.]){re.escape(term)}(?![\d])", ans.replace(",", "")) is not None
    return term.lower() in a


KT = {}
for (s, q), d in A.groupby(["system", "qid"]):
    r = d.iloc[0]; KT[f"{s}|{q}"] = key_terms(r.reference, r.question)
A["kt_n"] = [len(KT[f"{s}|{q}"]) for s, q in zip(A.system, A.qid)]
A["kt"] = [np.mean([present(t, a) for t in KT[f"{s}|{q}"]]) if KT[f"{s}|{q}"] else np.nan
           for s, q, a in zip(A.system, A.qid, A.answer)]
print("key terms per question (first 12 per system):")
for k, v in list(KT.items()):
    print(" ", k, v)
print("questions without key terms:", [k for k, v in KT.items() if not v])

rows = []
for s in ALL:
    d = A[A.system == s]
    for g in MODELS + ["All models"]:
        dd = d if g == "All models" else d[d.gen == g]
        q = dd.groupby(["qid", "cond"]).kt.mean().unstack().dropna()
        diff = (q.RAG - q.Vanilla).values
        idx = rng.integers(0, len(diff), (10000, len(diff))); bs = diff[idx].mean(1)
        rows.append(dict(system=s, model=g, nq=len(q), kt_rag=q.RAG.mean(), kt_van=q.Vanilla.mean(),
                         delta=diff.mean(), ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))))
T6 = pd.DataFrame(rows); print("\n=== 6. key-term recall"); print(T6.round(3).to_string())
OUT["keyterm"] = T6.to_dict("records")
rows = []
for s in ALL + ["All"]:
    for c in ("RAG", "Vanilla", "Both"):
        d = A if s == "All" else A[A.system == s]
        if c != "Both": d = d[d.cond == c]
        d = d.dropna(subset=["kt"])
        rho = stats.spearmanr(d.kt, d.mscore)
        rows.append(dict(system=s, cond=c, n=len(d), rho=rho.statistic, p=rho.pvalue,
                         judge_when_kt0=d[d.kt == 0].mscore.mean(), n_kt0=int((d.kt == 0).sum()),
                         judge_when_kt0_nonref=d[(d.kt == 0) & ~d.refusal].mscore.mean()))
T7 = pd.DataFrame(rows); print("\n=== 7. judge vs key-term recall (Spearman)"); print(T7.round(3).to_string())
OUT["kt_validity"] = T7.to_dict("records")
# PayApp vanilla: answers with no key term but judged >= 3
pv = A[(A.system == "PayApp") & (A.cond == "Vanilla") & ~A.refusal]
print("\nPayApp vanilla non-refusals:", len(pv), "| kt==0:", int((pv.kt == 0).sum()),
      "| of which mean judge >=3:", int(((pv.kt == 0) & (pv.mscore >= 3)).sum()),
      "| mean judge on kt==0:", round(pv[pv.kt == 0].mscore.mean(), 2))
OUT["payapp_van"] = dict(n=len(pv), kt0=int((pv.kt == 0).sum()), kt0_ge3=int(((pv.kt == 0) & (pv.mscore >= 3)).sum()),
                         kt0_mean=float(pv[pv.kt == 0].mscore.mean()), kt_mean=float(pv.kt.mean()))
ex = pv[(pv.kt == 0) & (pv.mscore >= 3)].sort_values("mscore", ascending=False).head(4)
for r in ex.itertuples():
    print(f"  {r.qid} {r.gen} judge={r.mscore:.2f} terms={KT['PayApp|'+r.qid]}\n    A: {r.answer[:300]}")

# ------------------------------------------------------------------ refusal audit dump
A[["system", "qid", "gen", "cond", "refusal", "mscore", "answer"]].to_csv("refusal_audit.csv", index=False, encoding="utf-8")
hedge = re.compile(r"not (?:provided|specified|clear|explicitly|possible|able)|unable|unclear|no (?:specific|direct|mention)|"
                   r"does not (?:contain|include|mention|specify|provide)|doesn't|isn't|there is no|cannot|can't|"
                   r"don't|do not|without access|not aware|depends|assume|likely|may be|might", re.I)
cand = A[~A.refusal & A.answer.str.contains(hedge)]
print("\nflagged refusals:", int(A.refusal.sum()), "| unflagged with hedge words:", len(cand))
OUT["refusal_counts"] = dict(flagged=int(A.refusal.sum()), hedge_unflagged=len(cand))

# ------------------------------------------------------------------ span-level check for RAG refusals
G = {s: gold(s) for s in ALL}
rows = []
for r in A[(A.cond == "RAG")].itertuples():
    files = [ctx_file(c) for c in r.contexts]
    gs = G[r.system][r.qid]
    granks = [i + 1 for i, f in enumerate(files) if f in gs]
    goldtxt = "\n".join(c for c, f in zip(r.contexts, files) if f in gs)
    alltxt = "\n".join(r.contexts)
    kts = KT[f"{r.system}|{r.qid}"]
    rows.append(dict(system=r.system, qid=r.qid, gen=r.gen, refusal=r.refusal, mscore=r.mscore,
                     n_ctx=len(files), gold_in=bool(granks), first_gold_rank=granks[0] if granks else None,
                     kt_n=len(kts), kt_in_gold=np.mean([present(t, goldtxt) for t in kts]) if kts else np.nan,
                     kt_in_ctx=np.mean([present(t, alltxt) for t in kts]) if kts else np.nan))
SP_ = pd.DataFrame(rows)
# PayApp contexts are released as path headers only (source code not public): gold_in and ranks are
# recomputed from the headers, but the key-term columns are taken from the released span_check.csv.
_withheld = A[(A.cond == "RAG") & (A.system == "PayApp")].contexts.map(lambda c: any("content withheld" in x for x in c)).any()
if _withheld and os.path.exists("span_check.csv"):
    _old = pd.read_csv("span_check.csv").set_index(["system", "qid", "gen"])
    _k = SP_.set_index(["system", "qid", "gen"]).index
    _m = SP_.system.eq("PayApp").values
    for _c in ("kt_in_gold", "kt_in_ctx"):
        SP_.loc[_m, _c] = _old.reindex(_k)[_c].values[_m]
SP_.to_csv("span_check.csv", index=False)
ref = SP_[SP_.refusal & SP_.gold_in]
print("\n=== 8. RAG refusals with gold file in context:", len(ref))
print(ref.groupby(["system", "qid"]).agg(n=("gen", "size"), rank=("first_gold_rank", "first"), nctx=("n_ctx", "first"),
                                         kt_n=("kt_n", "first"), kt_in_gold=("kt_in_gold", "first"),
                                         kt_in_ctx=("kt_in_ctx", "first")).to_string())
OUT["span"] = ref.groupby(["system", "qid"]).agg(n=("gen", "size"), rank=("first_gold_rank", "first"),
                                                 nctx=("n_ctx", "first"), kt_n=("kt_n", "first"),
                                                 kt_in_gold=("kt_in_gold", "first")).reset_index().to_dict("records")
ans = SP_[~SP_.refusal & SP_.gold_in]
print("first-gold rank: refusals mean", round(ref.first_gold_rank.mean(), 2), "median", ref.first_gold_rank.median(),
      "| answered mean", round(ans.first_gold_rank.mean(), 2), "median", ans.first_gold_rank.median())
OUT["rank_cmp"] = dict(ref_mean=float(ref.first_gold_rank.mean()), ref_median=float(ref.first_gold_rank.median()),
                       ans_mean=float(ans.first_gold_rank.mean()), ans_median=float(ans.first_gold_rank.median()))

# ------------------------------------------------------------------ figure 1 data
f1 = SP_.assign(cat=np.where(~SP_.refusal, "answered", np.where(SP_.gold_in, "ref_gold", "ref_nogold")))
F1 = f1.groupby(["system", "gen", "cat"]).size().unstack(fill_value=0)
print("\n=== Fig 1 counts"); print(F1.to_string()); OUT["fig1"] = {f"{a}|{b}": r.to_dict() for (a, b), r in F1.iterrows()}

# ------------------------------------------------------------------ RAGAS details
rows = []; inter = []
for s in ALL:
    R = ragas_long(s)
    print(f"\n{s}: ragas rows {len(R)}, CP non-null {R.ragas_context_precision.notna().sum()},"
          f" unique (q,critic) CP {R.drop_duplicates(['qid','critic']).shape[0]}",
          f" suspect faith {int(R.ragas_faithfulness_suspect.fillna(False).astype(bool).sum())}")
    for c in MODELS:
        rc = R[R.critic == c].drop_duplicates("qid")
        rows.append(dict(system=s, critic=c, cp_mean=rc.ragas_context_precision.mean(),
                         cp_sd=rc.ragas_context_precision.std(ddof=1), n=rc.ragas_context_precision.notna().sum()))
    for g in MODELS:
        rg = R[R.gen == g]
        inter.append(dict(system=s, model=g, faith_excl=rg.ragas_faithfulness.mean(), faith_incl=rg.ragas_faithfulness_raw.mean()))
    for metric in ("ragas_faithfulness", "ragas_answer_relevancy"):
        mat = R.pivot_table(index="critic", columns="gen", values=metric, aggfunc="mean").loc[MODELS, MODELS].values
        gm = mat.mean(); I = np.diag(mat) - mat.mean(0) - mat.mean(1) + gm; bias = np.diag(mat) - mat.mean(0); L = mat.mean(1) - gm
        for k, g in enumerate(MODELS):
            inter.append(dict(system=s, model=g, metric=metric, bias=bias[k], L=L[k], I=I[k]))
T8 = pd.DataFrame(rows); print("\n=== critic-level CP"); print(T8.round(3).to_string())
T9 = pd.DataFrame(inter); print(T9.round(3).to_string())
OUT["cp_critic"] = T8.to_dict("records"); OUT["ragas_inter"] = T9.to_dict("records")

# ------------------------------------------------------------------ figure 2 data (8-question subsets, Kubernetes)
Jk = J[J.system == "Kubernetes"]
qs = sorted(Jk.qid.unique(), key=lambda x: int(x[1:]))
f2 = {}
for c in ("RAG", "Vanilla"):
    sub = Jk[Jk.cond == c]
    arr = np.full((len(qs), 3, 3), np.nan)
    for (q, j, g), v in sub.groupby(["qid", "judge", "gen"]).score.mean().items():
        arr[qs.index(q), MODELS.index(j), MODELS.index(g)] = v
    full = np.diag(arr.mean(0)) - arr.mean(0).mean(0)
    first8 = arr[:8].mean(0); first8 = np.diag(first8) - first8.mean(0)
    sims = []
    for _ in range(5000):
        m = arr[rng.choice(len(qs), 8, replace=False)].mean(0); sims.append(np.diag(m) - m.mean(0))
    sims = np.array(sims)
    for k, g in enumerate(MODELS):
        f2[f"{c}|{g}"] = dict(full=float(full[k]), first8=float(first8[k]), p5=float(np.percentile(sims[:, k], 5)),
                              p95=float(np.percentile(sims[:, k], 95)),
                              opp=float(np.mean(np.sign(sims[:, k]) == -np.sign(full[k]))))
print("\n=== Fig 2"); [print(k, {a: round(b, 3) for a, b in v.items()}) for k, v in f2.items()]
OUT["fig2"] = f2
A.drop(columns=["contexts"]).to_csv("answers_scored.csv", index=False, encoding="utf-8")
json.dump(OUT, open("results.json", "w", encoding="utf-8"), indent=1, default=float)

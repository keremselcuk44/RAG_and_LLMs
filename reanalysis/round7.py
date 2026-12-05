"""Analyses added in response to the third reviewer (manuscript V7). No model is run.

Usage (from the repository root):  python reanalysis/round7.py
Writes reanalysis/out/round7.json. Requires reanalysis/out/results.json (from analysis.py/analysis2.py).

1. Pre-specified primary estimand (PREREGISTRATION.md §6a): RAG - vanilla with vanilla refusals excluded
   pairwise, per model, and the project summary = mean of the three models, with question-bootstrap CIs.
2. Development vs. held-out questions (validation/combined_2026-10-26): sensitivity of the main differences.
3. PayApp split by whether the reference names a file.
4. Exact sign-flip tests and Holm for "RAG - vanilla + prefix" (model level) and pooled tests per system.
5. Model-specific self-judgment effects delta_G estimated against leniency fitted on the off-diagonal cells.
6. Key-term recall without file-name terms (PayApp); Holm for the 18 key-term differences of Table XI.
7. Wilson intervals for Hit@10 and bootstrap intervals for MRR (Table VIII).
"""
import sys, os, json, io, contextlib, shutil, tempfile, itertools, re
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
_tmp = tempfile.mkdtemp()
for f in ("results.json", "span_check.csv"):
    shutil.copy(os.path.join(HERE, "out", f), _tmp)
os.chdir(_tmp)
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
_buf = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
with contextlib.redirect_stdout(_buf):
    import analysis2 as a2
from load import *

rng = np.random.default_rng(20261205)
OUT = {}
DEV = json.load(open(os.path.join(HERE, "out", "dev_questions.json"), encoding="utf-8"))


def pct(d, B=10000):
    d = np.asarray(d, float); i = rng.integers(0, len(d), (B, len(d))); m = d[i].mean(1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def signflip_exact(d):
    """Exact two-sided sign-flip p-value for the mean (all 2^n sign vectors, in chunks)."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean()) - 1e-12
    hits = 0; total = 0
    k = min(n, 16); rest = n - k
    low = np.array(list(itertools.product([-1, 1], repeat=k)), dtype=np.int8)   # 2^k x k
    lowsum = low @ d[:k]
    for hi in itertools.product([-1, 1], repeat=rest):
        s = lowsum + (np.dot(hi, d[k:]) if rest else 0.0)
        hits += int((np.abs(s / n) >= obs).sum()); total += len(s)
    return hits / total


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (n - k) * p[i])); adj[i] = run
    return adj


# ---------------------------------------------------------------- data
A = a2.A[["system", "qid", "gen", "cond", "kt", "mscore", "refusal", "reference"]].copy()
SUB = {"Kubernetes": "kubernetes", "urllib3": "urllib3", "PayApp": "payapp"}
JC = ["judge_qwen2.5-coder:7b", "judge_llama3:latest", "judge_deepseek-coder:6.7b"]
P = []
for s in ALL:
    df = pd.read_csv(os.path.join(REPO, "outputs", "amendment6", SUB[s], "vanilla_prefixed.csv"))
    m = qids(s)
    for r in df.itertuples(index=False):
        P.append(dict(system=s, qid=m[r.query], gen=GEN[r.model], cond="Prefix",
                      mscore=np.nan,
                      refusal=bool(r.vanilla_prefixed_noncommittal),
                      answer="" if pd.isna(r.vanilla_prefixed_answer) else str(r.vanilla_prefixed_answer)))
    df["mscore"] = df[JC].mean(axis=1); df["qid"] = df["query"].map(m); df["gen"] = df.model.map(GEN)
    sc = df.set_index(["qid", "gen"]).mscore
    for row in P:
        if row["system"] == s:
            row["mscore"] = float(sc[(row["qid"], row["gen"])])
P = pd.DataFrame(P)
P["kt"] = [np.mean([a2.present(t, a) for t in a2.KT[f"{s}|{q}"]]) if a2.KT[f"{s}|{q}"] else np.nan
           for s, q, a in zip(P.system, P.qid, P.answer)]
L = pd.concat([A, P[["system", "qid", "gen", "cond", "kt", "mscore", "refusal"]]], ignore_index=True)
W = L.pivot_table(index=["system", "qid", "gen"], columns="cond", values="mscore")
R = L[L.cond == "Vanilla"].set_index(["system", "qid", "gen"]).refusal

# ---------------------------------------------------------------- 1. pre-specified primary estimand
def excl_summary(s, qset=None, B=10000):
    w = W.loc[s].copy(); r = R.loc[s]
    if qset is not None:
        w = w[w.index.get_level_values("qid").isin(qset)]; r = r[r.index.get_level_values("qid").isin(qset)]
    qs = sorted(w.index.get_level_values("qid").unique())
    D = np.full((len(qs), 3), np.nan)          # question x model, NaN where the vanilla answer is a refusal
    for (q, g), v in (w.RAG - w.Vanilla).items():
        if not r[(q, g)]:
            D[qs.index(q), MODELS.index(g)] = v
    per_model = np.nanmean(D, 0); n_model = (~np.isnan(D)).sum(0)
    est = float(per_model.mean())
    idx = rng.integers(0, len(qs), (B, len(qs))); bs = []
    for i in idx:
        with np.errstate(all="ignore"):
            pm = np.nanmean(D[i], 0)
        bs.append(np.nanmean(pm) if not np.isnan(pm).all() else np.nan)
    bs = np.array(bs); bs = bs[~np.isnan(bs)]
    return dict(per_model={g: round(float(v), 3) for g, v in zip(MODELS, per_model)},
                n_questions={g: int(n) for g, n in zip(MODELS, n_model)},
                summary=round(est, 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)])

OUT["primary_excl"] = {s: excl_summary(s) for s in ALL}

# ---------------------------------------------------------------- 2. development vs held-out questions
def pooled(s, a, b, qset=None):
    w = W.loc[s]
    if qset is not None:
        w = w[w.index.get_level_values("qid").isin(qset)]
    d = (w[a] - w[b]).groupby(level="qid").mean().values
    return dict(n=len(d), est=round(float(d.mean()), 3), ci=pct(d))

sens = {}
for s in ALL:
    qall = sorted(W.loc[s].index.get_level_values("qid").unique()); dev = DEV[s]; held = [q for q in qall if q not in dev]
    sens[s] = {}
    for name, qs in (("all", None), ("held_out", held), ("development", dev)):
        sens[s][name] = dict(rag_vanilla=pooled(s, "RAG", "Vanilla", qs), rag_prefix=pooled(s, "RAG", "Prefix", qs),
                             rag_vanilla_excl=excl_summary(s, qs) if qs is not None else OUT["primary_excl"][s])
OUT["dev_sensitivity"] = sens; OUT["dev_questions"] = DEV

# ---------------------------------------------------------------- 3. PayApp: reference names a file or not
ref = A[(A.system == "PayApp") & (A.cond == "RAG")].drop_duplicates("qid").set_index("qid").reference
names_file = sorted([q for q, t in ref.items() if re.search(r"\b[\w./-]+\.(?:cs|xaml)\b", t)], key=lambda z: int(z[1:]))
no_file = sorted([q for q in ref.index if q not in names_file], key=lambda z: int(z[1:]))
OUT["payapp_file_split"] = dict(
    names_file=dict(questions=names_file, rag_vanilla=pooled("PayApp", "RAG", "Vanilla", names_file),
                    rag_prefix=pooled("PayApp", "RAG", "Prefix", names_file)),
    no_file=dict(questions=no_file, rag_vanilla=pooled("PayApp", "RAG", "Vanilla", no_file),
                 rag_prefix=pooled("PayApp", "RAG", "Prefix", no_file)))

# ---------------------------------------------------------------- 4. exact sign-flip tests, RAG - vanilla + prefix
rows = []
for s in ALL:
    for g in MODELS:
        w = W.loc[s].xs(g, level="gen"); d = (w.RAG - w.Prefix).values
        rows.append(dict(system=s, model=g, est=round(float(d.mean()), 3), p_exact=signflip_exact(d)))
T = pd.DataFrame(rows); T["p_holm"] = holm(T.p_exact)
OUT["prefix_tests_model"] = T.round(4).to_dict("records")
OUT["prefix_tests_pooled"] = {s: signflip_exact((W.loc[s].RAG - W.loc[s].Prefix).groupby(level="qid").mean().values)
                              for s in ALL}

# ---------------------------------------------------------------- 5. self-judgment effects against off-diagonal leniency
J = pd.concat([judge_long(s) for s in ALL])
OFF = [(j, g) for j in range(3) for g in range(3) if j != g]
X_off = np.zeros((6, 5))            # mu, a_J (2 free, sum-to-zero), b_G (2 free, sum-to-zero)
def eff(k):
    v = np.zeros(2)
    if k < 2: v[k] = 1
    else: v[:] = -1
    return v
for r_, (j, g) in enumerate(OFF):
    X_off[r_] = np.concatenate([[1], eff(j), eff(g)])
PINV = np.linalg.pinv(X_off)

def selfeff(mat):
    """mat[judge, gen]. Fits mu + a_J + b_G on the six off-diagonal cells; returns delta_G and leniency a_J."""
    y = np.array([mat[j, g] for j, g in OFF]); beta = PINV @ y
    a = np.array([beta[1], beta[2], -beta[1] - beta[2]]); b = np.array([beta[3], beta[4], -beta[3] - beta[4]])
    delta = np.array([mat[k, k] - (beta[0] + a[k] + b[k]) for k in range(3)])
    return delta, a

def cellmats(df):
    q = sorted(df.qid.unique()); arr = np.full((len(q), 3, 3), np.nan)
    for (qq, jj, gg), v in df.groupby(["qid", "judge", "gen"]).score.mean().items():
        arr[q.index(qq), MODELS.index(jj), MODELS.index(gg)] = v
    return arr

rows = []
for s in ALL:
    for c in ("RAG", "Vanilla"):
        arr = cellmats(J[(J.system == s) & (J.cond == c)]); mat = np.nanmean(arr, 0)
        d0, a0 = selfeff(mat)
        bs = np.array([np.concatenate(selfeff(np.nanmean(arr[rng.integers(0, len(arr), len(arr))], 0))) for _ in range(5000)])
        for k, g in enumerate(MODELS):
            v = bs[:, k]; lv = bs[:, 3 + k]
            rows.append(dict(system=s, cond=c, model=g, delta=round(float(d0[k]), 3),
                             delta_ci=[round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)],
                             delta_p=float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))),
                             leniency_off=round(float(a0[k]), 3),
                             leniency_off_ci=[round(float(np.percentile(lv, 2.5)), 3), round(float(np.percentile(lv, 97.5)), 3)]))
T5 = pd.DataFrame(rows); T5["delta_holm"] = holm(T5.delta_p).round(4)
OUT["self_effects"] = T5.to_dict("records")
# identity check against the published I(G): I = (delta_G + mean delta)/3
res = json.load(open(os.path.join(HERE, "out", "results.json"), encoding="utf-8"))
dec = pd.DataFrame(res["decomp"])
chk = []
for (s, c), d in T5.groupby(["system", "cond"]):
    dm = d.delta.mean()
    for r_ in d.itertuples():
        I = dec[(dec.system == s) & (dec.cond == c) & (dec.model == r_.model)].I.iloc[0]
        chk.append(abs(I - (r_.delta + dm) / 3))
OUT["identity_max_abs_error"] = float(max(chk))

# ---------------------------------------------------------------- 6. key terms without file names; Holm for Table XI
FILE = re.compile(r"\.(?:cs|xaml|go|py)$", re.I)
def kt_nofile(s, q, ans):
    t = [x for x in a2.KT[f"{s}|{q}"] if not FILE.search(x)]
    return np.mean([a2.present(x, ans) for x in t]) if t else np.nan
ANS = pd.concat([a2.A[["system", "qid", "gen", "cond", "answer"]], P[["system", "qid", "gen", "cond", "answer"]]])
ANS["kt_nf"] = [kt_nofile(s, q, a) for s, q, a in zip(ANS.system, ANS.qid, ANS.answer)]
n_file_q = {s: sum(any(FILE.search(x) for x in a2.KT[f"{s}|{q}"]) for q in sorted(set(A[A.system == s].qid))) for s in ALL}
K = ANS.pivot_table(index=["system", "qid", "gen"], columns="cond", values="kt_nf")
kt_nf = {}
for s in ALL:
    k = K.loc[s].groupby(level="qid").mean().dropna()
    kt_nf[s] = dict(questions_with_file_term=n_file_q[s], n=len(k), rag=round(float(k.RAG.mean()), 3),
                    vanilla=round(float(k.Vanilla.mean()), 3), prefix=round(float(k.Prefix.mean()), 3),
                    rag_vanilla=dict(est=round(float((k.RAG - k.Vanilla).mean()), 3), ci=pct((k.RAG - k.Vanilla).values)),
                    rag_prefix=dict(est=round(float((k.RAG - k.Prefix).mean()), 3), ci=pct((k.RAG - k.Prefix).values)))
OUT["keyterm_no_filenames"] = kt_nf
KT2 = L.pivot_table(index=["system", "qid", "gen"], columns="cond", values="kt")
rows = []
for s in ALL:
    for g in MODELS:
        k = KT2.loc[s].xs(g, level="gen").dropna()
        for b in ("Vanilla", "Prefix"):
            rows.append(dict(system=s, model=g, contrast=f"RAG-{b}", est=round(float((k.RAG - k[b]).mean()), 3),
                             p_exact=signflip_exact((k.RAG - k[b]).values)))
T6 = pd.DataFrame(rows); T6["p_holm"] = holm(T6.p_exact)
OUT["keyterm_holm"] = T6.round(5).to_dict("records")

# ---------------------------------------------------------------- 7. retrieval intervals
def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]
ret = {}
for s in ALL:
    for arm in ("minilm", "bge"):
        js = json.load(open(os.path.join(REPO, "outputs", "main_run", SUB[s], f"retrieval_{SUB[s]}_{arm}.json"), encoding="utf-8"))
        pq = js["per_question"]; n = len(pq)
        hit = [1 if x["hit"] else 0 for x in pq]
        rr = np.array([1.0 / x["rank"] if x["rank"] else 0.0 for x in pq], float)
        ret[f"{s}|{arm}"] = dict(n=n, hit=int(sum(hit)), hit_at_10=round(sum(hit) / n, 3), hit_wilson=wilson(sum(hit), n),
                                 mrr=round(float(np.nanmean(rr)), 3), mrr_ci=pct(rr[~np.isnan(rr)]),
                                 reported_recall=js.get("Recall@10"), reported_mrr=js.get("MRR"))
OUT["retrieval_ci"] = ret


# ---------------------------------------------------------------- 8. bias(G) from ten-question subsets (Kubernetes; cf. Fig. 3)
Jk = J[J.system == "Kubernetes"]; qs = sorted(Jk.qid.unique(), key=lambda x: int(x[1:]))
sub10 = {}
for c in ("RAG", "Vanilla"):
    arr = np.full((len(qs), 3, 3), np.nan)
    for (q, j, g), v in Jk[Jk.cond == c].groupby(["qid", "judge", "gen"]).score.mean().items():
        arr[qs.index(q), MODELS.index(j), MODELS.index(g)] = v
    full = np.diag(arr.mean(0)) - arr.mean(0).mean(0)
    for size in (8, 10):
        sims = []
        for _ in range(5000):
            m = arr[rng.choice(len(qs), size, replace=False)].mean(0); sims.append(np.diag(m) - m.mean(0))
        sims = np.array(sims)
        for k, g in enumerate(MODELS):
            sub10[f"{c}|{g}|{size}"] = dict(width90=round(float(np.percentile(sims[:, k], 95) - np.percentile(sims[:, k], 5)), 3),
                                          opp=round(float(np.mean(np.sign(sims[:, k]) == -np.sign(full[k]))) +
                                                    float(np.mean(sims[:, k] == 0)), 3))
OUT["subsets_8_vs_10"] = sub10

json.dump(OUT, open(os.path.join(HERE, "out", "round7.json"), "w", encoding="utf-8"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float)[:20000])

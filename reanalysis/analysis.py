"""Reviewer-requested analyses on the full-run outputs. Writes results.json + printout."""
import sys, json, itertools, re
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from scipy import stats
from load import *

rng = np.random.default_rng(20261201)
OUT = {}


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (n - k) * p[i])); adj[i] = run
    return adj


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)[::-1]; adj = np.empty(n); run = 1
    for k, i in enumerate(o):
        run = min(run, p[i] * n / (n - k)); adj[i] = run
    return adj


def signflip_p(d, nmc=200000):
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= 20:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    else:
        signs = rng.choice([-1, 1], size=(nmc, n))
    null = np.abs((signs * d).mean(1))
    return float((null >= obs - 1e-12).mean())


def bca(d, n_resamples=10000):
    r = stats.bootstrap((np.asarray(d, float),), np.mean, n_resamples=n_resamples,
                        method="BCa", random_state=rng)
    return float(r.confidence_interval.low), float(r.confidence_interval.high)


def pct(d, B=10000):
    d = np.asarray(d, float); idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


J = pd.concat([judge_long(s) for s in ALL]); A = pd.concat([answers(s) for s in ALL])

# ---------------------------------------------------------------- 1. RAG vs vanilla tests
rows = []
for s in ALL:
    js = J[J.system == s]
    for g in MODELS + ["All models"]:
        sub = js if g == "All models" else js[js.gen == g]
        q = sub.groupby(["qid", "cond"]).score.mean().unstack()
        d = (q.RAG - q.Vanilla).values
        # self-judgment excluded
        if g == "All models":
            sx = js[js.gen != js.judge]
        else:
            sx = sub[sub.judge != g]
        qx = sx.groupby(["qid", "cond"]).score.mean().unstack(); dx = (qx.RAG - qx.Vanilla).values
        w = (d > 1e-9).sum(); t = (abs(d) <= 1e-9).sum(); l = (d < -1e-9).sum()
        try:
            wp = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        except ValueError:
            wp = float("nan")
        nz = d[abs(d) > 1e-9]; rnk = stats.rankdata(abs(nz))
        rbc = float((rnk[nz > 0].sum() - rnk[nz < 0].sum()) / rnk.sum())
        rows.append(dict(system=s, model=g, n=len(d), delta=d.mean(), pct=pct(d), bca=bca(d),
                         p_perm=signflip_p(d), p_wilcoxon=wp, dz=d.mean() / d.std(ddof=1),
                         rank_biserial=rbc, win=int(w), tie=int(t), loss=int(l),
                         delta_noself=dx.mean(), noself_pct=pct(dx),
                         rag_noself=qx.RAG.mean(), van_noself=qx.Vanilla.mean()))
T1 = pd.DataFrame(rows)
mm = T1.model != "All models"
T1.loc[mm, "p_holm"] = holm(T1.loc[mm, "p_perm"]); T1.loc[mm, "p_bh"] = bh(T1.loc[mm, "p_perm"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("=== 1. RAG-vanilla: percentile vs BCa, permutation, Holm/BH, effect sizes, W/T/L, self-excluded")
print(T1.round(3).to_string())
OUT["delta"] = T1.to_dict("records")

# ---------------------------------------------------------------- 2. raw 3x3 matrices + bias/L/I with CIs
def decomp(mat):  # mat[judge, gen]
    g = mat.mean(); bias = np.diag(mat) - mat.mean(0); L = mat.mean(1) - g
    I = np.diag(mat) - mat.mean(0) - mat.mean(1) + g
    return bias, L, I


def cellmats(df, value="score", rowkey="judge"):
    q = sorted(df.qid.unique())
    arr = np.full((len(q), 3, 3), np.nan)
    p = df.groupby(["qid", rowkey, "gen"])[value].mean()
    for (qq, jj, gg), v in p.items():
        arr[q.index(qq), MODELS.index(jj), MODELS.index(gg)] = v
    return arr


def boot_decomp(arr, B=5000):
    n = arr.shape[0]; res = []
    for _ in range(B):
        m = np.nanmean(arr[rng.integers(0, n, n)], 0); res.append(np.stack(decomp(m)))
    return np.array(res)  # B x 3(bias,L,I) x 3(models)


rows = []; MATS = {}
for s in ALL:
    for c in ("RAG", "Vanilla"):
        arr = cellmats(J[(J.system == s) & (J.cond == c)])
        mat = np.nanmean(arr, 0); MATS[f"{s}|{c}"] = mat.round(3).tolist()
        est = np.stack(decomp(mat)); bs = boot_decomp(arr)
        for k, G in enumerate(MODELS):
            r = dict(system=s, cond=c, model=G)
            for i, nm in enumerate(("bias", "L", "I")):
                v = bs[:, i, k]; r[nm] = est[i, k]
                r[nm + "_ci"] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                r[nm + "_p"] = float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))
            rows.append(r)
T2 = pd.DataFrame(rows)
for nm in ("bias", "I"):
    T2[nm + "_holm"] = holm(T2[nm + "_p"]); T2[nm + "_bh"] = bh(T2[nm + "_p"])
print("\n=== 2. decomposition with CIs (3 decimals), bootstrap p, Holm/BH over 18")
print(T2.round(3).to_string())
print("\nraw matrices s(J,G) rows=judge cols=generator", MODELS)
for k, v in MATS.items():
    print(k, v)
OUT["decomp"] = T2.to_dict("records"); OUT["mats"] = MATS
for nm in ("bias", "I"):
    print(nm, "CI excludes 0:", int(((T2[nm + "_ci"].map(lambda x: x[0] > 0 or x[1] < 0))).sum()),
          "| Holm<.05:", int((T2[nm + "_holm"] < .05).sum()), "| BH<.05:", int((T2[nm + "_bh"] < .05).sum()))

# ---------------------------------------------------------------- 3. inter-rater agreement
def kalpha(data, metric="interval"):
    """data: units x coders (no missing). Krippendorff alpha via coincidence matrix."""
    vals = np.unique(data); idx = {v: i for i, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for u in data:
        m = len(u)
        for a, b in itertools.permutations(range(m), 2):
            o[idx[u[a]], idx[u[b]]] += 1 / (m - 1)
    nc = o.sum(1); n = nc.sum()
    if metric == "interval":
        d2 = (vals[:, None] - vals[None, :]) ** 2
    else:  # ordinal
        d2 = np.zeros_like(o)
        for i in range(len(vals)):
            for j in range(len(vals)):
                lo, hi = min(i, j), max(i, j)
                d2[i, j] = (nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2) ** 2
    Do = (o * d2).sum() / n; De = (np.outer(nc, nc) * d2).sum() / (n * (n - 1))
    return 1 - Do / De


def icc2(data):
    n, k = data.shape; gm = data.mean()
    msr = k * ((data.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((data.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((data - data.mean(1, keepdims=True) - data.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    icc1 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icck = (msr - mse) / (msr + (msc - mse) / n)
    return icc1, icck


def qwk(a, b):
    cats = np.arange(1, 6); O = np.zeros((5, 5))
    for x, y in zip(a, b): O[int(x) - 1, int(y) - 1] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum(); W = (cats[:, None] - cats[None, :]) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


rows = []
for s in ALL + ["All"]:
    for c in ("RAG", "Vanilla", "Both"):
        sub = J if s == "All" else J[J.system == s]
        if c != "Both": sub = sub[sub.cond == c]
        w = sub.pivot_table(index=["system", "qid", "gen", "cond"], columns="judge", values="score")[MODELS].values
        i1, ik = icc2(w)
        pw = {f"{a}-{b}": qwk(w[:, i], w[:, j]) for (i, a), (j, b) in itertools.combinations(enumerate(MODELS), 2)}
        exact = np.mean([np.mean(w[:, i] == w[:, j]) for i, j in itertools.combinations(range(3), 2)])
        rows.append(dict(system=s, cond=c, n=len(w), alpha_interval=kalpha(w, "interval"),
                         alpha_ordinal=kalpha(w, "ordinal"), icc21=i1, icc2k=ik, exact_pair=exact, **pw))
T3 = pd.DataFrame(rows)
print("\n=== 3. inter-rater agreement"); print(T3.round(3).to_string())
OUT["agreement"] = T3.to_dict("records")

# ---------------------------------------------------------------- 4. model-based self-preference (delta)
def design(df):
    X = pd.get_dummies(df[["qid"]].astype(str), drop_first=False).astype(float)
    cg = pd.get_dummies(df.cond + "|" + df.gen, drop_first=True).astype(float)
    cj = pd.get_dummies(df.cond + "|" + df.judge, drop_first=True).astype(float)
    cj = cj[[c for c in cj.columns if not c.endswith(MODELS[0]) or True]]
    Xf = pd.concat([X, cg, cj], axis=1)
    Xf["is_self"] = (df.gen == df.judge).astype(float).values
    return Xf


def fit_delta(df):
    X = design(df).values; y = df.score.values.astype(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[-1]


rows = []
for s in ALL + ["All"]:
    sub = (J if s == "All" else J[J.system == s]).copy()
    if s == "All": sub["qid"] = sub.system + sub.qid
    sub["cond"] = (sub.system + ":" if s == "All" else "") + sub.cond
    sub = sub.reset_index(drop=True)
    est = fit_delta(sub)
    qs = sub.qid.unique(); groups = {q: sub.index[sub.qid == q].values for q in qs}
    bs = []
    for b in range(1000):
        pick = rng.choice(qs, len(qs)); parts = []
        for k, q in enumerate(pick):
            d = sub.loc[groups[q]].copy(); d["qid"] = f"b{k}"; parts.append(d)
        bs.append(fit_delta(pd.concat(parts, ignore_index=True)))
    rows.append(dict(system=s, delta_self=est, ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))))
T4 = pd.DataFrame(rows)
print("\n=== 4. delta (is_self) from additive model with question effects, cluster bootstrap"); print(T4.round(3).to_string())
OUT["delta_model"] = T4.to_dict("records")

# ---------------------------------------------------------------- 5. selective prediction view
qmean = J.groupby(["system", "qid", "gen", "cond"]).score.mean().rename("mscore").reset_index()
AA = A.merge(qmean, on=["system", "qid", "gen", "cond"])
rows = []
for (s, c), d in AA.groupby(["system", "cond"]):
    ans = d[~d.refusal]
    rows.append(dict(system=s, cond=c, n=len(d), coverage=1 - d.refusal.mean(),
                     score_answered=ans.mscore.mean(), correct_answered=(ans.mscore >= 4).mean(),
                     wrong_answered=(ans.mscore <= 2).mean(), wrong_all=((~d.refusal) & (d.mscore <= 2)).mean(),
                     correct_all=(d.mscore >= 4).mean()))
T5 = pd.DataFrame(rows); print("\n=== 5. selective prediction"); print(T5.round(3).to_string())
OUT["selective"] = T5.to_dict("records")
AA.drop(columns=["contexts"]).to_csv("answers_scored.csv", index=False, encoding="utf-8")

json.dump(OUT, open("results.json", "w", encoding="utf-8"), indent=1, default=float)

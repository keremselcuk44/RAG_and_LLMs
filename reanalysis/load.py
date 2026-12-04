"""Load the main-run outputs (outputs/main_run/) into tidy long-format tables.

Note: for PayApp, retrieved contexts are released as '[n] FILE: path' headers only (the source code is
not public), so analyses that need context text (the span check in analysis2.py) reproduce
reanalysis/out/span_check.csv only for Kubernetes and urllib3."""
import json, os, re, ast
import numpy as np
import pandas as pd

# Repository root (this file lives in <repo>/reanalysis/).
RAG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYS = {  # system -> (unused, results subdir, id prefix)
    "Kubernetes": ("k8s", "kubernetes", "K"),
    "urllib3": ("urllib3", "urllib3", "U"),
    "PayApp": ("payapp", "payapp", "P"),
}
GEN = {"deepseek-coder:6.7b": "DeepSeek-Coder", "llama3:latest": "Llama 3",
       "qwen2.5-coder:7b": "Qwen2.5-Coder"}
MODELS = ["DeepSeek-Coder", "Llama 3", "Qwen2.5-Coder"]


def base(system):
    d, sub, _ = SYS[system]
    return os.path.join(RAG, "outputs", "main_run", sub)


def qids(system):
    _, sub, pre = SYS[system]
    q = pd.read_csv(os.path.join(RAG, "queries", f"{sub}.csv"))
    return {r.query: f"{pre}{i}" for i, r in enumerate(q.itertuples(), 1)}


def gold(system):
    _, sub, _ = SYS[system]
    g = json.load(open(os.path.join(RAG, "gold", f"{sub}.json"), encoding="utf-8"))
    m = qids(system)
    return {m[x["query"]]: x["gold"] for x in g["questions"]}


def judge_long(system):
    """One row per (question, generator, judge, condition) with the 1-5 score."""
    df = pd.read_csv(os.path.join(base(system), "judge", "results_evaluated.csv"))
    m = qids(system)
    rows = []
    for r in df.itertuples():
        for cond, col in (("RAG", "judge_rag_score"), ("Vanilla", "judge_vanilla_score")):
            rows.append(dict(system=system, qid=m[r.query], gen=GEN[r.model],
                             judge=GEN[r.judge_model], cond=cond,
                             score=getattr(r, col)))
    return pd.DataFrame(rows)


def answers(system):
    """One row per (question, generator, condition): answer text, refusal flag, contexts."""
    df = pd.read_csv(os.path.join(base(system), "results_generations.csv"))
    m = qids(system)
    rows = []
    for r in df.itertuples():
        ctx = json.loads(r.retrieved_contexts) if isinstance(r.retrieved_contexts, str) else []
        for cond in ("RAG", "Vanilla"):
            a = getattr(r, "rag_answer" if cond == "RAG" else "vanilla_answer")
            rows.append(dict(system=system, qid=m[r.query], gen=GEN[r.model], cond=cond,
                             question=r.query, reference=r.expected_answer,
                             answer="" if pd.isna(a) else str(a),
                             refusal=bool(getattr(r, "rag_noncommittal" if cond == "RAG" else "vanilla_noncommittal")),
                             rouge=getattr(r, "rag_rouge_l_f1", np.nan) if cond == "RAG" else getattr(r, "vanilla_rouge_l_f1", np.nan),
                             contexts=ctx if cond == "RAG" else []))
    return pd.DataFrame(rows)


def ragas_long(system):
    df = pd.read_csv(os.path.join(base(system), "ragas", "results_evaluated.csv"))
    m = qids(system)
    df["qid"] = df["query"].map(m)
    df["gen"] = df["model"].map(GEN)
    df["critic"] = df["judge_model"].map(GEN)
    df["system"] = system
    return df


def ctx_file(c):
    m = re.match(r"\[\d+\] FILE: (\S+)", c)
    return m.group(1) if m else None


ALL = list(SYS)

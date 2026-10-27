"""Düzeltme #6 (faithfulness yanlış-sıfır koruması), #15 (context_precision
tekilleştirme) ve #16 (retrieved_contexts = modelin gördüğü metin) BİRLİKTE,
deponun gerçek evaluate_with_ragas() yolu ile. Tek hakem (qwen), 45 RAG satırı."""
import os, sys, json, time
from pathlib import Path
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\kerem\Desktop\RAG")
os.environ["RAGAS_JUDGE_MODEL"] = "qwen2.5-coder:7b"
import pandas as pd
from evaluation.ragas_eval import evaluate_with_ragas

rows = []
for p in ("payapp", "kubernetes", "urllib3"):
    rows += [json.loads(l) for l in (HERE / f"gen_{p}_bge.jsonl").open(encoding="utf-8")]
df = pd.DataFrame(rows)
df["retrieved_contexts"] = df["retrieved_contexts"].map(lambda c: json.dumps(c, ensure_ascii=False))
t = time.time()
out = evaluate_with_ragas(df.copy())
print("ragas seconds", round(time.time() - t))
keep = ["project", "model", "qid", "rag_noncommittal", "gold_hit"] + [c for c in out.columns if c.startswith("ragas_")]
out[keep].to_csv(HERE / "ragas45.csv", index=False)
print(out[keep].to_string())

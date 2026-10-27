"""45 soru-cevap çiftini (3 proje x 5 soru x 3 model) iki hakemle puanlar.
Deponun kendi rubriği ve ayrıştırıcısı (evaluation.judge_eval._score_one)."""
import os, sys, json
from pathlib import Path
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\kerem\Desktop\RAG")
from evaluation.judge_eval import _score_one
from core.llm_factory import get_judge_llm

JUDGES = ["qwen2.5-coder:7b", "llama3:latest"]
rows = []
for p in ("payapp", "kubernetes", "urllib3"):
    f = HERE / f"gen_{p}_bge.jsonl"
    rows += [json.loads(l) for l in f.open(encoding="utf-8")]
print("generations:", len(rows), flush=True)

OUT = HERE / "judged45.jsonl"
done = set()
if OUT.exists():
    for l in OUT.open(encoding="utf-8"):
        r = json.loads(l); done.add((r["judge"], r["project"], r["model"], r["qid"]))
for j in JUDGES:
    llm = get_judge_llm(j)
    for r in rows:
        key = (j, r["project"], r["model"], r["qid"])
        if key in done:
            continue
        rs, rr = _score_one(llm, r["query"], r["expected_answer"], r["rag_answer"])
        vs, vr = _score_one(llm, r["query"], r["expected_answer"], r["vanilla_answer"])
        rec = dict(judge=j, project=r["project"], model=r["model"], qid=r["qid"],
                   rag=rs, van=vs, rag_reason=rr, van_reason=vr)
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{j}|{r['project']}|{r['model']}|Q{r['qid']}] rag={rs} van={vs}", flush=True)
print("DONE judging")

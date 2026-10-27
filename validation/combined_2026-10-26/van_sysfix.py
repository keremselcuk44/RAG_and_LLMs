"""Hipotez: deepseek reddini Ollama modelfile'ındaki varsayılan SYSTEM mesajı
tetikliyor. Açık (nötr) bir SystemMessage göndererek ezilince ret düşüyor mu?
Kullanıcı mesajı = mevcut VANILLA_PROMPT_TEMPLATE, birebir."""
import os, sys, json
from pathlib import Path
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\kerem\Desktop\RAG")
from langchain_core.messages import SystemMessage, HumanMessage
from generation.prompts import VANILLA_PROMPT_TEMPLATE as NEW
from evaluation.ragas_eval import is_noncommittal
from core.llm_factory import get_llm

SYS = "You are a senior software engineering expert who answers technical questions directly."
qs = [(r["project"], r["qid"], r["query"]) for p in ("payapp", "kubernetes", "urllib3")
      for r in map(json.loads, (HERE / f"gen_{p}_bge.jsonl").open(encoding="utf-8"))
      if r["model"] == "deepseek-coder:6.7b"]
llm = get_llm("deepseek-coder:6.7b")
OUT = HERE / "van_sysfix.jsonl"
for p, qid, q in qs:
    a = llm.invoke([SystemMessage(content=SYS), HumanMessage(content=NEW.format(question=q))]).content
    rec = dict(variant="new+system_override", project=p, qid=qid, noncommittal=is_noncommittal(a), answer=a)
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(p, qid, rec["noncommittal"], "|", a[:110].replace("\n", " "), flush=True)
print("DONE sysfix")

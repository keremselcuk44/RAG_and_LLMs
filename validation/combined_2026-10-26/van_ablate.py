"""deepseek-coder vanilla reddi: hangi prompt satırı tetikliyor?
Aynı 15 soru, 3 prompt varyantı, deepseek-coder:6.7b, ayarlar pipeline ile aynı."""
import os, sys, json
from pathlib import Path
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\kerem\Desktop\RAG")
from langchain_core.prompts import ChatPromptTemplate
from generation.prompts import VANILLA_PROMPT_TEMPLATE as NEW
from evaluation.ragas_eval import is_noncommittal
from core.llm_factory import get_llm

OLD = """You are a senior software engineering expert.

Answer the following question based on your general knowledge as accurately as possible.
Use a professional, documentation-style tone.
Keep your answer concise and direct.

QUESTION: {question}
ANSWER:"""
NOACCESS = """- You have no access to the source code, so answer from your own knowledge of
  the library, framework or architectural pattern that the question refers to.
"""
assert NOACCESS in NEW
VARIANTS = {"old": OLD, "new": NEW, "new_minus_noaccess": NEW.replace(NOACCESS, "")}

qs = []
for p in ("payapp", "kubernetes", "urllib3"):
    for l in (HERE / f"gen_{p}_bge.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r["model"] == "deepseek-coder:6.7b":
            qs.append((p, r["qid"], r["query"]))
llm = get_llm("deepseek-coder:6.7b")
OUT = HERE / "van_ablate.jsonl"
for v, tmpl in VARIANTS.items():
    chain = ChatPromptTemplate.from_template(tmpl) | llm
    for p, qid, q in qs:
        a = chain.invoke({"question": q}).content
        rec = dict(variant=v, project=p, qid=qid, noncommittal=is_noncommittal(a), answer=a)
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(v, p, qid, rec["noncommittal"], flush=True)
print("DONE ablate")

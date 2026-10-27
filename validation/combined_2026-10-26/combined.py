"""Kombine doğrulama: yedi düzeltme BİRLİKTE, deponun kendi kodu ile.

Kullanım:
    python combined.py <payapp|kubernetes|urllib3> retrieval   # yalnız Recall@10 vb.
    python combined.py <proj> full                             # retrieval + 5 soru x 3 model üretim

Ortam: LOCAL_EMBEDDING_MODEL ile embedding kolu değiştirilebilir (varsayılan
settings.py: BAAI/bge-base-en-v1.5). ARM etiketi çıktı dosya adına girer.
"""
import os, sys, json, time, re
from pathlib import Path

PROJ, MODE = sys.argv[1], sys.argv[2]
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
REPO = Path(r"C:\Users\kerem\Desktop\RAG")
ARM = os.getenv("ARM", "bge")
os.environ["CHROMA_PERSIST_DIR"] = str(HERE / f"chroma_{PROJ}_{ARM}")   # config import'undan ÖNCE
sys.path.insert(0, str(REPO))

import pandas as pd
from core.document_loader import load_code_files, corpus_manifest
from core.retriever import create_parent_document_retriever
import core.llm_factory as lf
from config import settings as S

CORPORA = Path(r"C:\Users\kerem\Desktop\corpora")
RETRY, POOL = "urllib3/util/retry.py", "urllib3/connectionpool.py"
API = "staging/src/k8s.io/api/flowcontrol/"
DEF = "pkg/apis/flowcontrol/%s/defaults.go"
BOOT = "staging/src/k8s.io/apiserver/pkg/apis/flowcontrol/bootstrap/default.go"
VAL = "pkg/apis/flowcontrol/validation/validation.go"
FS = "pkg/registry/flowcontrol/flowschema/strategy.go"
PLC = "pkg/registry/flowcontrol/prioritylevelconfiguration/strategy.go"
UFC = "staging/src/k8s.io/apiserver/pkg/util/flowcontrol/"
ALLDEF = [DEF % v for v in ("v1", "v1beta1", "v1beta2", "v1beta3")]

# Kubernetes altın etiketleri: sorunun anahtar tanımlayıcısının TANIMLANDIĞI
# dosya(lar) (grep ile, _test.go hariç). Birden çok sürümde tanımlıysa hepsi
# kabul edilir (Recall = herhangi biri top-10'da).
K8S_GOLD = {
    1: [FS], 2: [API + "v1beta2/types.go", API + "v1beta3/types.go"],
    3: [API + "v1beta3/types.go"], 4: [API + "v1/types.go", API + "v1beta3/types.go"],
    5: [PLC], 6: [FS],
    7: ["pkg/apis/flowcontrol/types.go"] + [API + v + "/types.go" for v in ("v1", "v1beta1", "v1beta2", "v1beta3")],
    8: [API + "v1beta3/types.go", DEF % "v1beta3"],
    9: [BOOT], 10: [BOOT], 11: [BOOT], 12: [BOOT],
    13: ALLDEF, 14: ALLDEF, 15: [DEF % "v1", DEF % "v1beta3"],
    16: [VAL], 17: [VAL], 18: [VAL],
    19: [UFC + "max_seats.go"], 20: [UFC + "request/seat_seconds.go"],
    21: [UFC + "request/width.go"], 22: [UFC + "request/width.go"],
    23: [UFC + "rule.go"], 24: [FS],
}

if PROJ == "payapp":
    ROOT, SUBDIRS, QCSV = Path(r"C:\Users\kerem\Desktop\PayApp"), None, REPO / "queries/payapp.csv"
    qset = json.load(open(HERE / "payapp_gold_qset.json", encoding="utf-8"))
    GOLD = {i + 1: g for i, g in enumerate(qset["gold"] if "gold" in qset else list(qset.values())[2])}
    QKEY = list(qset.values())[1]
    SELECT = [1, 3, 11, 17, 20]
elif PROJ == "kubernetes":
    ROOT, SUBDIRS, QCSV = CORPORA / "kubernetes", [
        "pkg/apis/flowcontrol", "pkg/registry/flowcontrol", "staging/src/k8s.io/api/flowcontrol",
        "staging/src/k8s.io/apiserver/pkg/apis/flowcontrol", "staging/src/k8s.io/apiserver/pkg/util/flowcontrol",
    ], REPO / "queries/kubernetes.csv"
    GOLD, QKEY = K8S_GOLD, None
    SELECT = [2, 6, 12, 18, 20]
elif PROJ == "urllib3":
    ROOT, SUBDIRS, QCSV = CORPORA / "urllib3", ["src"], REPO / "queries/urllib3.csv"
    GOLD = {i: [RETRY] for i in range(1, 12)}
    GOLD[12] = [POOL, RETRY]
    QKEY = None
    SELECT = [1, 4, 5, 8, 12]
else:
    raise SystemExit("unknown project")

qdf = pd.read_csv(QCSV)
QUERIES = {i + 1: (str(q), str(a)) for i, (q, a) in enumerate(zip(qdf["query"], qdf["expected_answer"]))}
if QKEY:  # altın etiketler eski soru sırasına göre — soru metni birebir aynı olmalı
    for i, q in enumerate(QKEY, 1):
        assert QUERIES[i][0].strip() == q.strip(), f"payapp Q{i} soru metni qset.json ile uyuşmuyor"

def is_gold(rel, gold):
    return any(rel == g or rel.endswith("/" + g) for g in gold)

# ── 1. İNDEKS ───────────────────────────────────────────────────────────────
log = {"project": PROJ, "arm": ARM, "embedding_model": S.LOCAL_EMBEDDING_MODEL}
docs = load_code_files(str(ROOT), subdirs=SUBDIRS)
man = corpus_manifest(docs, str(ROOT), SUBDIRS)
json.dump(man, open(HERE / f"manifest_{PROJ}_{ARM}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
t0 = time.time()
retriever, vs, store = create_parent_document_retriever(docs, collection_name=f"cv_{PROJ}_{ARM}", force_rebuild=True)
log["index_s"] = round(time.time() - t0, 1)

# ── 2. ETKİLEŞİM KONTROLLERİ (düzeltmeler birbirini bozuyor mu?) ─────────────
emb = lf.get_embeddings()
qp = getattr(emb, "query_prefix", None)
child = vs.get(include=["documents", "metadatas"])
ctexts = child["documents"]
pkeys = list(store.yield_keys())
parents = [p for p in store.mget(pkeys) if p is not None]
hdr_re = re.compile(r"^(//|#|<!--) file: ")
log["checks"] = {
    "n_files": man["n_files"], "git_commit": man["git_commit"], "git_dirty": man["git_dirty"],
    "n_child": len(ctexts), "n_parent": len(parents),
    "query_prefix": qp, "doc_prefix": getattr(emb, "doc_prefix", None),
    "child_with_header": sum(1 for t in ctexts if hdr_re.match(t)),
    "parent_with_header": sum(1 for p in parents if hdr_re.match(p.page_content)),
    # Önek gömme girdisine girmeli, SAKLANAN metne girmemeli:
    "child_text_contains_query_prefix": sum(1 for t in ctexts if "Represent this sentence" in t),
    "parent_max_len": max(len(p.page_content) for p in parents),
    "parent_max_len_wo_header": max(len(hdr_re.sub("", p.page_content).split("\n", 1)[-1]) if hdr_re.match(p.page_content) else len(p.page_content) for p in parents),
    "platforms_files_in_corpus": sum(1 for f in man["files"] if f.startswith(("Platforms/", "Properties/"))),
    "manifest_parent_chunk": man["embedding"]["parent_chunk"],
}

# ── 3. RETRIEVAL-ONLY ───────────────────────────────────────────────────────
K = 10
per_q, agg = [], dict(rec=0, gp=0, mrr=0, allg=0, n=0)
for i, (q, a) in QUERIES.items():
    gold = GOLD.get(i) or []
    got = retriever.invoke(q)[:K]
    files = [g.metadata.get("relative_path", "?") for g in got]
    row = dict(qid=i, files=files, gold=gold)
    if gold:
        hits = [is_gold(f, gold) for f in files]
        gh = {g for g in gold if any(f == g or f.endswith("/" + g) for f in files)}
        r = next((j + 1 for j, h in enumerate(hits) if h), None)
        row.update(hit=bool(r), rank=r, gp=sum(hits) / max(1, len(files)), allg=len(gh) / len(gold))
        agg["n"] += 1; agg["rec"] += bool(r); agg["gp"] += row["gp"]
        agg["mrr"] += 1 / r if r else 0; agg["allg"] += row["allg"]
    per_q.append(row)
n = agg["n"]
log["retrieval"] = dict(n=n, Recall10=round(agg["rec"] / n, 3), GoldPrec10=round(agg["gp"] / n, 3),
                        MRR=round(agg["mrr"] / n, 3), AllGold10=round(agg["allg"] / n, 3),
                        missed=[r["qid"] for r in per_q if r.get("gold") and not r["hit"]])
log["per_q"] = per_q
print(json.dumps({k: v for k, v in log.items() if k != "per_q"}, ensure_ascii=False, indent=1))
json.dump(log, open(HERE / f"retr_{PROJ}_{ARM}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if MODE != "full":
    sys.exit(0)

# ── 4. ÜRETİM: 5 soru x 3 model x {RAG, vanilla} ────────────────────────────
# RAGChain.invoke ile birebir aynı adımlar (retriever.invoke -> _format_docs ->
# RAG_PROMPT_TEMPLATE -> llm), yalnızca Ollama'nın prompt_eval_count'unu
# (kırpma tespiti için) kaydedebilmek üzere açılmış hâli.
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from generation.chains import _format_docs, format_docs_list
from generation.prompts import RAG_PROMPT_TEMPLATE, VANILLA_PROMPT_TEMPLATE
from evaluation.ragas_eval import is_noncommittal

MODELS = ["qwen2.5-coder:7b", "llama3:latest", "deepseek-coder:6.7b"]
OUT = HERE / f"gen_{PROJ}_{ARM}.jsonl"
done = set()
if OUT.exists():
    for line in OUT.open(encoding="utf-8"):
        r = json.loads(line); done.add((r["model"], r["qid"]))
rag_prompt = PromptTemplate(input_variables=["context", "question"], template=RAG_PROMPT_TEMPLATE)
van_prompt = ChatPromptTemplate.from_template(VANILLA_PROMPT_TEMPLATE)

for m in MODELS:
    os.environ["OLLAMA_MODEL"] = m
    llm = lf.get_llm(verbose=False)
    for i in SELECT:
        if (m, i) in done:
            continue
        q, ref = QUERIES[i]
        t = time.time()
        rdocs = retriever.invoke(q)
        ctx = _format_docs(rdocs)
        rr = llm.invoke(rag_prompt.format(context=ctx, question=q))
        rag_s = time.time() - t
        t = time.time()
        vr = llm.invoke(van_prompt.format_messages(question=q))
        van_s = time.time() - t
        files = [d.metadata.get("relative_path", "?") for d in rdocs]
        gold = GOLD.get(i) or []
        rec = dict(project=PROJ, arm=ARM, model=m, qid=i, query=q, expected_answer=ref,
                   rag_answer=rr.content, vanilla_answer=vr.content,
                   rag_latency_s=round(rag_s, 1), vanilla_latency_s=round(van_s, 1),
                   rag_prompt_tokens=rr.response_metadata.get("prompt_eval_count"),
                   rag_prompt_chars=len(rag_prompt.format(context=ctx, question=q)),
                   n_ctx_docs=len(rdocs), retrieved_files=files, gold=gold,
                   gold_hit=any(is_gold(f, gold) for f in files) if gold else None,
                   gold_name_in_context=any(Path(g).name in ctx for g in gold) if gold else None,
                   retrieved_contexts=format_docs_list(rdocs),
                   rag_noncommittal=is_noncommittal(rr.content),
                   van_noncommittal=is_noncommittal(vr.content))
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{PROJ}|{m}|Q{i}] rag {rag_s:.0f}s ptok={rec['rag_prompt_tokens']} goldhit={rec['gold_hit']} "
              f"rag_nc={rec['rag_noncommittal']} van_nc={rec['van_noncommittal']} van {van_s:.0f}s", flush=True)
print("DONE", PROJ)

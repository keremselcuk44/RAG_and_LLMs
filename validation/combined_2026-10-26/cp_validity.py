"""Hangi hakemin ragas_context_precision'ı gerçek bir şeyi ölçüyor?

Yayınlanan koşunun retrieved_contexts'i (ham page_content, rank sırasıyla)
diskteki pinlenmiş korpusa geri eşlenir; her soru için dosya-düzeyi altın
hassasiyeti (GoldPrec) hesaplanır ve her hakemin context_precision'ıyla
karşılaştırılır.
"""
import json, os, re
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
src = (HERE / "combined.py").read_text(encoding="utf-8")
ns = {"Path": Path}
exec(src[src.index("CORPORA ="):src.index("if PROJ ==")], ns)
qset = json.load(open(HERE / "payapp_gold_qset.json", encoding="utf-8"))
vals = list(qset.values())
GOLDS = {
    "payapp": {i + 1: g for i, g in enumerate(vals[2])},
    "kubernetes": ns["K8S_GOLD"],
    "urllib3": {**{i: [ns["RETRY"]] for i in range(1, 12)}, 12: [ns["POOL"], ns["RETRY"]]},
}
CSV = {
    "payapp": r"C:\Users\kerem\Downloads\results_evaluated (2).csv",
    "kubernetes": r"C:\Users\kerem\Desktop\kubernetes test\results_evaluated (1).csv",
    "urllib3": r"C:\Users\kerem\Downloads\results_evaluated (1).csv",
}
ROOTS = {"payapp": Path(r"C:\Users\kerem\Desktop\PayApp"),
         "kubernetes": ns["CORPORA"] / "kubernetes", "urllib3": ns["CORPORA"] / "urllib3"}
EXT = (".cs", ".xaml", ".xml", ".go", ".py")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


out = []
for proj, csv in CSV.items():
    files = {}
    for p in ROOTS[proj].rglob("*"):
        if p.suffix in EXT and ".git" not in p.parts and p.is_file():
            files[str(p.relative_to(ROOTS[proj])).replace(os.sep, "/")] = norm(p.read_text(encoding="utf-8", errors="ignore"))
    d = pd.read_csv(csv)
    qorder = list(dict.fromkeys(d["query"]))
    d["qid"] = d["query"].map({q: i for i, q in enumerate(qorder, 1)})
    gold = GOLDS[proj]
    rows = []
    mapped = total = 0
    for qid, g in d.groupby("qid"):
        ctxs = json.loads(g["retrieved_contexts"].iloc[0])
        gp_hits = []
        for c in ctxs:
            probe = norm(c)[:200]
            m = [f for f, t in files.items() if probe and probe in t]
            total += 1
            if m:
                mapped += 1
                # Belirsiz eşleşmede (lisans başlığı vb.) altın dosya varsa onu say
                gp_hits.append(any(any(f == x or f.endswith("/" + x) for x in gold.get(qid, [])) for f in m))
            else:
                gp_hits.append(False)
        # RAGAS context_precision rank-ağırlıklı: aynı biçimde hesapla (ilgili=altın dosya)
        rel = np.array(gp_hits, dtype=float)
        prec_at = np.cumsum(rel) / np.arange(1, len(rel) + 1)
        ap = (prec_at * rel).sum() / rel.sum() if rel.sum() else 0.0
        r = dict(project=proj, qid=qid, gold_prec=rel.mean() if len(rel) else np.nan, gold_ap=ap)
        for j, gj in g.groupby("judge_model"):
            r[j] = gj["ragas_context_precision"].mean()
            r[j + "_sd_over_generators"] = gj["ragas_context_precision"].std()
        rows.append(r)
    t = pd.DataFrame(rows)
    judges = sorted(d["judge_model"].unique())
    t["ensemble"] = t[judges].mean(axis=1)
    print(f"\n=== {proj}: {mapped}/{total} bağlam korpusa eşlendi; {len(t)} soru")
    print("ortalamalar:", {c: round(t[c].mean(), 3) for c in ["gold_prec", "gold_ap"] + judges + ["ensemble"]})
    for c in judges + ["ensemble"]:
        print(f"  {c:22s} mean={t[c].mean():.3f}  r(gold_prec)={t[c].corr(t['gold_prec']):+.2f}  "
              f"r(gold_ap)={t[c].corr(t['gold_ap']):+.2f}  MAE(gold_ap)={(t[c]-t['gold_ap']).abs().mean():.3f}  "
              f"üreticiler arası ort. SD={t.get(c + '_sd_over_generators', pd.Series([np.nan])).mean():.3f}")
    out.append(t)
pd.concat(out).to_csv(HERE / "cp_validity.csv", index=False)

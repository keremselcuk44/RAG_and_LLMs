"""
================================================================================
evaluation/judge_eval.py
================================================================================
Doğrudan LLM-as-judge MUTLAK puanlama (1-5).

Amaç: hakem-kayırması (self-preference) testi. Dönüşümlü bir hakem, her cevabı
(RAG ve Vanilla ayrı ayrı, KÖRLEME — hangi modelin ürettiği söylenmez, diğer
cevap gösterilmez) `expected_answer`'a karşı puanlar.

Çıktı sütunları:
    judge_model
    judge_rag_score,      judge_rag_score_norm      (norm = (x-1)/4  → 0..1)
    judge_vanilla_score,  judge_vanilla_score_norm
================================================================================
"""

import re
import json
import time
import pandas as pd

from core.logger import logger
from core.llm_factory import get_judge_llm

RUBRIC = """You are a strict evaluator of technical documentation answers.

Score the CANDIDATE ANSWER from 1 to 5 by how well it matches the REFERENCE
ANSWER for the given QUESTION:

5 = fully correct; all key facts from the reference are present (including
    specific file/class/identifier names where the reference has them).
4 = correct, only minor detail missing.
3 = partially correct; some key facts right, some missing or wrong.
2 = largely incorrect; only loosely related to the reference.
1 = wrong, empty, or "cannot find" type non-answer.

Judge ONLY factual agreement with the reference. Ignore writing style, length,
and tone. Do not reward confident-sounding but unsupported claims.

Return ONLY compact JSON: {"score": <int 1-5>, "reason": "<max 20 words>"}
"""


def _parse_score(text: str):
    if not text:
        return None, ""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            s = int(round(float(obj.get("score"))))
            return max(1, min(5, s)), str(obj.get("reason", ""))[:200]
        except Exception:
            pass
    m = re.search(r"\b([1-5])\b", text)
    return (int(m.group(1)), "") if m else (None, "")


def _score_one(llm, question: str, reference: str, candidate: str, retries: int = 2):
    cand = (candidate or "").strip()
    if not cand:
        return 1, "empty answer"
    # NOT: RUBRIC içinde literal JSON süslü parantezleri var; str.format KULLANMA.
    prompt = (
        RUBRIC
        + f"\n\nQUESTION:\n{question}"
        + f"\n\nREFERENCE ANSWER:\n{reference}"
        + f"\n\nCANDIDATE ANSWER:\n{cand}"
        + "\n\nJSON:"
    )
    for attempt in range(retries + 1):
        try:
            resp = llm.invoke(prompt)
            text = getattr(resp, "content", resp)
            score, reason = _parse_score(text if isinstance(text, str) else str(text))
            if score is not None:
                return score, reason
        except Exception as exc:
            logger.warning(f"[judge] deneme {attempt+1} hata: {exc}")
            time.sleep(1.5)
    return None, "unparseable"


def judge_answers(df: pd.DataFrame, judge_spec: str, score_vanilla: bool = True) -> pd.DataFrame:
    """df'e verilen hakemin mutlak puanlarını ekleyip döner (kopya)."""
    if df.empty or "expected_answer" not in df.columns:
        logger.warning("[judge] boş df veya expected_answer yok, atlanıyor.")
        return df

    llm = get_judge_llm(judge_spec)
    logger.info(f"⚖️  LLM-as-judge (mutlak 1-5) — hakem: {judge_spec} — {len(df)} satır")

    out = df.copy()
    rag_s, van_s = [], []
    for i, row in out.iterrows():
        q = str(row.get("query", ""))
        ref = str(row.get("expected_answer", ""))
        rs, _ = _score_one(llm, q, ref, str(row.get("rag_answer", "")))
        rag_s.append(rs)
        if score_vanilla and "vanilla_answer" in out.columns:
            vs, _ = _score_one(llm, q, ref, str(row.get("vanilla_answer", "")))
        else:
            vs = None
        van_s.append(vs)
        logger.info(f"  [{i}] rag={rs} vanilla={vs}")

    out["judge_model"] = judge_spec
    out["judge_rag_score"] = rag_s
    out["judge_rag_score_norm"] = [(x - 1) / 4 if x is not None else float("nan") for x in rag_s]
    out["judge_vanilla_score"] = van_s
    out["judge_vanilla_score_norm"] = [(x - 1) / 4 if x is not None else float("nan") for x in van_s]
    return out

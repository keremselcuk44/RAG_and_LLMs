import pandas as pd
import logging

logger = logging.getLogger("rag_pipeline")

def evaluate_rouge_both(results_df: pd.DataFrame) -> pd.DataFrame:
    """Hem RAG hem Vanilla cevaplar için ROUGE-L metriklerini hesaplar."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        logger.warning("rouge-score kütüphanesi eksik. Atlanıyor.")
        return results_df

    if "expected_answer" not in results_df.columns:
        return results_df

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    
    rag_f1, van_f1 = [], []

    for _, row in results_df.iterrows():
        ref = str(row.get("expected_answer", ""))
        
        s_rag = scorer.score(ref, str(row.get("rag_answer", "")))
        rag_f1.append(round(s_rag["rougeL"].fmeasure, 4))
        
        s_van = scorer.score(ref, str(row.get("vanilla_answer", "")))
        van_f1.append(round(s_van["rougeL"].fmeasure, 4))

    results_df = results_df.copy()
    results_df["rag_rouge_l_f1"] = rag_f1
    results_df["vanilla_rouge_l_f1"] = van_f1

    if rag_f1:
        logger.info(
            f"ROUGE Tamamlandı. RAG Ort F1: {sum(rag_f1)/len(rag_f1):.4f} | "
            f"Vanilla Ort F1: {sum(van_f1)/len(van_f1):.4f}"
        )
    return results_df
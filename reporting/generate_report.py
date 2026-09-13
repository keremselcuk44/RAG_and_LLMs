"""
================================================================================
reporting/generate_report.py
================================================================================
Tüm Modellerin Sonuçlarını Kapsayan Dinamik HTML ve Markdown Rapor Üreticisi
================================================================================
"""

import os
import glob
import math
import json
import pandas as pd


def _pick_source_csv(proje_dizini: str) -> str | None:
    """Rapor için okunacak CSV'yi seçer.

    Öncelik: LATEST_COMPARISON_CSV env > en yeni results_comparison_*.csv >
    results.csv > results_raw.csv
    """
    env_name = os.getenv("LATEST_COMPARISON_CSV", "").strip()
    if env_name:
        p = os.path.join(proje_dizini, env_name)
        return p if os.path.exists(p) else None

    comps = sorted(
        glob.glob(os.path.join(proje_dizini, "results_comparison_*.csv")),
        key=os.path.getmtime, reverse=True,
    )
    for cand in comps + [os.path.join(proje_dizini, "results.csv"),
                         os.path.join(proje_dizini, "results_raw.csv")]:
        if os.path.exists(cand):
            return cand
    return None

def _safe(val, fmt=".1f", scale=100, suffix="%", default="—"):
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return f"{val * scale:{fmt}}{suffix}"
    except Exception:
        return default

def generate_reports():
    proje_dizini = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    kaynak_csv = _pick_source_csv(proje_dizini)
    if not kaynak_csv:
        print("[HATA] Rapor için CSV bulunamadı (results_comparison_*.csv / results.csv / results_raw.csv).")
        return

    print(f"[generate_report] Okunuyor: {kaynak_csv}")
    df = pd.read_csv(kaynak_csv)

    # main.py çıktısında 'model' kolonu yoktur; tek modelli rapor için sentezle
    if "model" not in df.columns:
        df["model"] = os.getenv("GEN_MODEL_LABEL", "model")

    # Hakem kimdi?
    judge_env = os.environ.get("RAGAS_JUDGE_MODEL", "qwen2.5-coder:7b").strip()
    safe_judge_name = judge_env.replace(":", "_")

    # ── ÜST KISIM: KARŞILAŞTIRMA TABLOSU ──
    grouped = df.groupby('model').mean(numeric_only=True).reset_index()
    comp_rows_html = ""
    for _, row_m in grouped.iterrows():
        m_name = row_m['model']
        r_f1 = row_m.get('rag_rouge_l_f1', 0) * 100
        v_f1 = row_m.get('vanilla_rouge_l_f1', 0) * 100
        f_score = row_m.get('ragas_faithfulness', 0)
        rel_score = row_m.get('ragas_answer_relevancy', 0)
        cp_score = row_m.get('ragas_context_precision', 0)
        lat = row_m.get('rag_latency_s', 0)

        comp_rows_html += f"""
        <tr>
            <td><b>{m_name}</b></td>
            <td><code class="score-badge" style="background:#dbeafe;color:#1e40af">{r_f1:.1f}%</code></td>
            <td><code class="score-badge" style="background:#ffedd5;color:#9a3412">{v_f1:.1f}%</code></td>
            <td>{f_score:.3f}</td><td>{rel_score:.3f}</td><td>{cp_score:.3f}</td><td>{lat:.1f}s</td>
        </tr>"""

    multi_model_html = f"""
    <div class="section-card" style="border-left: 4px solid #7c3aed; margin-bottom: 30px;">
        <h2 class="section-title">🤖 Karşılaştırma Analizi (Jüri: {judge_env.upper()})</h2>
        <div class="ragas-table-wrapper" style="background:white; border-radius:12px; box-shadow:0 4px 10px rgba(0,0,0,0.05); overflow:hidden;">
            <table class="ragas-detail-table" style="width:100%; border-collapse:collapse; text-align:center;">
                <thead style="background:#1e293b; color:white;">
                    <tr><th style="padding:15px;">Model</th><th>RAG ROUGE F1</th><th>Vanilla ROUGE F1</th><th>Faithfulness</th><th>Answer Relevancy</th><th>Context Precision</th><th>Ort. Gecikme</th></tr>
                </thead>
                <tbody>{comp_rows_html}</tbody>
            </table>
        </div>
    </div>"""

    # ── ALT KISIM: SORU BAZINDA TÜM MODELLERİN CEVAPLARI ──
    html_cards = ""
    # Dataframe'i sorulara göre grupla
    grouped_by_query = df.groupby('query')

    q_idx = 1
    for query, group in grouped_by_query:
        exp_ans = str(group['expected_answer'].iloc[0]) if 'expected_answer' in group.columns else "Belirtilmedi"
        
        # Bu soru için modellerin cevaplarını tutacak HTML bloğu
        model_answers_html = ""
        
        for _, row in group.iterrows():
            m_name = row['model']
            rag_ans = str(row.get('rag_answer', '')).replace('\n', '<br>')
            van_ans = str(row.get('vanilla_answer', '')).replace('\n', '<br>')
            q_faith = row.get('ragas_faithfulness', None)
            r_f1 = row.get('rag_rouge_l_f1', None)
            v_f1 = row.get('vanilla_rouge_l_f1', None)
            
            # Gain (Kazanım) hesaplama
            gain_badge = ""
            if r_f1 is not None and v_f1 is not None and not math.isnan(r_f1) and not math.isnan(v_f1) and v_f1 > 0:
                q_gain = (r_f1 - v_f1) / v_f1 * 100
                gain_color = "#16a34a" if q_gain >= 0 else "#dc2626"
                gain_badge = f'<span style="background:{gain_color}; padding:2px 8px; border-radius:12px; color:white; font-size:11px;">Kazanım: {q_gain:+.1f}%</span>'

            # Her model için yan yana RAG ve Vanilla kutusu
            model_answers_html += f"""
            <div style="margin-bottom: 25px; border-bottom: 2px dashed #e2e8f0; padding-bottom: 15px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <h4 style="margin:0; color:#475569;">Cevaplayan Model: <b style="color:#0f172a;">{m_name}</b></h4>
                    {gain_badge}
                </div>
                <div style="display:grid; grid-template-columns: 1fr 1fr; gap:20px;">
                    <div style="background:#eff6ff; padding:15px; border-radius:8px; border:1px solid #bfdbfe;">
                        <h5 style="color:#1d4ed8; margin-top:0; margin-bottom:10px;">🔍 RAG Cevabı</h5>
                        <p style="font-size:14px; line-height:1.6; margin:0;">{rag_ans}</p>
                        <div style="font-size:12px; color:#64748b; margin-top:15px; padding-top:10px; border-top:1px solid #bfdbfe;">
                            ⏱ {row.get('rag_latency_s',0):.1f}s | ROUGE F1: {_safe(r_f1)} | Faithfulness (Jüri {judge_env}): {_safe(q_faith, default="N/A", scale=1, suffix="")}
                        </div>
                    </div>
                    <div style="background:#fff7ed; padding:15px; border-radius:8px; border:1px solid #fed7aa;">
                        <h5 style="color:#c2410c; margin-top:0; margin-bottom:10px;">🤖 Vanilla LLM Cevabı</h5>
                        <p style="font-size:14px; line-height:1.6; margin:0;">{van_ans}</p>
                        <div style="font-size:12px; color:#64748b; margin-top:15px; padding-top:10px; border-top:1px solid #fed7aa;">
                            ⏱ {row.get('vanilla_latency_s',0):.1f}s | ROUGE F1: {_safe(v_f1)}
                        </div>
                    </div>
                </div>
            </div>
            """

        html_cards += f"""
        <div class="card" id="q{q_idx}" style="background:white; border-radius:12px; box-shadow:0 4px 12px rgba(0,0,0,0.05); margin-bottom:40px; border:1px solid #cbd5e1; overflow:hidden;">
            <div style="background:#0f172a; color:white; padding:15px 20px; font-weight:bold; font-size:15px;">
                <span style="background:rgba(255,255,255,0.2); padding:3px 10px; border-radius:12px; margin-right:10px;">Soru #{q_idx}</span> 
                {query}
            </div>
            <div style="padding:20px;">
                <div style="background:#f0fdf4; border-left:5px solid #16a34a; padding:15px; margin-bottom:25px; color:#14532d; font-size:14px;">
                    🎯 <b>Hedef Doğru Cevap:</b> {exp_ans}
                </div>
                {model_answers_html}
            </div>
        </div>
        """
        q_idx += 1

    # ── HTML ŞABLONU ──
    html_content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <title>RAG Tez Raporu - Hakem: {judge_env}</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f8fafc; color: #334155; margin: 0; }}
        .header {{ background: linear-gradient(135deg, #0f172a, #1e3a8a); color: white; padding: 40px 20px; text-align: center; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 30px 20px; }}
        td {{ padding: 12px; border-bottom: 1px solid #e2e8f0; }}
    </style>
</head>
<body>
    <div class="header">
        <h1 style="margin:0 0 10px 0;">📊 RAG vs Vanilla Geniş Kapsamlı Analiz Raporu</h1>
        <div style="font-size: 16px;">
            Test Edilen Modeller: <b>{', '.join(df['model'].unique())}</b> <br><br>
            <span style="background:#f59e0b; color:black; padding:5px 15px; border-radius:20px; font-weight:bold;">⚖️ Hakem Jüri: {judge_env.upper()}</span>
        </div>
    </div>
    
    <div class="container">
        {multi_model_html}
        <h2 style="color:#1e293b; border-bottom:2px solid #cbd5e1; padding-bottom:10px; margin-bottom:25px;">📋 Soru Bazında Modellerin Karşılaştırmalı Cevapları</h2>
        {html_cards}
    </div>
</body>
</html>"""

    html_yolu = os.path.join(proje_dizini, f'rapor_judge_{safe_judge_name}.html')

    with open(html_yolu, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"\n[BAŞARILI] Raporlar kaydedildi!")
    print(f"👉 {html_yolu}")

if __name__ == '__main__':
    generate_reports()
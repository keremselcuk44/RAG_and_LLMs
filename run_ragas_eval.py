#!/usr/bin/env python3
"""
================================================================================
run_ragas_eval.py — Sabit cevap setini N hakemle YENİDEN puanlar
================================================================================
Üretim (generation) ile jüri aşamasını ayırır: cevaplar bir kez üretilip
kaydedilir (main.py / compare_models.py), sonra bu script aynı sabit seti her
hakemle puanlar. Böylece hakem etkisi izole edilir (self-preference testi).

Her hakem için `results_judged_by_<hakem>.csv` üretir; hepsini analiz için
`analyze_bias.py` birleştirir.

Kullanım:
    python run_ragas_eval.py --input results_generations.csv \\
        --judges qwen2.5-coder:7b llama3:latest deepseek-coder:6.7b \\
        --metrics both
    python run_ragas_eval.py --outdir results/urllib3/ragas --fill-missing-cp
        (yalnız NaN context_precision hücrelerini yeniden hesaplar; Amendment 4)
================================================================================
"""

# torch'u HER ŞEYDEN ÖNCE, doğrudan yükle: Kaggle'da torch 2.10 + transformers 5
# dolaylı import sırasında "partially initialized module 'torch' has no attribute 'fx'"
# dairesel import hatası veriyor; doğrudan ilk import bunu önler.
try:
    import torch  # noqa: F401
except Exception:
    pass

import os
import sys
import html
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

from core.logger import logger
from config.settings import OLLAMA_CHAT_MODEL
from evaluation.judge_eval import judge_answers
# NOT: evaluation.ragas_eval sadece --metrics ragas/both iken import edilir
# (ragas import sorunları judge-only çalıştırmayı bloke etmesin).


def _safe(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


def _norm(s: str) -> str:
    """analyze_bias._norm_name ile aynı: 'qwen2.5-coder_7b' -> 'qwen2.5-coder:7b'."""
    s = str(s)
    return s.replace("_", ":", 1) if ":" not in s else s


def _fmt(v, nd: int = 2) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f != f:  # NaN
        return "—"
    return f"{f:.{nd}f}"


def _mean(series) -> float:
    try:
        return pd.to_numeric(series, errors="coerce").mean()
    except Exception:
        return float("nan")


# ── HTML rapor: cevaplar + tüm metrikler (jüri 1-5, RAGAS, ROUGE) ──────────────
_METRICS = [
    ("judge_rag_score", "Jüri RAG (1-5)", 2),
    ("judge_vanilla_score", "Jüri Vanilla (1-5)", 2),
    ("ragas_faithfulness", "Faithfulness", 3),
    ("ragas_answer_relevancy", "Answer Relevancy", 3),
    ("ragas_context_precision", "Context Precision", 3),
    ("rag_rouge_l_f1", "RAG ROUGE-L F1", 3),
    ("vanilla_rouge_l_f1", "Vanilla ROUGE-L F1", 3),
]


def build_html_report(df: pd.DataFrame, out_path: Path) -> None:
    esc = lambda s: html.escape(str(s)).replace("\n", "<br>")
    models = sorted(df["model"].dropna().astype(str).unique())
    judges = sorted(df["judge_model"].dropna().astype(str).unique())
    present = [(c, lbl, nd) for c, lbl, nd in _METRICS
               if c in df.columns and df[c].notna().any()]

    # 1) Model özeti — tüm jüri ve soruların ortalaması
    head_cells = "".join(f"<th>{lbl}</th>" for _, lbl, _ in present)
    summary_rows = ""
    for m in models:
        sub = df[df["model"].astype(str) == m]
        cells = "".join(f"<td>{_fmt(_mean(sub[c]), nd)}</td>" for c, _, nd in present)
        summary_rows += f"<tr><td class='mdl'>{esc(m)}</td>{cells}</tr>"

    # 2) Jüri kayırması — model × jüri, "Jüri RAG (1-5)"
    sp_html = ""
    if "judge_rag_score" in df.columns and df["judge_rag_score"].notna().any():
        j_head = "".join(f"<th>{esc(j)}</th>" for j in judges)
        sp_rows = ""
        for m in models:
            tds = ""
            for j in judges:
                cell = df[(df["model"].astype(str) == m)
                          & (df["judge_model"].astype(str) == j)]["judge_rag_score"]
                diag = " class='diag'" if _norm(m) == _norm(j) else ""
                tds += f"<td{diag}>{_fmt(_mean(cell), 2)}</td>"
            sp_rows += f"<tr><td class='mdl'>{esc(m)}</td>{tds}</tr>"
        sp_html = (
            "<h2>Jüri Kayırması — Jüri RAG puanı (1-5)</h2>"
            "<p class='muted'>Satır: cevabı üreten model &nbsp;·&nbsp; sütun: puanlayan jüri &nbsp;·&nbsp; "
            "sarı köşegen = model kendi cevabını puanlıyor (self-preference).</p>"
            f"<table><thead><tr><th>Üretici \\ Jüri</th>{j_head}</tr></thead>"
            f"<tbody>{sp_rows}</tbody></table>"
        )

    # 3) Soru bazında: cevaplar + jüri bazlı metrik tablosu
    q_html = ""
    for qi, (query, g) in enumerate(df.groupby("query", sort=False), 1):
        exp = g["expected_answer"].iloc[0] if "expected_answer" in g.columns else ""
        blocks = ""
        for m in models:
            gm = g[g["model"].astype(str) == m]
            if gm.empty:
                continue
            r0 = gm.iloc[0]
            mrows = ""
            for _, rr in gm.iterrows():
                mrows += (
                    f"<tr><td>{esc(rr.get('judge_model', ''))}</td>"
                    f"<td>{_fmt(rr.get('judge_rag_score'), 2)}</td>"
                    f"<td>{_fmt(rr.get('judge_vanilla_score'), 2)}</td>"
                    f"<td>{_fmt(rr.get('ragas_faithfulness'), 3)}</td>"
                    f"<td>{_fmt(rr.get('ragas_answer_relevancy'), 3)}</td>"
                    f"<td>{_fmt(rr.get('ragas_context_precision'), 3)}</td></tr>"
                )
            rouge_line = (
                f"RAG ROUGE-L F1: <b>{_fmt(r0.get('rag_rouge_l_f1'), 3)}</b> &nbsp;|&nbsp; "
                f"Vanilla ROUGE-L F1: <b>{_fmt(r0.get('vanilla_rouge_l_f1'), 3)}</b>"
            )
            blocks += (
                "<div class='mblock'>"
                f"<h4>{esc(m)}</h4>"
                "<div class='ans'>"
                f"<div class='rag'><h5>RAG cevabı <span class='muted'>({_fmt(r0.get('rag_latency_s'), 1)}s)</span></h5>"
                f"<p>{esc(r0.get('rag_answer', ''))}</p></div>"
                f"<div class='van'><h5>Vanilla cevabı <span class='muted'>({_fmt(r0.get('vanilla_latency_s'), 1)}s)</span></h5>"
                f"<p>{esc(r0.get('vanilla_answer', ''))}</p></div>"
                "</div>"
                f"<p class='muted'>{rouge_line}</p>"
                "<table class='mini'><thead><tr><th>Jüri</th><th>RAG 1-5</th><th>Vanilla 1-5</th>"
                "<th>Faithf.</th><th>Ans.Rel.</th><th>Ctx.Prec.</th></tr></thead>"
                f"<tbody>{mrows}</tbody></table>"
                "</div>"
            )
        q_html += (
            "<div class='qcard'>"
            f"<div class='qhead'><span class='qnum'>Soru {qi}</span> {esc(query)}</div>"
            f"<div class='exp'><b>Beklenen cevap:</b> {esc(exp)}</div>"
            f"{blocks}</div>"
        )

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta http-equiv="Content-Type" content="text/html; charset=utf-8">
<title>RAG Değerlendirme Raporu</title>
<style>
 body{{font-family:'Segoe UI',Arial,sans-serif;background:#f1f5f9;color:#1e293b;margin:0}}
 .wrap{{max-width:1150px;margin:0 auto;padding:32px 20px}}
 h1{{margin:0 0 4px}} h2{{margin-top:34px;border-bottom:2px solid #cbd5e1;padding-bottom:6px}}
 .muted{{color:#64748b;font-size:13px}}
 table{{border-collapse:collapse;width:100%;background:#fff;margin:10px 0 8px;font-size:14px}}
 th,td{{border:1px solid #e2e8f0;padding:8px 10px;text-align:center}}
 th{{background:#1e293b;color:#fff}} td.mdl{{text-align:left;font-weight:600}}
 td.diag{{background:#fef9c3;font-weight:700}}
 .qcard{{background:#fff;border:1px solid #cbd5e1;border-radius:10px;margin:22px 0;overflow:hidden}}
 .qhead{{background:#0f172a;color:#fff;padding:12px 16px;font-weight:600}}
 .qnum{{background:rgba(255,255,255,.2);padding:2px 8px;border-radius:10px;margin-right:8px}}
 .exp{{background:#f0fdf4;border-left:4px solid #16a34a;padding:10px 16px;margin:14px;font-size:14px}}
 .mblock{{padding:6px 16px 16px;border-top:1px dashed #e2e8f0;margin-top:10px}}
 .ans{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
 .rag{{background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:10px}}
 .van{{background:#fff7ed;border:1px solid #fed7aa;border-radius:8px;padding:10px}}
 .rag h5,.van h5{{margin:0 0 6px}} .mini{{font-size:13px}} .mini th{{background:#334155}}
 p{{line-height:1.55;font-size:13.5px}}
</style></head><body><div class="wrap">
 <h1>RAG vs Vanilla — Değerlendirme Raporu</h1>
 <p class="muted">Üretilme: {ts} &nbsp;|&nbsp; Üreticiler: {esc(", ".join(models))} &nbsp;|&nbsp; Jüriler: {esc(", ".join(judges))}</p>
 <h2>Model Özeti — tüm jüri ve soruların ortalaması</h2>
 <table><thead><tr><th>Model</th>{head_cells}</tr></thead><tbody>{summary_rows}</tbody></table>
 {sp_html}
 <h2>Soru Bazında Cevaplar ve Metrikler</h2>
 {q_html}
</div></body></html>"""
    out_path.write_text(doc, encoding="utf-8")


CP = "ragas_context_precision"


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def fill_missing_cp(outdir: Path, judges=None, project=None) -> None:
    """Amendment 4: results_evaluated.csv'de YALNIZ NaN olan context_precision
    hücrelerini yeniden hesaplar. Dolu değerlere dokunmaz (sonda doğrulanır).

    Doldurulan her hücre `cp_filled.csv`'ye yazılır. Aynı değerler hakem başına
    `results_judged_by_<hakem>.csv` ve `.partial.csv`'ye de işlenir — aksi hâlde
    RAGAS aşaması yeniden çalıştırılınca .partial.csv'den yeniden kurulan dosyalar
    doldurulan değerleri NaN'la ezerdi. Kesilirse aynı komut kalan NaN'larla devam eder.
    """
    from evaluation.ragas_eval import context_precision_only

    comb = outdir / "results_evaluated.csv"
    if not comb.exists():
        logger.error(f"{comb} yok — önce RAGAS aşamasını çalıştırın.")
        sys.exit(1)
    df = pd.read_csv(comb)
    before = df.copy()
    miss = df[CP].isna()
    todo = sorted(df.loc[miss, "judge_model"].astype(str).unique())
    if judges:
        todo = [j for j in todo if j in judges]
    logger.info(f"context_precision NaN: {int(miss.sum())}/{len(df)} satır | hakemler: {todo or '—'}")
    if not todo:
        return
    if project:
        from core.provenance import enforce_lock
        enforce_lock(models=todo)

    backup = outdir / "results_evaluated.before_fill_cp.csv"
    if not backup.exists():
        before.to_csv(backup, index=False, encoding="utf-8")
    log_path = outdir / "cp_filled.csv"

    for judge in todo:
        m = miss & (df["judge_model"].astype(str) == judge)
        vals = context_precision_only(df[m], judge)
        df.loc[m, CP] = vals
        new = df.loc[m, ["judge_model", "model", "query", CP]].rename(columns={CP: "context_precision_new"})
        new.insert(3, "context_precision_old", float("nan"))
        new["filled"] = new["context_precision_new"].notna()
        new["filled_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        new.to_csv(log_path, mode="a", header=not log_path.exists(), index=False, encoding="utf-8")

        # aynı değerleri hakem dosyalarına (yalnız NaN hücrelere) işle
        key = {(str(r.model), str(r.query)): v for r, v in zip(df[m].itertuples(), df.loc[m, CP])}
        for p in (outdir / f"results_judged_by_{_safe(judge)}.csv",
                  outdir / f"results_judged_by_{_safe(judge)}.partial.csv"):
            if p.exists():
                jd = pd.read_csv(p)
                jm = jd[CP].isna()
                jd.loc[jm, CP] = [key.get((str(a), str(b)), float("nan"))
                                  for a, b in zip(jd.loc[jm, "model"], jd.loc[jm, "query"])]
                _write_atomic(jd, p)
        _write_atomic(df, comb)
        logger.info(f"✓ [{judge}] {int(new['filled'].sum())}/{len(new)} NaN hücre dolduruldu → {comb}")

    # Dolu değerler DEĞİŞMEDİ mi? (değişmişse dosyayı geri al ve dur)
    kept = before[CP].notna()
    if not before.loc[kept, CP].equals(df.loc[kept, CP]):
        _write_atomic(before, comb)
        raise RuntimeError("fill_missing_cp dolu bir context_precision değerini değiştirdi — geri alındı.")
    logger.info(f"context_precision NaN artık: {int(df[CP].isna().sum())}/{len(df)} | kayıt: {log_path}")
    try:
        build_html_report(df, outdir / "rapor_degerlendirme.html")
    except Exception as e:
        logger.error(f"HTML rapor oluşturulamadı: {e}")


def _pick_input() -> str | None:
    for c in ("results_generations.csv", "results.csv", "results_raw.csv"):
        if Path(c).exists():
            return c
    return None


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(description="Sabit cevap setini çoklu hakemle puanla")
    ap.add_argument("--input", help="Cevapları içeren CSV (varsayılan: otomatik)")
    ap.add_argument("--judges", nargs="+", help="Hakem model adları (birden çok)")
    ap.add_argument("--metrics", choices=["ragas", "judge", "both"], default="both")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--no-vanilla-judge", dest="vanilla_judge", action="store_false")
    ap.add_argument("--analyze", action="store_true", help="Bitince analyze_bias.py çalıştır")
    ap.add_argument("--checkpoint-every", type=int, default=5,
                    help="Her N SORUDA bir (tüm üretici modellerin satırlarıyla) ara sonucu diske yaz; "
                         "kesintiden sonra aynı komut kaldığı yerden devam eder. 0 = kapalı.")
    ap.add_argument("--limit", type=int, default=0, help="Yalnız ilk N satır (smoke test)")
    ap.add_argument("--project", help="Verilirse hakem digest'leri, prompt'lar ve yapılandırma "
                                      "preregistration/lock.json ile denetlenir; uyuşmazlıkta DURUR.")
    ap.add_argument("--fill-missing-cp", action="store_true",
                    help="Üretim/puanlama YAPMAZ: --outdir'deki results_evaluated.csv'de yalnız NaN olan "
                         "ragas_context_precision hücrelerini yeniden hesaplar (Amendment 4); "
                         "doldurulanlar cp_filled.csv'ye yazılır.")
    args = ap.parse_args()

    if args.fill_missing_cp:
        fill_missing_cp(Path(args.outdir), judges=args.judges, project=args.project)
        return

    csv_path = args.input or _pick_input()
    if not csv_path or not Path(csv_path).exists():
        logger.error("Girdi CSV bulunamadı. Önce main.py / compare_models.py çalıştırın.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    required = {"query", "rag_answer", "expected_answer", "retrieved_contexts"}
    missing = required - set(df.columns)
    if missing:
        logger.error(f"Eksik sütunlar: {missing}")
        sys.exit(1)
    if "model" not in df.columns:
        df["model"] = os.getenv("GEN_MODEL_LABEL", os.getenv("OLLAMA_MODEL", "model"))
        logger.info("'model' sütunu yok — tek üretici varsayıldı.")

    if args.limit:
        df = df.head(args.limit).copy()

    judges = args.judges or [os.getenv("RAGAS_JUDGE_MODEL", OLLAMA_CHAT_MODEL).strip()]
    if args.project:
        from core.provenance import enforce_lock
        enforce_lock(models=judges)
    logger.info(f"Girdi: {csv_path} ({len(df)} satır) | Hakemler: {judges} | Metrik: {args.metrics}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    frames = []

    # Soru grupları: context_precision tekilleştirmesi (ragas_eval) aynı sorunun
    # TÜM üretici satırlarını aynı çağrıda görmeyi gerektirir; bu yüzden parçalar
    # satır değil SORU bazında kesilir.
    queries = list(dict.fromkeys(df["query"].astype(str)))
    step = args.checkpoint_every if args.checkpoint_every and args.checkpoint_every > 0 else len(queries)
    chunks = [queries[i:i + step] for i in range(0, len(queries), step)]

    for judge in judges:
        logger.info("=" * 70)
        logger.info(f" HAKEM: {judge}")
        logger.info("=" * 70)
        out = outdir / f"results_judged_by_{_safe(judge)}.csv"
        # ARA KAYIT (ROOT_CAUSE_REPORT §12.7): 45 satırlık RAGAS koşusu bitmek
        # üzereyken süreç öldü ve sonuçlar yalnız sonda yazıldığı için hepsi
        # kayboldu. Artık her parça bitince .partial.csv'ye EKLENİR; aynı komut
        # yeniden çalıştırılınca bitmiş sorular atlanır.
        partial = outdir / f"results_judged_by_{_safe(judge)}.partial.csv"
        done = set()
        if partial.exists():
            done = set(pd.read_csv(partial)["query"].astype(str))
            logger.info(f"↻ Ara kayıt bulundu: {partial} — {len(done)} soru atlanacak.")

        for ci, chunk in enumerate(chunks, 1):
            todo = [q for q in chunk if q not in done]
            if not todo:
                continue
            jdf = df[df["query"].astype(str).isin(todo)].copy()
            logger.info(f"[{judge}] parça {ci}/{len(chunks)}: {len(todo)} soru, {len(jdf)} satır")

            if args.metrics in ("judge", "both"):
                jdf = judge_answers(jdf, judge, score_vanilla=args.vanilla_judge)

            if args.metrics in ("ragas", "both"):
                # ROUGE-L saf sözlükseldir (model kullanmaz) — RAGAS'tan bağımsız çalışsın.
                try:
                    from evaluation.rouge_eval import evaluate_rouge_both
                    jdf = evaluate_rouge_both(jdf)
                except Exception as e:
                    logger.error(f"ROUGE atlandı: {e}")
                # RAGAS: Kaggle'da paket çakışması (ragas ↔ langchain-community) olabilir.
                # Hatası; judge (1-5) + ROUGE + HTML sonuçlarını düşürmesin.
                try:
                    from evaluation.ragas_eval import evaluate_with_ragas
                    os.environ["RAGAS_JUDGE_MODEL"] = judge  # evaluate_with_ragas bunu okur
                    ragas_df = evaluate_with_ragas(jdf.copy())
                    for col in [c for c in ragas_df.columns if c.startswith("ragas_")]:
                        jdf[col] = ragas_df[col].values
                except Exception as e:
                    import traceback
                    logger.error(f"RAGAS atlandı (judge + ROUGE korunuyor): {e}")
                    traceback.print_exc()  # TAM hata izi — RAGAS'ın neden çalışmadığını görmek için

            jdf["judge_model"] = judge
            jdf.to_csv(partial, mode="a", header=not partial.exists(), index=False, encoding="utf-8")
            done.update(todo)
            logger.info(f"  ✓ ara kayıt: {partial} ({len(done)}/{len(queries)} soru)")

        jdf = pd.read_csv(partial)
        # Girdi sırasına geri diz (model, soru)
        order = {(str(m), str(q)): i for i, (m, q) in enumerate(zip(df["model"], df["query"]))}
        jdf["_o"] = [order.get((str(m), str(q)), 10**9) for m, q in zip(jdf["model"], jdf["query"])]
        jdf = jdf.sort_values("_o").drop(columns="_o").reset_index(drop=True)
        jdf.to_csv(out, index=False, encoding="utf-8")
        written.append(str(out))
        frames.append(jdf)
        logger.info(f"✓ Kaydedildi: {out}")

    logger.info(f"\nToplam {len(written)} hakem dosyası yazıldı.")
    for w in written:
        logger.info(f"  - {w}")

    # ── Birleşik CSV + kullanıcıya yönelik HTML rapor ──
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        comb_csv = outdir / "results_evaluated.csv"
        combined.to_csv(comb_csv, index=False, encoding="utf-8")
        logger.info(f"✓ Birleşik CSV (tüm jüriler): {comb_csv}")
        # Ön-kayıtlı birincil tablo: ham fark, ret-hariç fark, ret oranı
        if {"judge_rag_score", "judge_vanilla_score"} <= set(combined.columns):
            try:
                from reporting.primary_table import write_primary_tables
                pt = write_primary_tables(combined, str(outdir))
                logger.info("✓ Birincil tablo (model, hakemler ortalaması):\n"
                            + pt["model"].to_string(index=False))
                for pth in pt["paths"].values():
                    logger.info(f"  - {pth}")
            except Exception as e:
                logger.error(f"Birincil tablo oluşturulamadı: {e}")
        try:
            report_html = outdir / "rapor_degerlendirme.html"
            build_html_report(combined, report_html)
            logger.info(f"✓ HTML rapor: {report_html}")
        except Exception as e:
            logger.error(f"HTML rapor oluşturulamadı: {e}")

    if args.analyze:
        try:
            from analyze_bias import analyze
            analyze(str(outdir))
        except Exception as e:
            logger.error(f"analyze_bias hatası: {e}")


if __name__ == "__main__":
    main()

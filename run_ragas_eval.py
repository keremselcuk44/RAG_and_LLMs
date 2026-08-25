#!/usr/bin/env python3
"""
================================================================================
run_ragas_eval.py (Modüler Versiyon)
================================================================================
Mevcut results.csv (veya results_raw.csv) üzerinde yalnızca RAGAS değerlendirmesini 
çalıştırır, sonuçları günceller ve raporu yeniler.
================================================================================
"""

import sys
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Yeni mimarimizdeki modülleri içeri aktarıyoruz
from core.logger import logger
from evaluation.ragas_eval import evaluate_with_ragas
from reporting.generate_report import generate_reports

def main():
    load_dotenv()
    
    print("\n" + "="*65)
    print("  RAGAS Bağımsız Değerlendirme Aracı")
    print("  Mevcut CSV'ye RAGAS skorlarını ekler ve raporları yeniler")
    print("="*65 + "\n")

    # ── 1. CSV Oku ───────────────────────────────────────────────────────────
    csv_path = "results.csv" if Path("results.csv").exists() else "results_raw.csv"
    if not Path(csv_path).exists():
        logger.error(f"HATA: {csv_path} bulunamadı. Önce main.py'yi çalıştırın.")
        sys.exit(1)

    logger.info(f"Okunuyor: {csv_path}")
    df = pd.read_csv(csv_path)
    
    required = {"query", "rag_answer", "expected_answer", "retrieved_contexts"}
    missing = required - set(df.columns)
    if missing:
        logger.error(f"HATA: Eksik sütunlar var: {missing}")
        sys.exit(1)

    # ── 2. Yeniden Hesaplama Kontrolü ────────────────────────────────────────
    force = "--force" in sys.argv or "-f" in sys.argv
    has_nans = "ragas_faithfulness" in df.columns and df["ragas_faithfulness"].isna().any()

    if "ragas_faithfulness" in df.columns and not force and not has_nans:
        try:
            override = input("RAGAS skorları zaten var. Yeniden hesaplansın mı? (e/H): ").strip().lower()
            if override not in {"e", "evet", "y", "yes"}:
                logger.info("Değerlendirme atlandı. Sadece rapor yenileniyor...")
                generate_reports()
                return
        except (EOFError, KeyboardInterrupt):
            pass

    # ── 3. RAGAS Çalıştır (Modüler yapıdan çağırıyoruz) ──────────────────────
    logger.info(f"RAGAS değerlendirmesi başlıyor ({len(df)} sorgu)...")
    ragas_result = evaluate_with_ragas(df)

    if ragas_result is None:
        logger.error("RAGAS değerlendirmesi başarısız oldu veya atlandı.")
        sys.exit(1)

    # ── 4. Sonuçları Birleştir ve Kaydet ─────────────────────────────────────
    ragas_cols = [c for c in ragas_result.columns if c.startswith("ragas_")]
    for col in ragas_cols:
        df[col] = ragas_result[col].values

    df.to_csv("results.csv", index=False, encoding="utf-8")
    logger.info("✓ results.csv RAGAS skorlarıyla başarıyla güncellendi.")

    # ── 5. Raporu Yenile ─────────────────────────────────────────────────────
    try:
        generate_reports()
        logger.info("✓ Görsel raporlar (HTML/MD) başarıyla yenilendi.")
    except Exception as e:
        logger.error(f"Rapor oluşturma hatası: {e}")

if __name__ == "__main__":
    main()
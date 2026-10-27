try:
    import torch  # noqa: F401  (torch'u transformers'tan önce yükle — Kaggle torch 2.10 fix)
except Exception:
    pass

import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from colorama import Fore, Style

from config.settings import PROVIDER, INCLUDE_SUBDIRS, MAX_FILES
from core.logger import logger
from core.llm_factory import get_llm
from core.document_loader import load_code_files
from core.retriever import create_parent_document_retriever
from core.queryset import resolve_queryset
from generation.chains import build_rag_chain, format_docs_list
from generation.generator import generate_rag_answer, generate_vanilla_answer
# evaluation.* yalnızca beklenen cevap varsa (değerlendirme aşamasında) import edilir


def print_banner():
    print(f"\n{Fore.CYAN}" + "╔" + "═" * 62 + "╗")
    print("║     RAG Dokümantasyon Pipeline'ı — Tez Deneyi                ║")
    print("║     'RAG'ın Yazılım Dokümantasyonu Doğruluğuna Etkisi'      ║")
    print("╚" + "═" * 62 + f"╝{Style.RESET_ALL}\n")


def _ask(prompt: str, default: str = "") -> str:
    """TTY varsa sorar; yoksa (Kaggle batch) sessizce default döner."""
    if not sys.stdin or not sys.stdin.isatty():
        return default
    return input(prompt).strip().strip('"') or default


def load_queryset(csv_path: str, limit: int = 0):
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        if "query" in df.columns:
            sorgular = df["query"].astype(str).tolist()
            beklenen = (df["expected_answer"].astype(str).tolist()
                        if "expected_answer" in df.columns else [""] * len(sorgular))
            if limit and limit > 0:
                sorgular, beklenen = sorgular[:limit], beklenen[:limit]
            print(f"✓ {len(sorgular)} sorgu yüklendi: {csv_path}")
            return sorgular, beklenen
    return [], []


def parse_args():
    p = argparse.ArgumentParser(description="RAG vs Vanilla dokümantasyon deneyi")
    p.add_argument("--codebase", help="Kod tabanı klasörü")
    p.add_argument("--queryset", help="Soru seti CSV (varsayılan: queries/<klasör_adı>.csv)")
    p.add_argument("--collection", default="code_knowledge", help="Chroma koleksiyon adı")
    p.add_argument("--subdirs", help="Virgülle ayrılmış alt dizinler (ör. pkg/scheduler,pkg/controller)")
    p.add_argument("--limit", type=int, default=0, help="İşlenecek maksimum sorgu sayısı (0=hepsi)")
    p.add_argument("--rebuild", dest="rebuild", action="store_true", help="Vektör DB'yi sıfırdan kur")
    p.add_argument("--no-rebuild", dest="rebuild", action="store_false")
    p.set_defaults(rebuild=None)
    return p.parse_args()


def main():
    args = parse_args()
    load_dotenv()
    print_banner()

    # 1. API Kontrolü
    if PROVIDER != "ollama" and not os.getenv(f"{PROVIDER.upper()}_API_KEY"):
        print(f"{Fore.RED}HATA: {PROVIDER.upper()}_API_KEY bulunamadı!{Style.RESET_ALL}")
        sys.exit(1)

    # 2. Kod tabanı
    varsayilan = str(Path("./PayApp").resolve()) if Path("./PayApp").exists() else "./test_project"
    klasor = args.codebase or _ask(f"\nKod tabanı klasörü (varsayılan: {varsayilan}): ", varsayilan)
    koleksiyon = args.collection or _ask("Koleksiyon adı (varsayılan: code_knowledge): ", "code_knowledge")
    subdirs = ([s.strip() for s in args.subdirs.split(",") if s.strip()]
               if args.subdirs else (INCLUDE_SUBDIRS or None))

    belgeler = load_code_files(klasor, subdirs=subdirs)
    if not belgeler:
        print(f"{Fore.RED}Verilen klasörde kod bulunamadı. Çıkılıyor.{Style.RESET_ALL}")
        sys.exit(1)
    if subdirs:
        print(f"{Fore.CYAN}Kapsam: {subdirs}{Style.RESET_ALL}")
    if MAX_FILES:
        print(f"{Fore.CYAN}MAX_FILES={MAX_FILES}{Style.RESET_ALL}")

    # Proje değişiminde (PayApp -> Kubernetes) eski vektörlerin karışmaması için
    if args.rebuild is None:
        force = _ask("Vektör veritabanını sıfırdan oluştur? (e/H): ", "h").lower() in {"e", "evet", "y", "yes"}
    else:
        force = args.rebuild

    p_retriever, _, _ = create_parent_document_retriever(belgeler, koleksiyon, force_rebuild=force)

    # 3. Zincirler
    rag_chain = build_rag_chain(p_retriever)
    vanilla_llm = get_llm(verbose=False)

    # 4. Soru seti
    qs_default = args.queryset or resolve_queryset(klasor)
    if not qs_default:
        qs_default = _ask("\nSoru seti CSV yolu: ", "")
    sorgular, beklenen_cevaplar = load_queryset(str(qs_default) if qs_default else "", args.limit)
    if not sorgular:
        print(f"{Fore.RED}Soru seti bulunamadı/boş. 'python build_queryset.py <klasör>' ile şablon oluşturun.{Style.RESET_ALL}")
        sys.exit(1)

    satirlar = []
    print(f"\n{Fore.CYAN}--- Deneyler Çalıştırılıyor ---{Style.RESET_ALL}")
    for sorgu, beklenen in tqdm(zip(sorgular, beklenen_cevaplar), total=len(sorgular)):
        rag_res = generate_rag_answer(rag_chain, sorgu, None)
        van_res = generate_vanilla_answer(vanilla_llm, sorgu)

        alinan_baglamlar = format_docs_list(rag_res["source_chunks"])
        satirlar.append({
            "model": os.getenv("OLLAMA_MODEL", PROVIDER),
            "query": sorgu,
            "expected_answer": beklenen,
            "rag_answer": rag_res["answer"],
            "vanilla_answer": van_res["answer"],
            "rag_latency_s": round(rag_res["latency_s"], 3),
            "vanilla_latency_s": round(van_res["latency_s"], 3),
            "retrieved_contexts": json.dumps(alinan_baglamlar, ensure_ascii=False),
        })

    # 5. Kayıt + değerlendirme
    df = pd.DataFrame(satirlar)
    df.to_csv("results_raw.csv", index=False, encoding="utf-8")
    print(f"\n{Fore.GREEN}✓ Ham sonuçlar 'results_raw.csv' dosyasına kaydedildi.{Style.RESET_ALL}")

    if any(str(b).strip() for b in beklenen_cevaplar):
        from evaluation.ragas_eval import evaluate_with_ragas
        from evaluation.rouge_eval import evaluate_rouge_both
        print(f"\n{Fore.CYAN}--- RAGAS & ROUGE Değerlendirmesi ---{Style.RESET_ALL}")
        ragas_df = evaluate_with_ragas(df)
        if ragas_df is not None:
            for col in [c for c in ragas_df.columns if c.startswith("ragas_")]:
                df[col] = ragas_df[col].values
            print(f"{Fore.GREEN}✓ RAGAS metrikleri hesaplandı.{Style.RESET_ALL}")

        df = evaluate_rouge_both(df)
        df.to_csv("results.csv", index=False, encoding="utf-8")
        print(f"{Fore.GREEN}✓ Final sonuçları 'results.csv' dosyasına kaydedildi.{Style.RESET_ALL}")

    # 6. Rapor
    try:
        os.environ.setdefault("GEN_MODEL_LABEL", os.getenv("OLLAMA_MODEL", PROVIDER))
        from reporting.generate_report import generate_reports
        generate_reports()
        print(f"{Fore.GREEN}✓ HTML raporu oluşturuldu.{Style.RESET_ALL}")
    except Exception as e:
        logger.warning(f"Görsel rapor oluşturulamadı: {e}")


if __name__ == "__main__":
    main()

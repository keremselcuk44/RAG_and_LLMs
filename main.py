import os
import sys
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from colorama import Fore, Style

from config.settings import PROVIDER, CHROMA_PERSIST_DIR
from core.logger import logger
from core.llm_factory import get_llm
from core.document_loader import load_code_files
from core.retriever import create_parent_document_retriever
from generation.chains import build_rag_chain
from generation.generator import generate_rag_answer, generate_vanilla_answer
from evaluation.rouge_eval import evaluate_rouge_both
from evaluation.ragas_eval import evaluate_with_ragas

def print_banner():
    print(f"\n{Fore.CYAN}" + "╔" + "═"*62 + "╗")
    print("║     RAG Dokümantasyon Pipeline'ı — Tez Deneyi                ║")
    print("║     'RAG'ın Yazılım Dokümantasyonu Doğruluğuna Etkisi'      ║")
    print("╚" + "═"*62 + f"╝{Style.RESET_ALL}\n")

def get_queries() -> tuple:
    csv_yolu = input("\nTest soruları içeren CSV (yoksa manuel girmek için ENTER): ").strip().strip('"')
    if csv_yolu and Path(csv_yolu).exists():
        df = pd.read_csv(csv_yolu)
        if "query" in df.columns:
            sorgular = df["query"].astype(str).tolist()
            beklenen = df["expected_answer"].astype(str).tolist() if "expected_answer" in df.columns else [""] * len(sorgular)
            print(f"✓ {len(sorgular)} sorgu yüklendi.")
            return sorgular, beklenen

    sorgular, beklenen = [], []
    print("\nSorguları manuel girin (Bitirmek için boş satırda ENTER):")
    while True:
        s = input(f"  Sorgu #{len(sorgular)+1}: ").strip()
        if not s: break
        b = input(f"  Beklenen cevap (isteğe bağlı): ").strip()
        sorgular.append(s)
        beklenen.append(b)
    return sorgular, beklenen

def main():
    load_dotenv()
    print_banner()

    # 1. API Kontrolü
    if PROVIDER != "ollama" and not os.getenv(f"{PROVIDER.upper()}_API_KEY"):
        print(f"{Fore.RED}HATA: {PROVIDER.upper()}_API_KEY .env dosyasında bulunamadı!{Style.RESET_ALL}")
        sys.exit(1)

    # 2. Kod Yükleme ve İndeksleme
    varsayilan = str(Path("./PayApp").resolve()) if Path("./PayApp").exists() else "./test_project"
    klasor = input(f"\nKod tabanı klasörü (varsayılan: {varsayilan}): ").strip() or varsayilan
    koleksiyon = input(f"Koleksiyon adı (varsayılan: code_knowledge): ").strip() or "code_knowledge"

    belgeler = load_code_files(klasor)
    if not belgeler:
        print(f"{Fore.RED}Verilen klasörde kod bulunamadı. Çıkılıyor.{Style.RESET_ALL}")
        sys.exit(1)

    p_retriever, _, _ = create_parent_document_retriever(belgeler, koleksiyon)
    
    # 3. Zincirleri Hazırlama
    rag_chain = build_rag_chain(p_retriever)
    vanilla_llm = get_llm(verbose=False)

    # 4. Sorguları İşleme
    sorgular, beklenen_cevaplar = get_queries()
    satirlar = []

    print(f"\n{Fore.CYAN}--- Deneyler Çalıştırılıyor ---{Style.RESET_ALL}")
    for i, (sorgu, beklenen) in enumerate(tqdm(zip(sorgular, beklenen_cevaplar), total=len(sorgular)), 1):
        # Tez: Özel metadata filtresi mantığı
        #filter_kw = {"auth": "auth", "login": "auth", "url": "url", "routing": "url", "view": "view", "api": "api"}
        #meta_filter = next(({'file_name': {'$contains': v}} for k, v in filter_kw.items() if k in sorgu.lower()), None)
        
        rag_res = generate_rag_answer(rag_chain, sorgu, None)
        van_res = generate_vanilla_answer(vanilla_llm, sorgu)

        alinan_baglamlar = [doc.page_content for doc in rag_res["source_chunks"]]
        satirlar.append({
            "query": sorgu,
            "expected_answer": beklenen,
            "rag_answer": rag_res["answer"],
            "vanilla_answer": van_res["answer"],
            "rag_latency_s": round(rag_res["latency_s"], 3),
            "vanilla_latency_s": round(van_res["latency_s"], 3),
            "retrieved_contexts": json.dumps(alinan_baglamlar, ensure_ascii=False),
        })
        
        print(f"\n{Fore.GREEN}[RAG]{Style.RESET_ALL} {rag_res['answer']}")
        print(f"{Fore.YELLOW}[VANILLA]{Style.RESET_ALL} {van_res['answer']}")

    # 5. Sonuç Kayıt ve Değerlendirme
    df = pd.DataFrame(satirlar)
    df.to_csv("results_raw.csv", index=False, encoding="utf-8")
    print(f"\n{Fore.GREEN}✓ Ham sonuçlar kaydedildi.{Style.RESET_ALL}")

    if any(b.strip() for b in beklenen_cevaplar):
        print(f"\n{Fore.CYAN}--- RAGAS & ROUGE Değerlendirmesi ---{Style.RESET_ALL}")
        ragas_df = evaluate_with_ragas(df)
        if ragas_df is not None:
            for col in [c for c in ragas_df.columns if c.startswith("ragas_")]:
                df[col] = ragas_df[col].values
            print(f"{Fore.GREEN}✓ RAGAS metrikleri hesaplandı.{Style.RESET_ALL}")
        
        df = evaluate_rouge_both(df)
        df.to_csv("results.csv", index=False, encoding="utf-8")
        print(f"{Fore.GREEN}✓ Final sonuçları 'results.csv' dosyasına kaydedildi.{Style.RESET_ALL}")
    
    # Rapor tetikleme
    try:
        from reporting.generate_report import generate_reports
        generate_reports()
        print(f"{Fore.GREEN}✓ HTML & Markdown raporları oluşturuldu.{Style.RESET_ALL}")
    except Exception as e:
        logger.warning(f"Görsel rapor oluşturulamadı: {e}")

if __name__ == "__main__":
    main()
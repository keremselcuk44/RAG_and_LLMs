#!/usr/bin/env python3
"""
================================================================================
compare_models.py (Modüler Versiyon - GitHub & Veri İzolasyon Destekli)
================================================================================
Ollama üzerindeki farklı modelleri test eder ve sonuçların hiçbir hakem testinde
ezilmemesi için dosyaları eşsiz isimlerle kaydeder.
================================================================================
"""

import os
import sys
import json
import subprocess
import argparse
import shutil
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from colorama import Fore, Style
from dotenv import load_dotenv

# Yeni Mimari İçe Aktarmaları
from core.logger import logger
from core.llm_factory import get_llm
from core.document_loader import load_code_files
from core.retriever import create_parent_document_retriever
from generation.chains import build_rag_chain
from generation.generator import generate_rag_answer, generate_vanilla_answer
from evaluation.rouge_eval import evaluate_rouge_both
from evaluation.ragas_eval import evaluate_with_ragas
from reporting.generate_report import generate_reports

def get_installed_ollama_models():
    try:
        res = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True)
        lines = res.stdout.strip().split("\n")
        models = []
        for line in lines[1:]: 
            parts = line.split()
            if parts:
                models.append(parts[0])
        return models
    except Exception as e:
        logger.warning(f"Ollama modelleri listelenemedi: {e}")
        return ["llama3:latest"]

def pull_ollama_model(model_name):
    print(f"\n{Fore.YELLOW}📥 '{model_name}' modeli indiriliyor (ollama pull {model_name})...{Style.RESET_ALL}")
    try:
        subprocess.run(["ollama", "pull", model_name], check=True)
        print(f"{Fore.GREEN}✓ '{model_name}' başarıyla indirildi.{Style.RESET_ALL}")
        return True
    except Exception as e:
        print(f"{Fore.RED}❌ Model indirilemedi: {e}{Style.RESET_ALL}")
        return False

def github_reposunu_indir(repo_url, hedef_klasor="/content/temp_github_repo"):
    if os.path.exists(hedef_klasor):
        shutil.rmtree(hedef_klasor)
    
    print(f"\n{Fore.CYAN}📦 GitHub'dan klonlanıyor: {repo_url}...{Style.RESET_ALL}")
    
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, hedef_klasor], 
            check=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE
        )
        print(f"{Fore.GREEN}✅ Proje başarıyla indirildi ve analize hazır!{Style.RESET_ALL}")
        return hedef_klasor
    except subprocess.CalledProcessError as e:
        print(f"{Fore.RED}❌ Klonlama Hatası: {e.stderr.decode('utf-8')}{Style.RESET_ALL}")
        return None

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Çoklu Ollama Model Karşılaştırma Testi")
    parser.add_argument("--models", nargs="+", help="Test edilecek model adları")
    args = parser.parse_args()

    print(f"\n{Fore.CYAN}╔══════════════════════════════════════════════════════════════╗")
    print("║      ÇOKLU MODEL KARŞILAŞTIRMA VE TEST ARACI (OLLAMA)        ║")
    print(f"╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}\n")

    installed = get_installed_ollama_models()
    print(f"📋 Sistemde Kurulu Modeller: {Fore.GREEN}{', '.join(installed)}{Style.RESET_ALL}")

    # Hakem kim? (Raporlama ve Dosya İsimlendirme İçin)
    judge_env = os.environ.get("RAGAS_JUDGE_MODEL", "qwen2.5-coder:7b").strip()
    safe_judge_name = judge_env.replace(":", "_")
    print(f"⚖️ Aktif Jüri (Hakem): {Fore.MAGENTA}{judge_env.upper()}{Style.RESET_ALL}")

    target_models = args.models
    if not target_models:
        inp = input("\nTest etmek istediğiniz modelleri boşlukla ayırarak girin\n(boş bırakırsanız kurulu tüm modeller test edilir): ").strip()
        target_models = inp.split() if inp else installed

    valid_models = []
    for model in target_models:
        if model not in installed and not any(m.startswith(model) for m in installed):
            ans = input(f"\n'{model}' kurulu değil. İndirilsin mi? (e/H): ").strip().lower()
            if ans in {"e", "evet", "y", "yes"}:
                if pull_ollama_model(model):
                    valid_models.append(model)
            else:
                print(f"Atlanıyor: {model}")
        else:
            valid_models.append(model)

    if not valid_models:
        print(f"{Fore.RED}Test edilecek geçerli model bulunamadı. Çıkılıyor.{Style.RESET_ALL}")
        return

    csv_yolu = input("\nTest soruları içeren CSV (varsayılan: sample_queries.csv): ").strip().strip('"') or "sample_queries.csv"
    if not Path(csv_yolu).exists():
        print(f"{Fore.RED}HATA: {csv_yolu} bulunamadı! Çoklu model testi için CSV şarttır.{Style.RESET_ALL}")
        return
    
    df_queries = pd.read_csv(csv_yolu)
    sorgular = df_queries["query"].astype(str).tolist()
    beklenen_cevaplar = df_queries["expected_answer"].astype(str).tolist() if "expected_answer" in df_queries.columns else [""] * len(sorgular)

    repo_linki = input("\nTest edilecek GitHub Repo Linkini girin (Yerel için boş bırakın): ").strip()
    
    if repo_linki:
        klasor = github_reposunu_indir(repo_linki)
        if not klasor:
            return
    else:
        varsayilan = str(Path("./PayApp").resolve()) if Path("./PayApp").exists() else "./test_project"
        klasor = input(f"Yerel kod tabanı klasörü (varsayılan: {varsayilan}): ").strip() or varsayilan
        
    koleksiyon = input(f"Koleksiyon adı (varsayılan: multi_model_test): ").strip() or "multi_model_test"

    print(f"\n{Fore.CYAN}--- Kod Tabanı İndeksleniyor (Tüm modeller bu indeksi kullanacak) ---{Style.RESET_ALL}")
    belgeler = load_code_files(klasor)
    p_retriever, _, _ = create_parent_document_retriever(belgeler, koleksiyon)

    all_results = []
    os.environ["PROVIDER"] = "ollama"

    for model_name in valid_models:
        print(f"\n{Fore.YELLOW}" + "="*70)
        print(f" 🚀 TEST BAŞLIYOR: {model_name} (Hakem: {judge_env})")
        print("="*70 + f"{Style.RESET_ALL}")

        os.environ["OLLAMA_MODEL"] = model_name
        rag_chain = build_rag_chain(p_retriever)
        vanilla_llm = get_llm(verbose=False)

        satirlar = []
        for sorgu, beklenen in tqdm(zip(sorgular, beklenen_cevaplar), total=len(sorgular), desc=f"{model_name} Test Ediliyor"):
            filter_kw = {"auth": "auth", "login": "auth", "url": "url", "routing": "url", "view": "view", "api": "api"}
            meta_filter = next(({'file_name': {'$contains': v}} for k, v in filter_kw.items() if k in sorgu.lower()), None)
            
            rag_res = generate_rag_answer(rag_chain, sorgu, meta_filter)
            van_res = generate_vanilla_answer(vanilla_llm, sorgu)

            satirlar.append({
                "model": model_name,
                "judge_model": judge_env, # Hakemi de CSV'ye yazıyoruz
                "query": sorgu,
                "expected_answer": beklenen,
                "rag_answer": rag_res["answer"],
                "vanilla_answer": van_res["answer"],
                "rag_latency_s": round(rag_res["latency_s"], 3),
                "vanilla_latency_s": round(van_res["latency_s"], 3),
                "retrieved_contexts": json.dumps([doc.page_content for doc in rag_res["source_chunks"]], ensure_ascii=False),
            })

        df_model = pd.DataFrame(satirlar)

        if any(b.strip() for b in beklenen_cevaplar):
            print(f"[{model_name}] Metrikler hesaplanıyor (RAGAS & ROUGE)...")
            ragas_df = evaluate_with_ragas(df_model)
            if ragas_df is not None:
                for col in [c for c in ragas_df.columns if c.startswith("ragas_")]:
                    df_model[col] = ragas_df[col].values
            df_model = evaluate_rouge_both(df_model)

        # ── VERİ İZOLASYONU (ÜZERİNE YAZMAYI ENGELLER) ──
        safe_model_name = model_name.replace(":", "_")
        bireysel_dosya = f"results_gen_{safe_model_name}_judge_{safe_judge_name}.csv"
        df_model.to_csv(bireysel_dosya, index=False, encoding="utf-8")
        all_results.append(df_model)
        
        print(f"{Fore.GREEN}✓ {model_name} tamamlandı. Sonuçlar '{bireysel_dosya}' dosyasına kaydedildi.{Style.RESET_ALL}")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        karsilastirma_dosyasi = f"results_comparison_judge_{safe_judge_name}.csv"
        combined.to_csv(karsilastirma_dosyasi, index=False, encoding="utf-8")
        
        # generate_report.py'ye hangi dosyayı okuyacağını söylüyoruz
        os.environ["LATEST_COMPARISON_CSV"] = karsilastirma_dosyasi
        
        print(f"\n{Fore.GREEN}🎉 TÜM MODEL TESTLERİ TAMAMLANDI!")
        print(f"Karşılaştırma sonuçları '{karsilastirma_dosyasi}' dosyasına kaydedildi.{Style.RESET_ALL}")
        
        try:
            generate_reports()
            print(f"{Fore.CYAN}✓ Rapor (rapor_judge_{safe_judge_name}.html) başarıyla oluşturuldu.{Style.RESET_ALL}")
        except Exception as e:
            logger.warning(f"Rapor oluşturulamadı: {e}")

if __name__ == "__main__":
    main()
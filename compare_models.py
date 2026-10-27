#!/usr/bin/env python3
"""
================================================================================
compare_models.py (Modüler Versiyon - GitHub & Veri İzolasyon Destekli)
================================================================================
Ollama üzerindeki farklı modelleri test eder ve sonuçların hiçbir hakem testinde
ezilmemesi için dosyaları eşsiz isimlerle kaydeder.
================================================================================
"""

try:
    import torch  # noqa: F401  (torch'u transformers'tan önce yükle — Kaggle torch 2.10 fix)
except Exception:
    pass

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
from core.document_loader import load_code_files, corpus_manifest
from core.retriever import create_parent_document_retriever
from core.queryset import resolve_queryset
from generation.chains import build_rag_chain, format_docs_list
from generation.generator import generate_rag_answer, generate_vanilla_answer
from evaluation.refusal import is_noncommittal
from core.provenance import ollama_digests, truncation_flag, enforce_lock
from config.settings import OLLAMA_NUM_CTX
from reporting.generate_report import generate_reports
# NOT: evaluation.ragas_eval / rouge_eval yalnızca --eval ragas|both iken import
# edilir (üretim, ragas kütüphanesinin sağlıklı kurulmasına bağlı olmasın).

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

def github_reposunu_indir(repo_url, hedef_klasor=None):
    # Colab: /content, Kaggle: /kaggle/working, yerel: cwd — ortama göre seç
    if hedef_klasor is None:
        base = next((b for b in ("/kaggle/working", "/content") if os.path.isdir(b)), os.getcwd())
        hedef_klasor = os.path.join(base, "_external_repo")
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
    parser.add_argument("--codebase", help="Yerel kod tabanı klasörü (verilirse repo/klasör sorusu sorulmaz)")
    parser.add_argument("--queryset", help="Soru seti CSV yolu (verilirse sorulmaz; varsayılan: queries/<klasör_adı>.csv)")
    parser.add_argument("--collection", help="Chroma koleksiyon adı (varsayılan: multi_model_test)")
    parser.add_argument("--subdirs", help="Virgülle ayrılmış alt dizinler (ör. pkg/scheduler,pkg/controller)")
    parser.add_argument("--eval", choices=["none", "ragas", "judge", "both"], default="none",
                        help="Üretimden sonra jüri: none = sadece cevap üret (self-preference için önerilen; "
                             "sonra 'python run_ragas_eval.py --judges ...' ile çoklu hakemle puanla)")
    parser.add_argument("--judge", help="--eval != none iken hakem modeli (varsayılan: RAGAS_JUDGE_MODEL env)")
    parser.add_argument("--project", help="Ön-kayıt kilidindeki korpus anahtarı (payapp | kubernetes | urllib3). "
                             "Verilirse model digest'leri, korpus içerik özeti, prompt'lar ve yapılandırma "
                             "preregistration/lock.json ile denetlenir; uyuşmazlıkta koşu DURUR.")
    parser.add_argument("--limit", type=int, default=0, help="Yalnız ilk N soru (smoke test)")
    parser.add_argument("--outdir", default=".", help="Çıktı dizini (smoke test için ayrı tutmak üzere)")
    args = parser.parse_args()

    print(f"\n{Fore.CYAN}╔══════════════════════════════════════════════════════════════╗")
    print("║      ÇOKLU MODEL KARŞILAŞTIRMA VE TEST ARACI (OLLAMA)        ║")
    print(f"╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}\n")

    installed = get_installed_ollama_models()
    print(f"📋 Sistemde Kurulu Modeller: {Fore.GREEN}{', '.join(installed)}{Style.RESET_ALL}")

    # Hakem kim? (Sadece --eval != none iken kullanılır)
    judge_env = (args.judge or os.environ.get("RAGAS_JUDGE_MODEL", "qwen2.5-coder:7b")).strip()
    safe_judge_name = judge_env.replace(":", "_")
    if args.eval == "none":
        print(f"🧪 Mod: SADECE ÜRETİM (jüri ayrı aşamada — run_ragas_eval.py)")
    else:
        print(f"⚖️ Aktif Jüri (Hakem): {Fore.MAGENTA}{judge_env.upper()}{Style.RESET_ALL} | eval={args.eval}")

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

    # ── 1. Kod tabanı seçimi ──
    if args.codebase:
        klasor = args.codebase
        print(f"📂 Kod tabanı (argüman): {klasor}")
    else:
        repo_linki = input("\nTest edilecek GitHub Repo Linkini girin (Yerel için boş bırakın): ").strip()
        if repo_linki:
            klasor = github_reposunu_indir(repo_linki)
            if not klasor:
                return
        else:
            varsayilan = str(Path("./PayApp").resolve()) if Path("./PayApp").exists() else "./test_project"
            klasor = input(f"Yerel kod tabanı klasörü (varsayılan: {varsayilan}): ").strip() or varsayilan

    # ── 2. Soru seti (projeye göre otomatik: queries/<klasör_adı>.csv) ──
    qs_default = resolve_queryset(klasor) or "queries/payapp.csv"
    if args.queryset:
        csv_yolu = args.queryset
    else:
        csv_yolu = input(f"\nTest soruları içeren CSV (varsayılan: {qs_default}): ").strip().strip('"') or str(qs_default)
    if not Path(csv_yolu).exists():
        print(f"{Fore.RED}HATA: {csv_yolu} bulunamadı! Çoklu model testi için CSV şarttır.{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}İpucu: 'python build_queryset.py {klasor}' ile envanter + boş şablon oluşturabilirsin.{Style.RESET_ALL}")
        return
    print(f"📝 Soru seti: {csv_yolu}")

    df_queries = pd.read_csv(csv_yolu)
    if args.limit:
        df_queries = df_queries.head(args.limit)
    sorgular = df_queries["query"].astype(str).tolist()
    beklenen_cevaplar = df_queries["expected_answer"].astype(str).tolist() if "expected_answer" in df_queries.columns else [""] * len(sorgular)

    koleksiyon = args.collection or (input(f"Koleksiyon adı (varsayılan: multi_model_test): ").strip() or "multi_model_test")

    subdirs = [s.strip() for s in args.subdirs.split(",") if s.strip()] if args.subdirs else None

    print(f"\n{Fore.CYAN}--- Kod Tabanı İndeksleniyor (Tüm modeller bu indeksi kullanacak) ---{Style.RESET_ALL}")
    belgeler = load_code_files(klasor, subdirs=subdirs)

    # Korpus kapsamını sonuçların yanına yaz — bu kayıt olmadığı için eski
    # Kubernetes koşusu üzerinde sonradan Recall@k ölçümü yapılamadı.
    # Dosya adı proje adını içerir: projeler aynı dizinde art arda koşulunca
    # önceki manifest ezilmesin.
    manifest = corpus_manifest(belgeler, klasor, subdirs)
    # Üretici modellerin TAM Ollama digest'leri: aynı etiket (ör. llama3:latest)
    # zamanla farklı ağırlıklara işaret edebilir.
    manifest["models"] = ollama_digests(valid_models)
    manifest["num_ctx"] = OLLAMA_NUM_CTX
    if args.project:
        enforce_lock(models=valid_models, manifest=manifest, project=args.project)
    os.makedirs(args.outdir, exist_ok=True)
    manifest_dosyasi = os.path.join(args.outdir, f"corpus_manifest_{Path(klasor).resolve().name.lower()}.json")
    with open(manifest_dosyasi, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print(f"{Fore.GREEN}✓ Korpus manifesti → {manifest_dosyasi} "
          f"({manifest['n_files']} dosya){Style.RESET_ALL}")

    # Proje değişiminde eski vektörlerin karışmaması için indeksi sıfırdan kur
    p_retriever, _, _ = create_parent_document_retriever(belgeler, koleksiyon, force_rebuild=True)

    all_results = []
    # Bu script sadece Ollama modellerini karşılaştırır. config.PROVIDER zaten
    # varsayılan olarak "ollama"; farklıysa ortamda PROVIDER=ollama ayarlayın.
    os.environ.setdefault("PROVIDER", "ollama")

    for model_name in valid_models:
        # NOT: --eval none iken hiçbir hakem kullanılmaz; yanıltıcı olmaması için
        # "(Jüri: ...)" etiketi yalnızca gerçekten puanlama yapılacaksa yazılır.
        juri_etiketi = f" (Jüri: {judge_env})" if args.eval != "none" else ""
        print(f"\n{Fore.YELLOW}" + "="*70)
        print(f" 🚀 TEST BAŞLIYOR: {model_name}{juri_etiketi}")
        print("="*70 + f"{Style.RESET_ALL}")

        os.environ["OLLAMA_MODEL"] = model_name
        rag_chain = build_rag_chain(p_retriever)
        vanilla_llm = get_llm(verbose=False)

        satirlar = []
        for sorgu, beklenen in tqdm(zip(sorgular, beklenen_cevaplar), total=len(sorgular), desc=f"{model_name} Test Ediliyor"):
            # Her sorgu tüm korpüs üzerinde salt anlamsal retrieval ile çalışır
            # (adil karşılaştırma; indeks tüm modeller için ortak).
            rag_res = generate_rag_answer(rag_chain, sorgu, None)
            van_res = generate_vanilla_answer(vanilla_llm, sorgu)

            satirlar.append({
                "model": model_name,
                "query": sorgu,
                "expected_answer": beklenen,
                "rag_answer": rag_res["answer"],
                "vanilla_answer": van_res["answer"],
                "rag_latency_s": round(rag_res["latency_s"], 3),
                "vanilla_latency_s": round(van_res["latency_s"], 3),
                "retrieved_contexts": json.dumps(format_docs_list(rag_res["source_chunks"]), ensure_ascii=False),
                # Ret bayrağı (PREREGISTRATION.md §6): birincil tablodaki ret-hariç
                # fark ve ret oranı bundan hesaplanır.
                "rag_noncommittal": is_noncommittal(rag_res["answer"]),
                "vanilla_noncommittal": is_noncommittal(van_res["answer"]),
                # Kırpma denetimi (PREREGISTRATION.md §4)
                "num_ctx": OLLAMA_NUM_CTX,
                "rag_prompt_eval_count": rag_res.get("prompt_eval_count"),
                "vanilla_prompt_eval_count": van_res.get("prompt_eval_count"),
                "rag_prompt_chars": rag_res.get("prompt_chars"),
                "vanilla_prompt_chars": van_res.get("prompt_chars"),
                "rag_truncation": truncation_flag(rag_res.get("prompt_eval_count"),
                                                  rag_res.get("prompt_chars"), OLLAMA_NUM_CTX),
                "vanilla_truncation": truncation_flag(van_res.get("prompt_eval_count"),
                                                      van_res.get("prompt_chars"), OLLAMA_NUM_CTX),
                "model_digest": manifest["models"].get(model_name),
            })

        df_model = pd.DataFrame(satirlar)
        for kosul in ("rag", "vanilla"):
            kotu = df_model[df_model[f"{kosul}_truncation"].isin(["at_limit", "suspect_truncated"])]
            if len(kotu):
                logger.warning(
                    f"[{model_name}] {kosul}: {len(kotu)}/{len(df_model)} çağrıda prompt bağlam penceresine "
                    f"ulaştı veya kırpılmış görünüyor (num_ctx={OLLAMA_NUM_CTX}; prompt_eval_count >= num_ctx "
                    f"ya da gönderilen metnin altında). Bu satırların bağlamı eksik olabilir.")
            bilinmeyen = int((df_model[f"{kosul}_truncation"] == "unknown").sum())
            if bilinmeyen:
                logger.warning(f"[{model_name}] {kosul}: {bilinmeyen} çağrıda prompt_eval_count dönmedi "
                               f"(Ollama dışı sağlayıcı veya hata).")

        if args.eval in ("ragas", "both") and any(str(b).strip() for b in beklenen_cevaplar):
            from evaluation.ragas_eval import evaluate_with_ragas
            from evaluation.rouge_eval import evaluate_rouge_both
            print(f"[{model_name}] RAGAS & ROUGE (hakem: {judge_env})...")
            os.environ["RAGAS_JUDGE_MODEL"] = judge_env
            ragas_df = evaluate_with_ragas(df_model)
            for col in [c for c in ragas_df.columns if c.startswith("ragas_")]:
                df_model[col] = ragas_df[col].values
            df_model = evaluate_rouge_both(df_model)
        if args.eval in ("judge", "both") and any(str(b).strip() for b in beklenen_cevaplar):
            from evaluation.judge_eval import judge_answers
            print(f"[{model_name}] LLM-as-judge mutlak puan (hakem: {judge_env})...")
            df_model = judge_answers(df_model, judge_env)

        if args.eval != "none":
            df_model["judge_model"] = judge_env

        # ── VERİ İZOLASYONU (ÜZERİNE YAZMAYI ENGELLER) ──
        safe_model_name = model_name.replace(":", "_")
        suffix = "" if args.eval == "none" else f"_judge_{safe_judge_name}"
        bireysel_dosya = os.path.join(args.outdir, f"results_gen_{safe_model_name}{suffix}.csv")
        df_model.to_csv(bireysel_dosya, index=False, encoding="utf-8")
        all_results.append(df_model)

        print(f"{Fore.GREEN}✓ {model_name} tamamlandı → '{bireysel_dosya}'{Style.RESET_ALL}")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        if args.eval == "none":
            karsilastirma_dosyasi = os.path.join(args.outdir, "results_generations.csv")
        else:
            karsilastirma_dosyasi = os.path.join(args.outdir, f"results_comparison_judge_{safe_judge_name}.csv")
        combined.to_csv(karsilastirma_dosyasi, index=False, encoding="utf-8")
        os.environ["LATEST_COMPARISON_CSV"] = karsilastirma_dosyasi

        print(f"\n{Fore.GREEN}🎉 TÜM MODEL ÜRETİMLERİ TAMAMLANDI!")
        print(f"Birleşik dosya: '{karsilastirma_dosyasi}'{Style.RESET_ALL}")

        if args.eval == "none":
            print(f"\n{Fore.YELLOW}Sonraki adım (self-preference testi):{Style.RESET_ALL}")
            print(f"  python run_ragas_eval.py --input {karsilastirma_dosyasi} \\")
            print(f"      --judges {' '.join(valid_models)} --metrics both --analyze")
        else:
            try:
                generate_reports()
                print(f"{Fore.CYAN}✓ Rapor oluşturuldu.{Style.RESET_ALL}")
            except Exception as e:
                logger.warning(f"Rapor oluşturulamadı: {e}")

if __name__ == "__main__":
    main()
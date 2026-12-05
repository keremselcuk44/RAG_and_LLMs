# Ön-kayıt — RAG vs Vanilla tam koşusu (3 proje × 3 model × 2 koşul)

**Dondurulma tarihi:** 2026-10-27
**Bağlayıcı sürüm:** bu dosyayı ilk kez içeren commit (SHA'sı `ROOT_CAUSE_REPORT.md` §13'te).
Bu commit'ten sonra yapılandırma, prompt'lar, altın etiketler, metrik tanımları ve ret
kuralı **değişmez**. Makine-denetlenebilir karşılığı: `preregistration/lock.json`.

**Kararların kanıtı:** `ROOT_CAUSE_REPORT.md` §12 (kombine doğrulama, 2026-10-26/27).

---

## 1. Korpuslar

| proje | kaynak | commit | kapsam | dosya | içerik özeti (sha256) |
|---|---|---|---|---|---|
| PayApp | yerel depo `main` → Kaggle'a zip dataset | `4acb12b58e1c2061494fc0c1508bbe7058bba16e` | depo kökü | 87 | `3a68799dc56fa4941113e997c1673b299e2ec2e2f2594f3866d02def983d9e99` |
| Kubernetes | github.com/kubernetes/kubernetes, tag `v1.32.0` | `70d3cc986aa8221cd1dfb1121852688902d3bf53` | sparse: `pkg/apis/flowcontrol`, `pkg/registry/flowcontrol`, `staging/src/k8s.io/api/flowcontrol`, `staging/src/k8s.io/apiserver/pkg/apis/flowcontrol`, `staging/src/k8s.io/apiserver/pkg/util/flowcontrol` | 87 | `c7dca89edf0815fd03fdd830acab2a3b0be7aa3c4703df113ed02c6f127285af` |
| urllib3 | github.com/urllib3/urllib3, tag `2.8.0` *(Amendment 1)* | `b1d30ab61fe0db8f11092805e8c5ac43e091064a` | `src/` | 34 | `4da97643370cd1a6aaedadef9d062e6a908f5e3c97724fa7d9a5a4be8ec9e504` |

* **İçerik özeti** = yükleyicinin (`core.document_loader.load_code_files`) döndürdüğü
  (göreli yol, metin) çiftlerinin sha256'sı; satır sonlarından bağımsız. `.git`'i olmayan
  kopyada (Kaggle'daki PayApp zip'i) korpus kimliğini bu belirler.
* Dosya filtreleri: `config/settings.py` — `SUPPORTED_EXTENSIONS`, `IGNORED_DIRS`,
  `EXCLUDED_FILENAME_PATTERNS`, `EXCLUDED_FILENAME_PREFIXES` ve MAUI şablon iskeleti
  dışlaması `IGNORED_PATH_PREFIXES = ["Platforms/", "Properties/"]`.
* Soru setleri: `queries/payapp.csv` (20), `queries/kubernetes.csv` (24), `queries/urllib3.csv` (12).
  Referanslar yayınlanan koşununkilerle birebir aynı.
* Ayrıntılı manifestler: `manifests/corpus_manifest_<proje>.json`.

## 2. Modeller

| model | rol | Ollama digest (tam) |
|---|---|---|
| `qwen2.5-coder:7b` | üretici + hakem | `dae161e27b0e90dd1856c8bb3209201fd6736d8eb66298e75ed87571486f4364` |
| `llama3:latest` | üretici + hakem | `365c0bd3c000a25d28ddbf732fe1c6add414de7275464c4e4d1c3b5fcb5d8ad1` |
| `deepseek-coder:6.7b` | üretici + hakem | `ce298d984115b93bb1b191b47fee6b39e4e9fbd5f18e651c02f9fa74e0edcd13` |

* Üretim: `temperature = 0.1`. Hakem (rubrik + RAGAS): `temperature = 0.0`.
* **`num_ctx = 8192`** her Ollama çağrısında açıkça verilir (`OLLAMA_NUM_CTX`). Gerekçe:
  Ollama'nın varsayılanı sürüme bağlı (yerelde 4096) ve aşan prompt'u **baştan** kırpar
  (rapor §12.1). Ölçülen en büyük RAG prompt'u 2281 token.
* `llama3:latest` hareketli bir etikettir; Kaggle'da çekilen digest yukarıdakinden farklıysa
  koşu **durur** (§4). Bu durumda digest ile çekilir veya sapma §11'e göre belgelenir.

## 3. Retrieval yapılandırması

| ayar | değer |
|---|---|
| embedding | **`all-MiniLM-L6-v2`** (yerel, simetrik — önek yok) |
| child chunk | 300 / 50 |
| parent chunk | 800 / 100 |
| k | 10 |
| yol header'ı (`// file: <yol>` vb.) | açık (`INJECT_PATH_HEADER = true`) |
| bağlam biçimi | her parça `[n] FILE: <yol>` ile etiketli (`generation/chains.format_docs_list`) |
| hibrit BM25 | kapalı |
| MAUI iskelet dışlama | `Platforms/`, `Properties/` |

**Embedding kararı — MiniLM (yayınlanan baz çizgisi).** bge-base-en-v1.5 + asimetrik önek
benimsenmedi, çünkü:
* PayApp'teki recall kazancı altın etiket protokolüne bağlı: bge − MiniLM recall farkı
  protokole göre **−0.100 … +0.200** (rapor §12.3). Önceki "+0.200" bir regex hatasından
  (`X.xaml.cs` → `X.xaml`) geliyordu. Dondurulmuş elle etiketlerle (§7) MiniLM 0.850,
  bge 0.750.
* Kubernetes'te recall eşit (0.833 / 0.833), urllib3'te ikisi de 1.000. Tutarlı tek
  kazanç MRR (+0.031 … +0.042; PayApp'te +0.041).
* Uçtan uca PayApp RAG−vanilla farkı bge ile **+1.00 → +0.30** (aynı dilim, rapor §12.5a).

**bge ablasyonu** tam koşudan **sonra**, yalnız retrieval-only olarak raporlanır:
`run_retrieval_eval.py`, iki kol (`minilm`, `bge`), üç proje, Recall@10 / GoldPrec@10 /
MRR / AllGold@10. Uçtan uca (üretim/jüri) bge koşusu yapılmaz. Önek mekanizması
(`EMBED_PREFIX_REGISTRY`, `PrefixedEmbeddings`) kodda kalır; MiniLM'de devre dışıdır.

## 4. Yeniden-üretilebilirlik denetimleri (koşuyu durdurur)

`core/provenance.py`; `compare_models.py --project <p>` ve `run_ragas_eval.py --project <p>`
ile çalışır, Kaggle notebook'unda hücre 5 ve 7.

1. **Model digest'leri** (`/api/tags`) §2 ile birebir aynı olmalı.
2. **Korpus içerik özeti** §1 ile aynı olmalı; git commit'i biliniyorsa o da.
3. **Prompt'lar**: RAG, vanilla ve jüri rubriği sha256'ları `lock.json` ile aynı olmalı.
4. **Yapılandırma**: §3'teki ayarlar + `TEMPERATURE`, `OLLAMA_NUM_CTX` aynı olmalı.

Herhangi biri tutmazsa koşu `SystemExit` ile durur. `PREREG_LOCK=off` denetimi kapatır;
o koşu **ön-kayıtlı koşu sayılmaz**.

**Kırpma kaydı.** Her RAG ve vanilla çağrısı için CSV'ye `*_prompt_eval_count`,
`*_prompt_chars`, `num_ctx`, `*_truncation` yazılır. `*_truncation`:
* `at_limit` — `prompt_eval_count >= num_ctx`
* `suspect_truncated` — değerlendirilen token sayısı, gönderilen metnin muhafazakâr alt
  tahmininin (karakter / 4.5) %60'ından az. **Neden ikinci kural:** Ollama kırptığında
  `prompt_eval_count` `num_ctx`'e ulaşmaz, yaklaşık yarısına iner (4096 pencerede
  5841 → 2050; rapor §12.1). Yalnız `>= num_ctx` denetimi gerçek kırpmayı kaçırır.

Kırpma işaretli satırlar raporlanır; analizden **çıkarılmaz** (sayıları ayrıca verilir).

## 5. Prompt'lar (son hâl)

**RAG** — yayınlanan prompt'la **birebir aynı**:

```text
You are a senior technical documentation expert analyzing source code.

INSTRUCTIONS:
- Answer the user's question ONLY using the provided code snippets as context.
- If the answer cannot be found in the provided context, say exactly: "I cannot find this information in the provided codebase."
- Do not add any information outside of the provided context.
- Keep your answer CONCISE. Maximum 3-4 sentences.
- Always mention the relevant file names if they are visible in the context.
- Do not use unnecessary introductory or concluding sentences.

RECEIVED CODE CONTEXT:
{context}
─────────────────────────────────────────────────────
QUESTION: {question}
ANSWER:
```

**Vanilla** — yayınlanan prompt'tan tek fark uzunluk bütçesi (RAG ile eşitlendi; rapor §6.3).
Reddetme yasağı **geri alındı**: aynı 15 soruda deepseek reddi yayınlanan prompt ile 8/15,
yasaklı prompt ile 11/15, "no access" maddesi çıkarılınca 9/15 (rapor §12.6).

```diff
 You are a senior software engineering expert.

 Answer the following question based on your general knowledge as accurately as possible.
 Use a professional, documentation-style tone.
-Keep your answer concise and direct.
+Keep your answer CONCISE. Maximum 3-4 sentences.
+Do not use unnecessary introductory or concluding sentences.

 QUESTION: {question}
 ANSWER:
```

**Jüri rubriği** — `evaluation/judge_eval.py:RUBRIC`, yayınlanan hâliyle aynı (1–5; "cannot
find" türü cevap = 1).

## 6. Birincil metrikler

**(a) Rubrikli jüri farkı** — `reporting/primary_table.py`, her proje için ayrı:

| sütun | tanım |
|---|---|
| `RAG`, `vanilla` | ortalama jüri puanı (1–5) |
| `fark_ham` | RAG − vanilla, tüm satırlar |
| `fark_ret_haric` | RAG − vanilla, **vanilla cevabı ret olan satırlar eşli çıkarılarak** |
| `ret_orani_rag`, `ret_orani_vanilla` | ret oranı, model × koşul |

Tablolar iki düzeyde üretilir: üretici model × hakem ve üretici model (üç hakemin
ortalaması). Proje düzeyi özet = üç modelin ortalaması, her iki fark için.

**Ret tanımı:** `evaluation/refusal.is_noncommittal` (dondurulmuş regex). Üretim CSV'sinde
`rag_noncommittal` / `vanilla_noncommittal` olarak her cevap için yazılır.

**deepseek ret kuralı.** deepseek-coder:6.7b üçüncü üretici olarak **kalır**. Vanilla
reddi model davranışıdır ve prompt ile çözülmedi (rapor §12.6). Bu nedenle:
1. Her model için **ham fark ve ret-hariç fark birlikte** raporlanır, ret oranlarıyla.
2. RAG'ın faydası hakkındaki ana iddia, **ret-hariç fark** üzerinden kurulur; ham fark
   yanında verilir. Bu kural tüm modellere aynı uygulanır (qwen/llama3'te ret ≈ 0 olduğu
   için iki fark çakışır).
3. Yalnız **vanilla** retleri çıkarılır. RAG'ın "I cannot find…" cevabı prompt'un talimat
   ettiği meşru bir sonuçtur ve sistemin başarısızlığı sayılır; çıkarılmaz, oranı raporlanır.
4. Ret-hariç n'si 5'in altına düşen hücreler "yetersiz n" diye işaretlenir, yorumlanmaz.

**(b) Retrieval** — `evaluation/retrieval_metrics.py`, yalnız §7'deki dondurulmuş
etiketlerden: **Recall@10** ve **MRR** birincil.

## 7. Altın etiketler (dondurulmuş)

| dosya | soru | kaynak |
|---|---|---|
| `gold/payapp.json` | 20 | elle etiketlenmiş (rapor §8, §9, §12.3 "elle etiket"); `.xaml.cs` adları doğru |
| `gold/kubernetes.json` | 24 | anahtar tanımlayıcının tanımlandığı dosya(lar), v1.32.0'da grep, `_test.go` hariç; çok sürümlü tanımlarda hepsi kabul |
| `gold/urllib3.json` | 12 | Q1–11 `src/urllib3/util/retry.py`; Q12 `connectionpool.py` + `retry.py` (rapor §8.2); yolların hepsi 2.8.0 korpusunda var (Amendment 1) |

Eşleme: soru metniyle; yol eşleşmesi tam göreli yol. Recall = herhangi bir altın dosya
top-k'da. **Referans metninden regex ile etiket türetmek (eski `gold.py`) emekliye
ayrılmıştır** ve hiçbir metrikte kullanılmaz.

## 8. İkincil metrikler

* **GoldPrec@10, AllGold@10** (retrieval).
* **RAGAS** `faithfulness`, `answer_relevancy`, `context_precision` — her hakem için ayrı.
  * `faithfulness`: cevap esaslıyken (ret değil, ≥ 80 karakter) tam 0.0 olan değerler
    hakem ayrıştırma hatası sayılıp **NaN** yapılır; ham değer `ragas_faithfulness_raw`,
    işaret `ragas_faithfulness_suspect` sütunlarında korunur. NaN sayısı raporlanır.
  * `context_precision`: **hakem başına değer + aralık** ve üç hakem ortalaması birlikte
    raporlanır; tek başına sunulmaz (hakemler 2.1–4.9 kat farklı; rapor §12.8).
    Proje başına bir kez hesaplanır (üreticiden bağımsız).
* **ROUGE-L F1** (RAG ve vanilla) — uzunluk konfaundu nedeniyle ikincil.
* Hakem-kayırma analizi (`analyze_bias.py`) — ikincil.

## 9. Hakem seti

Üç hakem: `qwen2.5-coder:7b`, `llama3:latest`, `deepseek-coder:6.7b` (hem rubrik hem RAGAS).
Her hakem tüm cevapları körleme puanlar (hangi modelin ürettiği ve diğer koşulun cevabı
gösterilmez). Birincil tablo hakem başına ve hakemler ortalaması olarak verilir.

## 10. Aşamalı koşu planı

`kaggle/rag_full_run.ipynb`. ROOT_CAUSE_REPORT §11.1'deki sıra korunur ama **aşamalar
sonuca bağlı olarak atlanmaz**; yalnız teknik hata (kilit uyuşmazlığı, smoke test
başarısızlığı, çökme) durdurur.

| aşama | notebook hücresi | iş |
|---|---|---|
| 0 | 5 | kilit denetimi (modeller, korpuslar, prompt'lar, yapılandırma) |
| 0' | 7 | **smoke test**: 5 satır üretim + 5 satır jüri/RAGAS; `prompt_eval_count`, kırpma, digest, `ragas_faithfulness_raw/_suspect`, NaN ≤ 2/5, ara kayıt dosyası, birincil tablo |
| A | 8 | üretim, 3 proje × 3 model × {RAG, vanilla} |
| B | 9 | retrieval metrikleri (§6b, §7) |
| C | 10 | rubrikli jüri, 3 hakem → birincil tablo |
| D/E | 11 | RAGAS + ROUGE-L, 3 hakem |
| ablasyon | 12 | bge-base + önek, retrieval-only (§3) |

Jüri ve RAGAS **her 5 soruda bir** diske ara kayıt yazar (`*.partial.csv`); kesintide aynı
hücre kaldığı yerden devam eder.

## 11. Sapmalar

Bu belgeden her sapma (ör. bir modelin digest'inin değişmesi, bir aşamanın teknik
nedenle tekrarlanması) tarih, neden ve etkisiyle `ROOT_CAUSE_REPORT.md`'ye yazılır.
`PREREG_LOCK=off` ile yapılan koşular ön-kayıtlı sonuç olarak sunulmaz.

## 12. Bilinen sınırlamalar (önceden beyan)

* Soru setleri projeler arasında tür olarak farklı (PayApp konumsal/mimari, diğerleri API
  semantiği; rapor §5.3) — projeler arası mutlak karşılaştırma yapılmaz.
* n küçük (20 / 24 / 12 soru); soru bazındaki farklar yorumlanmaz.
* Hakemler yerel 7B modeller ve üreticilerle aynı; hakem-kayırma ikincil analizde raporlanır.
* deepseek-coder vanilla reddi çözülmedi; §6'daki kuralla ele alınır.
* Tek örnekleme (temperature 0.1); tekrar ölçümü yok.

---

## Amendment 1 — urllib3 korpusu 2.8.0'a sabitlendi (2026-10-27)

**Durum:** Tam koşu başlamadı; hiçbir tam-koşu sonucu görülmedi. Değişiklik, sonuçtan
bağımsız bir **korpus–referans denetiminde** bulunan uyuşmazlığa dayanıyor.

**Bulgu.** İlk ön-kayıt urllib3'ü `8883fd9`'a (2026-10-23, 2.8.0 sonrası `main`) sabitlemişti.
Bu commit, yayınlanan koşudan **sonra** gelir ve `Retry.get_backoff_time()` formülünü
değiştirir:

| | `src/urllib3/util/retry.py` |
|---|---|
| 2.8.0 (`b1d30ab`) | `backoff_value = self.backoff_factor * (2 ** (consecutive_errors_len - 1))` |
| `8883fd9` | `backoff_value = math.ldexp(self.backoff_factor, consecutive_errors_len - 1)` |

`queries/urllib3.csv` 3. sorusunun referansı ("What formula does Retry.get_backoff_time()
use…") 2.8.0 formülünü harfiyen yazıyor; 4. soru aynı fonksiyonun erken dönüş koşulunu
soruyor. `8883fd9` korpusuyla RAG, referansın tarif etmediği bir kodu getirir.

Yayınlanan koşunun 30 benzersiz `retrieved_context`'inin pinlenmiş korpusta birebir bulunma
sayısı da aynı yönde: denetimde 8883fd9'da 25/30, 2.8.0'da 29/30 ölçüldü; bağlamın ilk 150
karakteriyle yapılan ikinci bir eşleştirme 8883fd9'da 29/30, 2.8.0'da **30/30** verdi.
Yani yayınlanan koşu 2.8.0'a (veya ona çok yakın bir sürüme) karşı koşulmuştu.

**Değişiklik.**
* urllib3: `8883fd9…` → tag **2.8.0**, commit **`b1d30ab61fe0db8f11092805e8c5ac43e091064a`**.
  Dosya kümesi aynı (34 → 34 dosya, ekleme/çıkarma yok; yalnız içerik farklı). Yeni içerik
  özeti `4da97643370cd1a6aaedadef9d062e6a908f5e3c97724fa7d9a5a4be8ec9e504`.
* `gold/urllib3.json`'daki tüm yollar 2.8.0 korpusunda mevcut (değişiklik gerekmedi).
  Referansların dayandığı tanımlar 2.8.0'da doğrulandı: `DEFAULT_BACKOFF_MAX = 120`,
  `DEFAULT_RETRY_AFTER_MAX = 21600`, `consecutive_errors_len <= 1` erken dönüşü,
  `Retry.DEFAULT = Retry(3)` ve `connectionpool.py`'de `retries = Retry.DEFAULT`.
* Güncellenenler: `preregistration/lock.json` (urllib3 girdisi + `amendments`),
  `manifests/corpus_manifest_urllib3.json`, `kaggle/rag_full_run.ipynb` (hücre 0 ve 4).

**Etkilenmeyenler:** PayApp ve Kubernetes korpusları, modeller, prompt'lar, embedding,
altın etiketler, metrik tanımları, ret kuralı.

**Aynı commit'te, ön-kayıtlı analizi değiştirmeyen iki altyapı değişikliği:**
* Notebook'a oturumlar arası devam eklendi: hücre 3b (RESTORE: önceki oturumun
  `results/<proje>/` çıktısını üzerine yazmadan geri yükler), hücre 8'de "üretim zaten
  varsa atla" koruması, hücre 10 ve 11'de `PROJECTS_TO_RUN` parametresi ve sonda
  `results/` zip'i.
* `core/provenance.check_lock(models=[])` artık gerçekten "model denetimi yok" anlamına
  geliyor (önceden boş liste tüm modelleri denetliyordu; sonucu değiştirmez, yalnız
  korpus-only denetimin gereksiz yere Ollama'ya bağlanmasını önler).

---

## Amendment 2 — operasyonel: proje-proje yürütme ve sürüm sabitleme (2026-10-27)

**Durum:** Tam koşu başlamadı; hiçbir tam-koşu sonucu görülmedi. Bu değişiklik **yalnız
yürütmeyi** düzenler; korpuslar, modeller, prompt'lar, embedding, altın etiketler, metrik
tanımları, ret kuralı ve analiz **değişmez**.

**Neden.** Tam koşu tek bir Kaggle oturumuna sığmıyor; projeler ayrı oturumlarda, muhtemelen
farklı haftalarda koşulacak. Bu iki risk getiriyor: (1) bir oturumda yanlış aşamanın/projenin
yeniden koşulup önceki çıktının ezilmesi, (2) oturumlar arasında Ollama veya Python paket
sürümlerinin sessizce değişmesi (Kaggle imajı ve `pip install` "en son" sürümü çeker) ve
projelerin farklı yazılım yığınlarıyla ölçülmesi.

**Proje sırası: urllib3 → PayApp → Kubernetes.** Sıra **maliyete göre** seçildi, sonuca
göre değil: urllib3 en küçük korpus ve soru seti (34 dosya, 12 soru), PayApp orta (87 dosya,
20 soru), Kubernetes en büyük (87 dosya / 4373 child chunk, 24 soru). Böylece olası bir
altyapı sorunu en ucuz projede ortaya çıkar. Hiçbir projenin sonucu bir sonrakinin koşulup
koşulmayacağını veya nasıl koşulacağını belirlemez; üçü de §10'daki aşamaların tamamıyla
koşulur.

**Yürütme kontrolü** (`kaggle/rag_full_run.ipynb`):
* **AYARLAR hücresi** (hücre 0'dan hemen sonra): `PROJECTS_TO_RUN` ve
  `RUN = dict(smoke, gen, retrieval, judge, ragas, ablation)`. Her oturumda yalnız bu hücre
  düzenlenir.
* Hücre 7–12 ilgili `RUN` bayrağı `False` ise "⏭ atlandı" yazıp hiçbir şey yapmaz (hata
  fırlatmaz). Hücre 4 (korpus çekme), 5 (kilit denetimi), 8, 9, 10, 11, 12 yalnız
  `PROJECTS_TO_RUN`'daki projeleri işler. Smoke test `PROJECTS_TO_RUN[0]` üzerinde koşar.
* **Smoke test başarısızsa** hücre `RuntimeError` fırlatır ve "Run all" kuyruğu durur.
  Kilit/sürüm uyuşmazlığında da aynı.
* Hücre 13 her oturumda `results_full_run.zip`'i yazar. Amendment 1'deki RESTORE (3b),
  "üretim varsa atla" koruması ve `.partial.csv`'den devam aynen geçerli.

**Sürüm sabitleme** (`preregistration/lock.json` → `runtime`; kaynak: §12'deki yerel kombine
doğrulama ortamı):

| bileşen | sürüm |
|---|---|
| Ollama | `0.40.11` (`curl -fsSL https://ollama.com/install.sh \| OLLAMA_VERSION=0.40.11 sh`) |
| ragas | 0.4.3 |
| langchain / -core / -classic | 1.3.12 / 1.5.3 / 1.0.8 |
| langchain-community / -text-splitters | 0.4.2 / 1.1.2 |
| langchain-chroma / -huggingface / -ollama / -openai | 1.1.0 / 1.2.2 / 1.1.0 / 1.3.4 |
| chromadb | 1.5.9 |
| sentence-transformers | 5.6.0 |
| rouge-score | 0.1.2 |
| datasets | 5.0.1 |

* Hücre 1 bu paketleri `==` ile kurar, hücre 2 Ollama'yı sabit sürümle kurar.
* Hücre 5'teki kilit denetimi (`core.provenance.check_runtime`) kurulu Ollama ve paket
  sürümlerini bu tabloyla karşılaştırır; uyuşmazlıkta **durur**.
* `torch`, `transformers`, `numpy`, `nltk` Kaggle'ın GPU imajından gelir ve sabitlenmez
  (yerel ortamdaki CPU torch'u GPU ortamına taşınamaz); sürümleri her oturumda kaydedilir.
  `langchain-openai` istenen listede yoktu ama RAGAS'ın import zincirinde olduğu için
  sabitlendi.
* Her oturum `results/<proje>/env.json`'a bir kayıt **ekler** (önceki oturumlar korunur):
  UTC tarih, GPU tipi/belleği/sürücüsü, Ollama sürümü, model digest'leri, Python sürümü,
  `pip freeze` çıktısı, koşulan aşamalar, korpus içerik özeti.

**Bilinen risk:** Bu paket sürümleri Windows / Python 3.13 üzerinde doğrulandı. Kaggle'ın
Python sürümünde bir sabit sürüm kurulamazsa hücre 1 hata verir veya hücre 5 durur; bu
durumda yapılacak değişiklik bu belgeye **Amendment 3** olarak, tam koşu sonucu görülmeden
yazılır.

---

## Amendment 3 — langchain-community 0.4.1 ve proje sırası (2026-10-28)

**Durum:** Tam koşu sonucu görülmedi. Sorun Kaggle'da hücre 1'de (kurulum/import) ortaya çıktı.

**Bulgu.** `ragas 0.4.3`, `langchain_community.chat_models.vertexai` modülünü import ediyor.
Bu modül `langchain-community 0.4.2`'de kaldırılmış, `0.4.1`'de mevcut. Temiz bir ortamda
`ragas==0.4.3` + `langchain-community==0.4.2` → `No module named
'langchain_community.chat_models.vertexai'`. Amendment 2'deki sürümler yerel Windows
ortamından alınmıştı; o ortam eski bir kurulumdan kalan dosyalar nedeniyle bu uyumsuzluğu
büyük olasılıkla gizledi.

**Değişiklik.** `langchain-community`: `0.4.2` → **`0.4.1`** (`preregistration/lock.json` →
`runtime.pip`, `kaggle/rag_full_run.ipynb` hücre 1). Amendment 2 tablosundaki diğer tüm
sürümler aynı kalır.

**Doğrulama — yeni ve boş bir venv'de** (Python 3.13, yalnız `lock.json`'daki pip sürümleri +
torch CPU `2.14.1+cpu` + sabitlenmemiş yardımcılar `nltk colorama python-dotenv tabulate tqdm`):
* `pip check`: **No broken requirements found.** (`preregistration/amendment3_pip_check.txt`;
  tam paket listesi `amendment3_pip_freeze.txt`)
* Import'ların hepsi başarılı (`amendment3_imports.txt`): `ragas`, `ragas.evaluate`,
  `ragas.RunConfig`, `ragas.dataset_schema.EvaluationDataset`, `ragas.llms.LangchainLLMWrapper`,
  `ragas.embeddings.LangchainEmbeddingsWrapper`, `ragas.metrics` (faithfulness,
  answer_relevancy, context_precision), `langchain_community.embeddings.HuggingFaceEmbeddings`,
  `langchain_classic.retrievers.ParentDocumentRetriever`, `langchain_ollama`,
  `langchain_chroma`; ayrıca deponun `evaluation.ragas_eval`, `core.retriever`,
  `core.llm_factory`, `compare_models`, `run_ragas_eval` modülleri. `ragas_eval`'in import
  telafisi hiçbir `langchain_community` modülünü taklit etmek (stub) zorunda kalmadı.
* `compare_models.py --project urllib3 --limit 1 --eval none` (qwen2.5-coder:7b): çalıştı;
  ön-kayıt kilidi uyumlu, `rag/vanilla_prompt_eval_count` = 1231 / 102, `num_ctx` 8192,
  kırpma yok.
* `run_ragas_eval.py --metrics both --limit 1 --project urllib3` (qwen hakemi): çalıştı;
  jüri puanı, ROUGE-L, `ragas_faithfulness`, `ragas_faithfulness_raw`,
  `ragas_faithfulness_suspect`, `ragas_answer_relevancy`, `ragas_context_precision`,
  `.partial.csv` ve birincil tablo üretildi.

Bu tek satırlık koşular yalnız kurulum doğrulamasıdır; çıktıları hiçbir analizde kullanılmaz.

**Proje sırası değişti: urllib3 → Kubernetes → PayApp** (Amendment 2'de urllib3 → PayApp →
Kubernetes). Değişiklik **hiçbir sonuç görülmeden**, yalnız zamanlama nedeniyle yapıldı.
Amendment 2'deki kural aynen geçerli: hiçbir projenin sonucu bir sonrakinin koşulup
koşulmayacağını veya nasıl koşulacağını belirlemez; üçü de §10'daki aşamaların tamamıyla
koşulur.

---

## Amendment 4 — context_precision teknik hatası, eksik değerlerin doldurulması, post hoc ayrıştırma (2026-10-28)

**Durum:** urllib3 tam koşusu tamamlandı ve **sonuçları görüldü**. Kubernetes ve PayApp
koşulmadı. Bu amendment bir **teknik hatayı** düzeltir: düzeltme hatanın kod yapısına
dayanır, ölçülen değerlere değil. Ön-kayıtlı metrikler, istatistikler, prompt'lar, modeller,
korpuslar ve ret kuralı **değişmez**.

### (a) context_precision hatası

**Bulunuşu.** urllib3 koşusunda (`results/urllib3/ragas/results_evaluated.csv`, 108 satır =
12 soru × 3 üretici × 3 hakem) `ragas_context_precision` **27 satırda NaN**. NaN'lar yalnız
**1., 6. ve 11. sorularda** ve üç hakemde de birebir aynı satırlarda. Bunlar
`--checkpoint-every 5` ile kesilen her parçanın **ilk** sorusu. `faithfulness` ve
`answer_relevancy` bu düzeni göstermiyor. Ollama log'unda HTTP hatası yok (1149 isteğin
hepsi 200), yani hata istemci tarafında.

**Kök neden.** `evaluation/ragas_eval.py` context_precision'ı tekilleştirmek için her parçada
aynı hakem nesnesiyle **iki** `ragas.evaluate()` çağrısı yapıyordu: önce faithfulness +
answer_relevancy (tüm satırlar), sonra context_precision (benzersiz sorular). `evaluate()`
her çağrıda `asyncio.run` ile yeni bir event loop açıp kapatıyor. `ChatOllama`'nın
`AsyncClient`'ı (httpx bağlantı havuzu) ise nesneyle birlikte yaşıyor. İkinci çağrıda
havuzda **kapanmış ilk loop'a bağlı** keep-alive bağlantılar kalıyor ve her
kullanım/kapatma denemesi `RuntimeError('Event loop is closed')` veriyor. answer_relevancy
her satır için 3 eşzamanlı istek attığından havuzda 3 bayat bağlantı bulunuyor. ragas'ın
3 yeniden denemesinin (`max_retries=3`) her biri bunlardan birine düşüyor ve ikinci
`evaluate()`'in **ilk işi** (= parçanın ilk benzersiz sorusu) NaN yazılıyor. Sonraki işler
temiz bağlantı açtığı için doğru hesaplanıyor.

Bağlantıların keep-alive süresi (httpx: 5 sn) dolmuşsa havuz hepsini tek seferde atıyor ve
hata görünmüyor. Kaggle'da iki çağrı arası ~3 sn idi. Hata Windows'un Proactor loop'unda
oluşmuyor, Linux'un selector loop'unda oluşuyor. Ön-kayıt öncesi yerel (Windows)
doğrulamada görülmemesinin nedeni bu. Ayrıca smoke testi tek üreticiyle koştuğu için
tekilleştirme yolu (dolayısıyla ikinci `evaluate()`) smoke'ta hiç çalışmıyordu.

Kaggle log'u bununla tutarlı. Parça 1'deki son eşzamanlı answer_relevancy üçlüsü
(412 token, 1.5 / 2.9 / 4.3 sn) 12:33:58–12:34:01'de bitiyor. Hemen ardından yeni prompt
türünün ilk isteği geliyor (1148 token, önbellekte yalnız 24 token; 12:34:04 → 12:34:08,
200). Bu, Q1'in sunucuya ulaşıp yanıtı istemcide okunamayan ilk context_precision isteği
olarak yorumlanıyor. Sonraki istekler 2–3 sn arayla Q2–Q5'in bağlamlarını işliyor.

**Tekrar üretim (Linux, pinli ragas 0.4.3 / langchain-ollama 1.1.0 / ollama 0.6.2 /
httpx 0.28.1 / httpcore 1.0.9 / anyio 4.13.0; Ollama API'sini taklit eden seri,
gecikmeli bir sunucu; keep-alive süresi Kaggle'daki gibi dolmamış).** Deponun kendi
`evaluate_with_ragas`'ı, tek parça, 5 soru × 3 üretici:

| `ragas_eval.py` | context_precision (soru başına) | dolu |
|---|---|---|
| düzeltme öncesi | `[NaN, 1, 1, 1, 1]`; 3× `Event loop is closed`, `Job[0]` NaN | 4/5 soru, 12/15 satır |
| düzeltme sonrası | `[1, 1, 1, 1, 1]`; istemci hatası yok | **5/5 soru, 15/15 satır** |

**Düzeltme.** `evaluate_with_ragas` artık **her `evaluate()` çağrısı için yeni bir hakem
istemcisi** kuruyor (`_common(judge_model)` → `get_judge_llm` → yeni `ChatOllama` / yeni
havuz). Metrik tanımı, prompt'lar, `RunConfig` (timeout 600, max_workers 1, max_retries 3)
ve tekilleştirme aynı kalıyor.

**Gerçek Ollama hakemiyle test yapılmadı.** Yerel makine yalnız CPU'lu olduğu için gerçek
bir 7B hakemle (5 soru × 3 üretici) test burada yapılamadı; başlatılan deneme
tamamlanmadan durduruldu. Gerçek hakemle doğrulama, Kaggle'da sıkılaştırılmış smoke testinde
(aşağıda) yapılır. Bu test tekilleştirme yolunu gerçek qwen hakemiyle çalıştırır ve
context_precision NaN'ı 0 değilse koşuyu durdurur.

**Smoke testi sıkılaştırıldı** (notebook hücre 7):
* Üretilen 5 satır, ikinci bir etiketle (`qwen2.5-coder:7b#smoke-kopya`) çoğaltılıyor. Böylece
  her parçada aynı soru iki kez bulunuyor ve tekilleştirme yolu, yani ikinci `evaluate()`,
  gerçekten çalışıyor (`--checkpoint-every 2` → 3 parça).
* context_precision eşiği **NaN = 0 / 5** (önceden ≥ 4/5 dolu).
* Yeni kontrol: kopya satırlar asıl satırlarla aynı context_precision'ı almalı.

### (b) Eksik değerlerin doldurulması — yalnız NaN hücreler

`run_ragas_eval.py --outdir <proje>/ragas --fill-missing-cp [--project <proje>]`:
* `results_evaluated.csv`'de **yalnız NaN olan** `ragas_context_precision` hücrelerini, aynı
  hakemle ve aynı (düzeltilmiş) kodla yeniden hesaplar. Metrik cevaptan bağımsız olduğu için
  üretim, faithfulness ve answer_relevancy yeniden koşulmaz.
* **Dolu değerlere dokunmaz.** Betik bunu sonda doğrular; dolu bir değer değişmişse dosyayı
  geri alıp durur. Dokunulmamış hâl `results_evaluated.before_fill_cp.csv`'ye yazılır.
* Doldurulan her hücre `cp_filled.csv`'ye kaydedilir (hakem, üretici, soru, eski = NaN,
  yeni değer, UTC zaman). Aynı değerler hakem başına `results_judged_by_*.csv` ve
  `.partial.csv`'ye de işlenir; RAGAS aşaması yeniden çalıştırılırsa bu sayede değerler
  ezilmez.
* Kesilirse aynı komut kalan NaN'larla devam eder. NaN yoksa hiçbir şey yapmaz.
* Notebook: AYARLAR'da `RUN['fill_missing_cp']` bayrağı, RAGAS'tan (hücre 11) sonra
  **hücre 11b**. Hücre `PROJECTS_TO_RUN`'daki projeler için çalışır.

Mantık testi (urllib3 Kaggle çıktısının kopyası, taklit hakem): NaN 27 → 0 / 108, dolu 81
değer ve diğer tüm sütunlar birebir aynı, `cp_filled.csv` 27 satır (hakem başına 9),
ikinci çalıştırma işlem yapmadı.

urllib3 için doldurma bir sonraki Kaggle oturumunda (hücre 3b ile geri yüklenen
`results/urllib3/` üzerinde) yapılır. Kubernetes ve PayApp düzeltilmiş kodla koşulacağı
için orada bu hücrenin hiçbir şey yapmaması beklenir.

### (c) Post hoc analiz — ön-kayıtlı istatistik değişmedi

`analyze_bias.py` ön-kayıtlı `bias(G) = s(G,G) − ort_J s(J,G)`'yi **aynen** raporlamaya devam
ediyor (aynı tanım, aynı tablo). Bunun yanına, açıkça **"POST HOC — Amendment 4, ön-kayıtlı
DEĞİL"** etiketiyle iki yönlü bir ayrıştırma eklendi. Gösterimde s(J,M) hakem J'nin üretici
M'ye verdiği ortalama puan, ḡ tüm hücrelerin ortalaması:

* hakem cömertliği **L(J) = ort_M s(J,M) − ḡ**
* etkileşim **I(G) = s(G,G) − ort_J s(J,G) − ort_M s(G,M) + ḡ**
* özdeşlik: **bias(G) = L(G) + I(G)**. Betik bunu her satırda denetler.

Jüri puanı yanlılıkları ayrıca **1–5 ölçeğinde** veriliyor (`judge_*_score` zaten 1–5;
`_norm` sütunları ×4). Çıktı: `bias_decomposition_posthoc.csv`.

**Gerekçe.** context_precision cevaptan bağımsız (yalnız soru, bağlam ve referansı kullanır).
Bu yüzden orada s(J,G) üreticiye göre değişmez ve bias(G) saf hakem cömertliğine, L(G)'ye
eşittir. Yani ön-kayıtlı bias(G), kendi-kayırmayı hakemin genel cömertliğinden ayırmıyor.
Yayınlanan üç koşuda context_precision için |I(G)| en fazla **0.003** (PayApp), **0.001**
(Kubernetes) ve **0.027** (urllib3); aynı koşularda bias(G) ise −0.30 ile +0.35 arasında.
Rubrikli jüri puanında (`judge_rag_score`) proje başına en büyük |I(G)| 0.13–0.41 (1–5 ölçeği). Bu analiz bu karşılaştırma görüldükten
sonra tanımlandığı için post hoc'tur; ön-kayıtlı sonuç olarak sunulmaz ve ön-kayıtlı
bias(G)'nin yerine geçmez.

### (d) Raporlanan urllib3 koşusu

İlk urllib3 denemesi **interaktif Kaggle oturumu kapandığı için kayboldu**; hiçbir çıktısı
kalmadı ve hiçbir analizde kullanılmadı. Raporlanan koşu, **2026-10-28 12:08 UTC'de başlayan
arka plan koşusudur**: `results/urllib3/env.json` → `utc: 2026-10-28T12:08:07+00:00`,
2× Tesla T4, Python 3.13.15, Ollama 0.40.11, korpus `b1d30ab` / içerik
`4da97643…e9e504`. Bu dosyada başka oturum kaydı yok.

**Değişen dosyalar:** `evaluation/ragas_eval.py`, `run_ragas_eval.py`, `analyze_bias.py`,
`kaggle/rag_full_run.ipynb` (hücre 0, AYARLAR, 7, yeni 11b), `preregistration/lock.json`
(`amendments`), bu belge.

---

## Amendment 5 — PayApp korpusundan kimlik bilgisi dosyasının çıkarılması (2026-10-30)

**Durum:** Yeni pipeline'da urllib3 ve Kubernetes koşuldu. **PayApp koşulmadı ve yeni
pipeline'da hiçbir PayApp sonucu görülmedi.** İndirilen Kaggle çıktılarında yalnız
`results/urllib3/` ve `results/kubernetes/` var. Değişiklik yalnız korpus tanımını düzeltir;
modeller, prompt'lar, embedding, chunk/retrieval yapılandırması, sorular, altın etiketler,
metrikler ve analiz **değişmez**.

**Bulgu.** §1'deki ve `preregistration/lock.json`'daki PayApp korpusu (87 dosya,
`content_sha256` `3a68799d…d9e99`) ve `manifests/corpus_manifest_payapp.json`, Kaggle'a
yüklenecek arşivden değil, **yerel çalışma klasöründen** (`C:/Users/kerem/Desktop/PayApp`)
okunarak üretilmişti. Bu yüzden korpusta `.gitignore`'daki **`Constants.Secret.cs`** de
vardı; bu dosya bir Firebase Web API anahtarı tutuyor. Kaggle'a yüklenecek korpus ise
`git archive` ile üretilen `payapp_4acb12b.zip`. Git izlenmeyen dosyaları arşive almadığı
için bu dosya zip'te yok. Kilit bu hâliyle Kaggle'daki gerçek korpusu reddederdi: zip 86
dosya içeriyor, kilit 87 bekliyordu.

**Doğrulama** (git çalıştırılmadan; zip RAG ve PayApp dışında geçici bir klasöre açıldı;
pipeline'ın kendi `load_code_files` + `corpus_manifest`'i, yürürlükteki ayarlar):
* Zip: yorumdaki commit `4acb12b58e1c2061494fc0c1508bbe7058bba16e`. Yükleyici **86 dosya**
  okuyor (61 `.cs`, 25 `.xaml`).
* Eski manifestle fark **yalnız `Constants.Secret.cs`** (eskide var, zip'te yok). Zip'te eski
  manifestte olmayan dosya yok.
* Eski manifest 4acb12b'de temiz çalışma ağacından (`git_dirty: false`) alınmıştı; zip de
  aynı commit'in arşivi. Ortak 86 dosyanın içeriği bu yüzden aynıdır. (PayApp çalışma
  klasörü o tarihten sonra ilerledi: 4 yeni dosya, 11 değişmiş dosya. Bu nedenle korpus artık
  çalışma klasörüyle değil zip'le tanımlanıyor.)
* `gold/payapp.json`'daki **20 altın dosyanın hepsi** yeni korpusta mevcut.
* **Hiçbir soru veya altın etiket bu dosyaya atıf yapmıyor.** `queries/` ve `gold/` içinde
  "Secret" ve "Constants" geçmiyor.
* **Anahtar yayılmamış.** Gizli dosyadaki string sabiti yalnız bellekte okunup aşağıdaki
  yerlerde arandı; değeri hiçbir yere yazılmadı. **0 eşleşme**:
  * RAG çalışma ağacı (230 dosya)
  * RAG `.git` geçmişi (pack dosyası Python ile ayrıştırıldı, 187 nesnenin hepsi)
  * İndirilen sonuç dosyaları (151 dosya; yayınlanan PayApp `results_*` CSV'leri ve yeni
    pipeline'ın Kaggle zip'leri dahil)
  * `kaggle_upload/` zip'lerinin içeriği (297 dosya)

  Kontrol olarak tarayıcı gizli dosyanın kendisinde eşleşme buluyor. Sonuç dosyalarında
  `Constants.Secret` dosya adı da geçmiyor.

**Değişiklikler.**
1. **PayApp anlık görüntüsü artık `payapp_4acb12b.zip` ve onun içerik özetidir:**
   `n_files` **86**, `content_sha256`
   **`95c25271776c8d36f85c9d169d287d1630548ec3328b02ce0521132dc4b41a91`**, `git_commit`
   `4acb12b…` (`preregistration/lock.json`, `manifests/corpus_manifest_payapp.json`).
   Commit 4acb12b **hiçbir dalda değil**, bu yüzden korpus kimliğini commit değil **zip ve
   içerik özeti** belirler (§1'deki "içerik özeti belirleyicidir" kuralı). Kilit denetimi
   (`check_lock`) yeni manifesti kabul ediyor, eski 87 dosyalık manifesti reddediyor.
2. **Savunma amaçlı dışlama:** `config/settings.py` → `EXCLUDED_FILENAME_PATTERNS`'e
   `".Secret.cs"` eklendi. Korpus çalışma klasöründen okunsa bile anahtar dosyası indekse
   girmez (doğrulandı: çalışma klasöründe 91 → 90 dosya). Bu ayar kilidin `config`
   bölümünde denetlenmiyor; etkisi korpus içerik özetiyle yakalanıyor. Diğer korpuslar
   **etkilenmedi**, değişiklikten sonra yeniden hesaplandı:
   * Kubernetes: 87 dosya, `c7dca89e…285af`
   * urllib3: 34 dosya, `4da97643…e9e504`

   İkisi de kilitle aynı.

**Değişen dosyalar:** `config/settings.py`, `preregistration/lock.json` (PayApp girdisi,
`amendments`), `manifests/corpus_manifest_payapp.json`, bu belge.

---

## Amendment 6 — POST HOC: kod tabanı ön ekiyle vanilla yeniden koşusu ve chunk sayıları (2026-12-02)

**Durum:** Ana koşunun **tüm sonuçları görüldükten sonra**, hakem isteği üzerine ayrı bir Kaggle
oturumunda yapıldı. Bu bir **post hoc** analizdir; ön-kayıtlı hiçbir sonucu, metriği veya
yapılandırmayı değiştirmez ve ön-kayıtlı karşılaştırmanın yerine geçmez.

**Gerekçe.** Ana koşuda vanilla prompt'u yalnız soruyu içeriyor ve Kubernetes/urllib3
sorularının hiçbiri sistemin adını vermiyor (PayApp'te 20 sorunun 8'i "PayApp" diyor). RAG
bağlamları ise dosya yolları üzerinden projeyi ortaya koyuyor. Bu yüzden RAG−vanilla farkının
ne kadarının yalnızca "hangi proje" bilgisinden geldiği ölçülmek istendi.

**Yapılan.**
1. `run_vanilla_prefixed.py`: vanilla koşulu, soruya sistemi ve sürümü adlandıran sabit bir
   ön ek eklenerek yeniden üretildi:
   * Kubernetes: `About Kubernetes v1.32.0 (API Priority and Fairness, API group flowcontrol.apiserver.k8s.io): `
   * urllib3: `About urllib3 2.8.0 (Python HTTP library, Retry mechanism): `
   * PayApp: `About PayApp (a .NET MAUI expense-sharing app with a Firebase backend): `

   Modeller, vanilla prompt'u, hakemler, rubrik ve reddetme kuralı **değişmedi**; koşudan önce
   kilit denetimi (`load_lock`) geçti. 3 proje × 3 model × 56 soru = **168 üretim**, her biri 3
   hakemle = **504 hakem kararı**. Üretim sıcaklığı 0.1, sabit seed yok; bu yüzden fark
   koşudan koşuya değişkenliği de içerir. Orijinal vanilla koşulu aynı oturumda
   **tekrarlanmadı**.
2. `chunk_counts.py`: indeks, kilitli ayarlarla (parent 800/100, child 300/50) yeniden
   kurularak parent/child chunk sayıları hesaplandı: Kubernetes 1,359 / 4,373; urllib3
   779 / 2,496; PayApp 901 / 2,853.

**Analiz (post hoc).** `reanalysis/prefix_kt.py`: rubrik puanı (üç hakem ortalaması), reddetme
oranı, ön ek etkisi (ön ekli vanilla − vanilla) ve RAG − ön ekli vanilla; soru düzeyinde
yüzdelik bootstrap GA'ları; dokuz model düzeyindeki "RAG − ön ekli vanilla" farkı için
işaret çevirme permütasyon testi ve Holm düzeltmesi; ana analizdeki kurallarla anahtar-terim
recall'u. Çıktı: `reanalysis/out/prefix_kt.json`.

**Çıktılar:** `outputs/amendment6/<proje>/vanilla_prefixed.csv`, `env.json`;
`outputs/amendment6/chunk_counts.json`.

**Değişen dosyalar:** `run_vanilla_prefixed.py`, `chunk_counts.py`, `kaggle/rag_amendment6.ipynb`
(yeni), `preregistration/lock.json` (`amendments`), bu belge. Kilitli yapılandırma
(`config`, `models`, `corpora`, `prompts_sha256`) değişmedi.

---

## Amendment 7 — POST HOC: üçüncü hakem turundaki yeniden analizler (2026-12-05)

**Durum:** Tüm sonuçlar görüldükten sonra, hakem isteği üzerine. **Yeni model koşusu yok**; yalnız
yayımlanan çıktılar yeniden analiz edildi (`reanalysis/round7.py` → `reanalysis/out/round7.json`).

1. **Ana iddia yeniden ön-kayıtlı tahmin edici üzerinden.** §6(a) ana iddianın **ret-hariç fark**
   üzerinden kurulacağını söylüyor; makalenin önceki sürümleri ham farkla başlıyordu. Bu sürüm
   ret-hariç proje özetini (üç modelin ortalaması) soru düzeyinde bootstrap GA'larıyla verir ve
   iddiayı onun üzerine kurar: urllib3 1.55 (0.92–2.21), Kubernetes 0.94 (0.39–1.51), PayApp 0.53
   (−0.09–1.16). DeepSeek-Coder/Kubernetes hücresinde ret-hariç yalnız 4 soru kalıyor. Boru hattı
   §6(a)'daki n<5 eşiğini hakem kararı satırlarına (12) uygulamıştı; bu hücre artık "yetersiz n"
   olarak işaretlenir ve yorumlanmaz.
2. **Geliştirme soruları.** `validation/combined_2026-10-26/` içindeki geliştirme deneylerinde,
   plan dondurulmadan önce 15 soru (K2, K6, K12, K18, K20; U1, U4, U5, U8, U12; P1, P3, P11,
   P17, P20) sonuç puanlarıyla kullanıldı. Ana karşılaştırmalar bu sorular çıkarılarak tekrarlandı.
3. **Model bazlı öz-yargı etkileri.** Hakem cömertliği her matrisin altı köşegen dışı hücresine
   oturtulan toplamsal modelle kestirildi. δ_G = öz-puan − uydurulan değer; 5.000 bootstrap ve
   18 tahmin üzerinde Holm uygulandı. Amendment 4'teki I(G), bu modelde (δ_G + δ̄)/3'e eşittir.
4. **Kesin testler ve aralıklar.**
   * "RAG − önekli vanilla" ve anahtar-terim farkları için kesin işaret çevirme testleri ve Holm.
   * Hit@10 için Wilson aralıkları, MRR için bootstrap aralıkları.
5. **Ek duyarlılık analizleri.**
   * Dosya adı terimleri çıkarılarak anahtar-terim recall'u.
   * PayApp kazancı, referansın dosya adı verip vermemesine göre ayrı ayrı.
   * On soruluk alt kümeler.
6. **Veri koruması.** `validation/combined_2026-10-26/gen_payapp_bge.jsonl` içindeki PayApp
   bağlamları yalnız dosya yolu başlıklarına indirildi.

**Değişen dosyalar:** `reanalysis/round7.py` (yeni), `reanalysis/out/round7.json`,
`reanalysis/out/dev_questions.json`, `reanalysis/figs_pil.py` (yazı tipi yedeği),
`validation/combined_2026-10-26/gen_payapp_bge.jsonl`, `preregistration/lock.json`
(`amendments`), `README.md`, bu belge.

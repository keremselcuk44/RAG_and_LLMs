# PayApp RAG Performans Anomalisi — Kök Neden Analizi

**Tarih:** 2026-10-24
**Kapsam:** Kubernetes (Go) / urllib3 (Python) / PayApp (C#–XAML, .NET MAUI) üç sistemli RAG-vs-vanilla karşılaştırması
**Veri:** `results_evaluated` CSV'leri (PayApp 20×3×3=180, Kubernetes 24×3×3=216, urllib3 12×3×3=108 satır)

---

## 0. Özet

PayApp'teki düşük RAG performansının **tek bir baskın nedeni var ve bu bir pipeline kusuru:**
getirilen bağlam modele **hiçbir dosya yolu bilgisi olmadan** gidiyordu
(`_format_docs` yalnızca `page_content` birleştiriyordu). PayApp referans
cevaplarının **%75'i kaynak dosya adı içeriyor** ve jüri rubriği dosya adlarını
açıkça ödüllendiriyor; Kubernetes ve urllib3'te bu oran **%0**. Yani RAG koşulu
PayApp'te rubriğin büyük bir bileşenini kazanmaya *yapısal olarak muktedir
değildi*, diğer iki projede ise bu bileşen hiç ölçülmüyordu.

Düzeltme sonrası PayApp retrieval'i — **deponun kendi kodu ile, uçtan uca
ölçülmüş** (20 soru, pinlenmiş korpus, gerçek `ParentDocumentRetriever` + Chroma):

| | Recall@10 | GoldPrec@10 | MRR | AllGold@10 | altın dosya adı bağlamda |
|---|---|---|---|---|---|
| Yayınlanan hâli | 0.700 | 0.170 | 0.453 | 0.558 | **%0** |
| Düzeltilmiş | **0.900** | **0.367** | **0.607** | **0.708** | **%90** |

Buna ek olarak, **diğer iki projede de üç ayrı ölçüm kusuru** bulundu (SORUN 2):
deepseek-coder'ın vanilla koşulunda %83'e varan persona reddi, faithfulness'ta
%11–17 yanlış-sıfır bandı, ve ROUGE-L'de prompt kaynaklı uzunluk konfaundı.
**Üçü de RAG'ın görünür faydasını olduğundan BÜYÜK gösteriyor.** Düzeltilmeleri
RAG'ın avantajını küçültür.

**DÜZELTME (2026-10-24, bkz. §4): embedding modeli hipotezi ELENMEMELİYDİ.**
§4'ün ilk hâli bu hipotezi "ikincil" sayıyordu, ama o ablasyon asimetrik
retrieval modellerini (bge-*, e5-*) gerektirdikleri talimat öneki OLMADAN test
etmişti ve `get_embeddings()` tek bir simetrik sarmalayıcı kuruyordu. Yol
header'ı düzeltmesi YERİNDE iken yeniden ölçüldüğünde, modeli
all-MiniLM-L6-v2'den bge-base-en-v1.5'e almak gerçek pipeline'da
**Recall@10'u 0.600 -> 0.800, MRR'ı 0.386 -> 0.596 (+%54)** yapıyor. Yani
embedding, yol header'ından BAĞIMSIZ ikinci bir gerçek kusur.

> **§12 DÜZELTMESİ (2026-10-27):** Yukarıdaki recall kazancı (0.600 → 0.800)
> altın etiketleri üreten regex'teki bir hataya duyarlı (`AppShell.xaml.cs` →
> `AppShell.xaml`). Elle etiketlenmiş 20 soruda aynı iki kol MiniLM 0.850 /
> bge 0.750 veriyor; tutarlı olan tek kazanç MRR. Ayrıca kombine doğrulamada
> PayApp'te RAG−vanilla +1.00 değil +0.30 çıktı ve deepseek'in vanilla reddi
> düşmedi (11/15). Bkz. §12.3, §12.5, §12.6 ve §12.9'daki **NO-GO** tavsiyesi.

Hipotezlerden **elenenler:** chunk boyutu (mevcut 300/50 zaten en iyiye yakın),
dil-farkında parçalama (düzeltmek **zarar verdi**), bayat/boş indeks (yok),
`obj/`–`bin/` kirliliği (yok), hibrit BM25 (marjinal), havuz genişletme
(etkisiz).

5 soruluk uçtan uca alt kümede üretim+jüri de doğrulandı (§9.2-9.3; üretici
`qwen2.5-coder:7b`, **iki hakem**): altın getirim **2/5 → 4/5**, jüri RAG puanı
**3.40 → 4.70**, RAG'ın vanilla'ya üstünlüğü **+0.30 → +1.00**, RAG'ın
"cannot find" reddetme oranı **%20 → %0**. İki hakem bağımsız olarak aynı
sonuca varıyor. Görevde özellikle anılan `TrustedUtcNow` sorusu
*"I cannot find this information in the provided codebase"* cevabından
(jüri **1.00**) doğru, tam ve kaynak-adlı bir cevaba (jüri **5.00**) geçti.

**Raporun kapsamadığı iki şey, açıkça:** (a) reranker etkisi — CPU-only
makinede üretim doğrulamasıyla yarıştığı için sonuçlandırılamadı (§8);
(b) `deepseek-coder:6.7b` yerel Ollama'dan silinmiş olduğu için §6.1'deki
vanilla-reddetme düzeltmesi hiç doğrulanamadı — ki en çok o modeli etkiliyor.

---

## 1. Keşif — pipeline haritası

| Aşama | Dosya | Not |
|---|---|---|
| Korpus | `core/document_loader.py` | `obj/`, `bin/`, `Debug/`, `Release/` **doğru** dışlanıyor |
| Chunking | `core/retriever.py` | tek dil tespiti → tüm proje için tek splitter |
| İndeks | `langchain_chroma` + `InMemoryStore` | `compare_models.py` `force_rebuild=True` kullanıyor |
| Getirim | `ParentDocumentRetriever` | top-k child → parent'a maple → dedup |
| Üretim | `generation/chains.py` | **`_format_docs` metadata'yı atıyor** ← kök neden |
| Değerlendirme | `evaluation/{ragas,judge,rouge}_eval.py` | RAGAS 0.4.3, yerel 7B hakem |

**Doğrulanmış harness.** Analizi güvenilir kılmak için retrieval'i, kayıtlı
koşuyu birebir yeniden üreten bir ölçüm düzeneğiyle yeniden kurdum
(`scratchpad/harness.py`): Recall@10 = 0.750 ve **20/20 soruda aynı isabet
örüntüsü**. Yani aşağıdaki tüm ablasyonlar gerçek koşuyla kalibre edilmiştir.

---

## 2. Korpus denetimi (PayApp) — hipotez büyük ölçüde ELENDİ

`obj/`, `bin/`, `*.g.cs` kirliliği **yok**: 92 aday dosyanın tamamı gerçek kaynak.
Soru setinin atıfta bulunduğu dosyaların **hepsi** korpusta ve düzgün chunk'lanmış
(`FirebaseService.cs` 47k karakter → 40 parent/228 child; `Group.cs`,
`PaymentRequest.cs` birer parent).

İki gerçek ama **ikincil** bulgu:

1. **XAML korpusun %36'sı.** 721/2003 child chunk UI markup'ı, oysa 20 sorunun
   yalnızca 2'si XAML hakkında. XAML'ı tamamen çıkarmak işe yaramadı
   (Recall@10 0.650 — Q5/Q9 kayboluyor), yani XAML gerekli ama ağırlığı fazla.
2. **MAUI şablon iskeleti hub davranışı gösteriyor.** `Platforms/*` dosyaları
   korpusun yalnızca **%3'ü** (61/2003 chunk) ama 20 sorunun **6'sında** top-10'a
   giriyorlar — çünkü çok kısa ve jenerik (209–715 karakter). Q11
   (`TrustedUtcNow`) için getirilen 10 parça: `Platforms/iOS/Program.cs` ×2,
   `MainApplication.cs`, `MainPage.xaml.cs`, `Platforms/Windows/App.xaml.cs` …
   ve `FirebaseService.cs` **hiç yok**. Çıkarılınca Recall@10 0.900 → 0.950.

> **Önemli yan bulgu — PayApp korpusu pinlenmemiş.** Bu oturum sırasında
> PayApp çalışma ağacı 89 → 92 dosyaya çıktı (3 yeni takipsiz dosya + 4
> değiştirilmiş: `Models/ExpenseCategory.cs`, `Services/ExpenseIconResolver.cs`,
> `ViewModels/DraftExpenseItem.cs`). Taban çizgisi Recall@10'u bu yüzden
> 0.750'den 0.700'e düştü. Kubernetes ve urllib3 sabit public sürümler;
> **PayApp üç projeden tek yeniden-üretilemeyen korpus.** Makale için bir
> commit'e sabitlenmeli (şu an `25672e2` + commit'lenmemiş değişiklikler).

---

## 3. Chunking uygunluğu — hipotez TEST EDİLDİ ve DESTEKLENMEDİ

Mekanizma gerçek, **etkisi yok.**

**Gerçek olan:** LangChain'in C# ayraç listesi girinti varyantı içermiyor —
`'\npublic '`, `'\nclass '` var ama `'\n    public '` **yok**. Gerçek C#
kodunda üyeler girintili olduğundan bu ayraçlar **hiç eşleşmiyor** ve
"dil-farkında" parçalama sessizce karakter-seviyesine (`'\n\n'`, `'\n'`, `' '`)
düşüyor. Python'da `'\n\tdef '` varken C#'ta karşılığı yok. Ayrıca
**XAML `Language` enum'unda hiç yok** (`Language('xml')` → `ValueError`), yani
25 `.xaml` + 2 `.xml` dosyası da C# ayraçlarıyla, yani etkin olarak karakter
bazında bölünüyor (korpus: 65 `.cs` + 25 `.xaml` + 2 `.xml` = 92 dosya).

**Etkisi yok olan:** Girinti-duyarlı C# ayraçları + XAML'a element ayraçları
yazıp ölçtüm → **Recall@10 0.750 → 0.700 DÜŞTÜ** (parent 404→517, child
2073→2491; daha çok ve daha küçük parça = daha gürültülü gömme).

Chunk boyutu da zaten iyi ayarlanmış — Go/Python için seçilen 300/50 C#'ta da
en iyiye yakın:

| child boyutu | Recall@10 | GoldPrec@10 |
|---|---|---|
| 200/40 | 0.850 | 0.372 |
| **300/50 (mevcut)** | **0.900** | 0.332 |
| 400/60 | 0.800 | 0.323 |
| 600/100 | 0.750 | 0.306 |

Parent boyutu recall'u değiştirmiyor ama küçültmek precision'ı artırıyor
(1500→800: GoldPrec 0.355→0.386). **Tek benimsenen chunking değişikliği bu.**

---

## 4. Embedding modeli — hipotez DOĞRULANDI (zayıf model + eksik talimat öneki)

> **Bu bölüm 2026-10-24'te yeniden yazıldı.** İlk hâli embedding hipotezini
> "ikincil" sayıp büyük ölçüde eliyordu. O sonuç **geçersizdi**: ablasyon
> asimetrik retrieval modellerini sakatlanmış hâlde test etmişti (4.2) ve
> ayrıca yol header'ı düzeltmesinden ÖNCEki korpus üzerinde yapılmıştı, yani
> iki düzeltme birbirinin etkisini maskeliyordu.

### 4.1 Kusur A — kullanılan model, ailesinin en zayıfı

`all-MiniLM-L6-v2`: 6 katman, 384 boyut. MTEB Retrieval nDCG@10:

| model | MTEB Retrieval nDCG@10 |
|---|---|
| snowflake-arctic-embed-m | 54.90 |
| bge-base-en-v1.5 | 53.25 |
| all-mpnet-base-v2 | ~43.8 |
| **all-MiniLM-L6-v2 (kullandığımız)** | **41.95** |

Makalede atıf verilen **Code-To-Paper** çalışması (brkysbnc/Code-To-Paper) dört
embedding modelini karşılaştırmış, `all-mpnet-base-v2`'yi 0.71 faithfulness ile
**"önerilmez"** diye elemiş ve `snowflake-arctic-embed` (0.92) ile
`bge-base-en-v1.5` (0.88) arasında seçim yapmış. Biz onların eledikleri modelin
de **altındaki** modeli kullanıyorduk.

Onların chunking ve enjeksiyon yöntemi bizimkinden farklı DEĞİL:
`docs/CHUNK_FORMAT.md` ve `database/chunk_contract.py` ham metni gömüyor,
hiçbir header/metadata eklemiyor; parent 1500/200, child 300/50,
`from_language()` — bizimle aynı. Fark tek bir yerde: **gömme modeli.**

### 4.2 Kusur B — asimetrik modeller talimat öneki olmadan test edilmişti

`bge-*`, `e5-*`, `arctic-*` ve `nomic-embed-text` **asimetrik** retrieval
modelleridir: sorgu ile belge ayrı talimat önekiyle kodlanmak üzere eğitilirler
(bge/arctic: sorguya `"Represent this sentence for searching relevant
passages: "`; e5: `"query: "` / `"passage: "`; nomic: `"search_query: "` /
`"search_document: "`). `core/llm_factory.get_embeddings()` tek bir simetrik
`HuggingFaceEmbeddings` döndürüyordu, yani bu önekler **hiç uygulanmıyordu** —
§4'ün ilk ablasyonu bu modelleri eğitildikleri kullanım biçiminin dışında
ölçtü.

### 4.3 Yeniden ölçüm (PayApp, 15 altın-etiketli soru, k=10)

Korpus anlık görüntüsü tüm kollarda aynı (87 dosya, 902 parent, 2841 child) ve
yol header'ı düzeltmesi tüm kollarda AÇIK — yani ölçülen tek şey embedding.

| yapılandırma | Recall@10 | GoldPrec@10 | MRR | AllGold@10 |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (mevcut) | 0.667 | 0.227 | 0.392 | 0.556 |
| bge-base-en-v1.5, önek YOK | 0.800 | 0.260 | 0.571 | 0.628 |
| **bge-base-en-v1.5, önek VAR** | **0.800** | **0.267** | **0.596** | **0.628** |
| e5-base-v2, önek YOK | 0.667 | 0.227 | 0.461 | 0.506 |
| e5-base-v2, önek VAR | 0.667 | 0.253 | 0.508 | 0.483 |
| arctic-embed-m, önek YOK | 0.600 | 0.193 | 0.408 | 0.439 |
| arctic-embed-m, önek VAR | 0.600 | 0.227 | 0.403 | 0.444 |

Üç okuma, önem sırasıyla:

1. **Baskın etken modelin kendisi.** MiniLM -> bge-base: Recall@10 +0.133,
   MRR +0.179 (**+%46**), AllGold +0.072. Bu kazanç §5'teki yol header'ı
   düzeltmesiyle aynı mertebede ve ondan BAĞIMSIZ (header tüm kollarda açık).
2. **Talimat öneki gerçek ama İKİNCİL.** Sıralamayı iki modelde de tutarlı
   biçimde iyileştiriyor (bge MRR +0.025, e5 MRR +0.047; GoldPrec +0.007 ve
   +0.026) ama **recall'u hiç değiştirmiyor** — doğru parça zaten havuzdaydı,
   önek onu yukarı taşıyor. e5'te AllGold hafifçe düşüyor (0.506 -> 0.483),
   yani önek her metriği birden iyileştirmiyor. Düzeltme doğru ve korunmalı
   ama tek başına kök neden DEĞİL.
3. **arctic-embed, MTEB'de birinci ve atıf verilen çalışmanın en iyi modeli
   olmasına rağmen BİZDE EN KÖTÜSÜ** (Recall 0.600, AllGold 0.439 — MiniLM'in
   bile altında). MTEB düz metin sıralaması kod/tanımlayıcı getirimine
   taşınmıyor. **Model seçimi benchmark sıralamasıyla değil, kendi korpusunda
   ölçümle yapılmalı.**

### 4.4 Gerçek pipeline doğrulaması (ParentDocumentRetriever + Chroma)

Yukarıdaki tablo hızlı ablasyon için numpy kosinüs düzeneğiyle alındı. Benimsenen
değişiklik ayrıca **deponun kendi kodu** ile uçtan uca ölçüldü:

| Arm | Recall@10 | GoldPrec@10 | MRR | AllGold@10 | indeksleme |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (yayınlanan) | 0.600 | 0.230 | 0.386 | 0.533 | 74 s |
| **bge-base-en-v1.5 + önek** | **0.800** | **0.311** | **0.596** | **0.628** | 257 s |

Kaçırılan sorular: MiniLM Q1,Q6,Q8,Q9,Q12,Q13 -> bge Q3,Q12,Q13. Yani
**altı kaçıktan dördü kapanıyor**, karşılığında Q3 kaybediliyor.

Bedel: indeksleme **~3.5x yavaş** (768 boyut / 12 katman). Code-To-Paper'ın
README'si de bge için "~5x yavaş" diyor, yani tutarlı. §10'daki maliyet
dökümüne göre darboğaz değerlendirme (saatler), indeksleme değil (dakikalar);
dolayısıyla bu bedel kabul edilebilir.

> **§12.3 notu:** Bu tablo §12'de birebir yeniden üretildi, ama altın etiket
> protokolü değiştirildiğinde bge − MiniLM recall farkı −0.100 ile +0.200
> arasında değişiyor. Recall kazancı etiketlemeye duyarlı, MRR kazancı değil.

### 4.5 Benimsenen yapılandırma

`LOCAL_EMBEDDING_MODEL` varsayılanı **`BAAI/bge-base-en-v1.5`**.
`config.EMBED_PREFIX_REGISTRY` öneki model adından otomatik seçiyor ve
`core.llm_factory.PrefixedEmbeddings` onu doğru tarafa (`embed_query` vs
`embed_documents`) uyguluyor; simetrik modellerde sarmalayıcı hiç eklenmiyor.
Önek gömme girdisine giriyor ama Chroma'da saklanan belge metnine ve
generation'a giden bağlama DOKUNMUYOR. `EMBEDDING_PROVIDER="ollama"` de eklendi,
`nomic-embed-text` / `snowflake-arctic-embed`'i atıf verilen çalışmayla aynı
biçimde koşturabilmek için. Korpus manifesti artık embedding modelini ve
öneklerini kaydediyor — indeksi belirleyen şey bu ve hiçbir yere yazılmıyordu.

**Üç projede birden değiştirilmeli.** Model değişikliği vektör uzayını
değiştirdiği için üç projenin de yeniden indekslenmesi gerekir; projeler arası
karşılaştırmanın geçerli kalması için embedding tüm projelerde aynı olmalı.
Bu, §11/3'teki "embedding'i all-MiniLM-L6-v2'de bırak" tavsiyesini **iptal
eder**: o tavsiye 4.2'deki sakat ablasyona dayanıyordu.

### 4.6 Atıf verilen çalışmayla metrik karşılaştırılabilirliği

Code-To-Paper **F1 / precision / recall hiç raporlamıyor.**
`experiments/ablation_runner.py` ve `agents/faithfulness_judge.py` yalnızca
LLM-hakem **faithfulness** hesaplıyor (0.71–0.92) ve bunu, üretilen metni
**kendisine verilen parent dokümanlara** karşı puanlıyor. Bu metrik "doğru şey
getirildi mi" diye sormaz, yalnızca "yazılan şey getirilene dayanıyor mu" diye
sorar — retrieval tamamen kaçırsa bile model getirilene sadık kalırsa yüksek
puan alır. Bizim altın dosyalara karşı ölçtüğümüz Recall/GoldPrec ve rubrikli
jüri puanı yapısal olarak daha zor metrikler.

**Makalede bu açıkça yazılmalı:** o çalışmanın 0.92'si ile bizim sayılarımız
aynı eksende değil. "Onların skoru yüksek" gözlemi embedding farkına değil,
büyük ölçüde **metrik tanımı** farkına dayanıyor. Embedding farkı yine de
gerçek ve ölçüldü (4.3–4.4), ama iddia bu iki gerekçeden hangisine dayandığı
belirtilerek kurulmalı.

Not: `jinaai/jina-embeddings-v2-base-code` hâlâ **test edilemiyor** — uzak kod
`transformers` 5.13 ile uyumsuz (`ImportError: cannot import name
'find_pruneable_heads_and_indices'`). Kod-odaklı embedding hipotezi bu ortamda
açık kalıyor ve arctic sonucuna bakılırsa (4.3/3) denenmeye değer.

> **Ölçüm notu.** Bu bölümün sayıları, altın etiketleri `expected_answer`
> metnindeki dosya adlarından türeten bir düzenekle alındı (15/20 soruda altın
> etiket var, §5.2 ile tutarlı) ve korpus o an 87 dosyalık kirli çalışma
> ağacıydı. Bu yüzden **mutlak** değerler §8'deki 92/82 dosyalık tablolarla
> birebir kıyaslanamaz; geçerli olan, tüm kolların aynı anlık görüntüde
> koşturulduğu **kol-içi** karşılaştırmadır. PayApp korpusunun bir commit'e
> sabitlenmesi gerekliliği (§2 sonu, §11/1) bu ölçümle bir kez daha doğrulandı.

## 5. KÖK NEDEN — provenance kaybı (PayApp'e özgü, baskın)

### 5.1 Mekanizma

`generation/chains.py` içinde:

```python
def _format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)   # metadata ATILIYOR
```

`main.py` / `compare_models.py` da aynısını yapıyor:
`json.dumps([doc.page_content for doc in ...])`.

Ama RAG prompt'u şunu söylüyor:
> "Always mention the relevant file names **if they are visible in the context**."

ve jüri rubriği şunu söylüyor:
> "5 = fully correct; all key facts from the reference are present
> (**including specific file/class/identifier names** where the reference has them)."

### 5.2 Ölçüm

| | PayApp | urllib3 | Kubernetes |
|---|---|---|---|
| Referansın kaynak dosya adı içerdiği sorular | **15/20 (%75)** | 0/12 (%0) | 0/24 (%0) |
| Referans başına ortalama dosya adı | 1.25 | 0.00 | 0.00 |
| Altın dosya adının bağlam metninde geçmesi | **0/25 (%0)** | — | — |
| RAG'ın kurtardığı altın dosya adı oranı | **0.067** | — | — |
| Vanilla'nın kurtardığı oran | **0.067** | — | — |

Son iki satır can alıcı: **dosya adı bileşeninde RAG, vanilla'ya göre sıfır
avantaj sağlıyor** (ikisi de 0.067) — çünkü bağlamda dosya adı yok. PayApp
sorularının %75'i bu bileşeni içerdiğinden, RAG cevapları sistematik olarak
5 puanın altına sıkışıyor; diğer iki projede bu ceza hiç uygulanmıyor.

Bu, llama3 (−0.08) ve qwen2.5-coder'ın (−0.15) PayApp'te RAG'ın vanilla'nın
**altında** kalmasını açıklıyor: bu iki modelin reddetme oranı her iki koşulda
da %0, yani açık fark bir artefakt değil — gerçekten rubriğin dosya-adı
bileşenini kaybediyorlar.

### 5.3 Soru setleri aynı şeyi ölçmüyor (bağımsız ve ciddi bulgu)

| | PayApp | urllib3 | Kubernetes |
|---|---|---|---|
| Soru bir dosya/paket yolu içeriyor | 7/20 (%35) | 0/12 | 0/24 |
| Referans bir dosya adlandırıyor | 15/20 (%75) | 0/12 | 0/24 |
| Referans uzunluğu (kelime) | 48 | 22 | 14 |

PayApp soruları **konumsal/mimari** ("hangi klasörde?", "dosya adı ve klasörü
nedir?"), diğer ikisi **API semantiği** ("hangi altı HTTP metodu?", "hangi
formül?"). Bunlar farklı yeteneklerdir. **Üç proje korpus büyüklüğü bakımından
değil, soru türü bakımından da kıyaslanamaz durumda** — bu, düzeltmelerden
bağımsız olarak makalede açıkça belirtilmeli.

---

## 6. SORUN 2 — diğer projelerdeki anormal metrikler

### 6.1 Vanilla taban çizgisi kırık: deepseek-coder persona reddi

Çalışmanın en düşük sayısı Kubernetes'te deepseek-coder'ın **vanilla** jüri
puanı: **1.28/5** (rubrik tabanı 1 = "wrong, empty, or cannot-find non-answer").
Nedeni bilgi eksikliği değil, prompt-model etkileşimi:

> "I'm sorry, but as an AI Programming Assistant, I specialize in computer
> science and programming-related topics. The question you've asked is related
> to Google's API versioning system, which is outside of my expertise."

| Proje | model | vanilla reddetme | RAG reddetme | vanilla jüri |
|---|---|---|---|---|
| Kubernetes | deepseek-coder:6.7b | **%83** | %4 | 1.28 |
| PayApp | deepseek-coder:6.7b | **%60** | %0 | 1.65 |
| urllib3 | deepseek-coder:6.7b | **%42** | %0 | 2.25 |
| (hepsi) | llama3 / qwen2.5-coder | %0 | %0 | 2.19–2.69 |

Bu, deepseek'in görünür RAG faydasını şişiriyor. Reddetme satırları çıkarılınca:

| Proje | model | ölçülen RAG−vanilla | reddetmeyenlerde |
|---|---|---|---|
| Kubernetes | deepseek-coder | +1.85 | **+0.83** |
| urllib3 | deepseek-coder | +1.64 | **+0.76** |
| PayApp | deepseek-coder | +1.17 | **+0.88** |
| Kubernetes | llama3 / qwen | +1.00 / +1.44 | değişmez |

Proje bazında toplam etki: Kubernetes +1.43 → **+1.19**, urllib3 +1.12 →
**+0.84**, PayApp +0.31 → **+0.05**.

### 6.2 faithfulness'ta yanlış sıfırlar

`evaluate(..., raise_exceptions=False)` ile RAGAS, bir örnekte ifade çıkarımı
veya yargı ayrıştırması başarısız olursa **istisna fırlatmıyor, metriği 0.0
yazıyor.** Bu 0.0, gerçek sıfırdan ayırt edilemez. `ragas_eval.py:168`'deki
yorum "başarısız skorlar NaN olarak BIRAKILIR" diyor ama RAGAS'ın iç hatası
0.0 döndürdüğü için bu koruma **hiç devreye girmiyordu.**

Üç projede de tutarlı bir bant: cevap reddetme değil, 80+ karakter ve
insan-rubrikli jüri ≥3 vermiş olmasına rağmen faithfulness tam 0.0 —

| Proje | faithfulness==0 | bunların reddetme olanı | **şüpheli (yanlış sıfır)** |
|---|---|---|---|
| PayApp | 29/60 | 15 (%52) | **9 satır = %15** |
| urllib3 | 14/36 | 2 (%14) | **6 satır = %17** |
| Kubernetes | 25/72 | 11 (%44) | **8 satır = %11** |

Karşılaştırma için: `answer_relevancy == 0` **doğru** davranış — RAGAS'ın
"noncommittal" bayrağı reddetmeleri birebir yakalıyor (PayApp'te 18 sıfırın
16'sı reddetme, ve **hiçbir reddetme 0 dışında puan almamış**). Yani sorun
answer_relevancy'de değil, yalnızca faithfulness'ta.

### 6.3 ROUGE-L uzunluk konfaundı

İki koşula **farklı uzunluk bütçesi** verilmişti: RAG prompt'u "Maximum 3-4
sentences" diyor, vanilla prompt'unda üst sınır yok. Sonuç:

| Proje | referans (kelime) | RAG/ref | vanilla/ref | ROUGE farkı (RAG−van) |
|---|---|---|---|---|
| PayApp | 48 | 0.76–1.97 | 1.83–3.12 | −0.002…+0.053 |
| urllib3 | 22 | 1.08–3.05 | 2.20–6.47 | +0.111…+0.118 |
| Kubernetes | 14 | 2.03–4.14 | 4.09–**8.30** | +0.081…+0.128 |

ROUGE-L F1 uzunluk uyumsuzluğunu cezalandırıyor (|log uzunluk oranı| ile
korelasyon −0.31…−0.67). Vanilla cevaplar referansın 8.3 katına çıktığı
Kubernetes'te ceza en büyük; referansların en uzun olduğu PayApp'te en küçük.
**Yani ROUGE-L'deki "RAG avantajı" büyük ölçüde prompt kaynaklı bir uzunluk
artefaktı ve projeler arası tutarsız olmasının nedeni referans uzunluklarının
farklı olması.** ROUGE-L'nin rubrik jüriyle uyumu da zayıf (RAG r=+0.52…+0.66,
vanilla r=+0.24…+0.39).

### 6.4 "Bu bilgiyi bulamıyorum" reddini ne tetikliyor? (beklenenden farklı)

Doğal varsayım "retrieval kaçırdı → model reddetti" olurdu. Veri bunu
**desteklemiyor**; mekanizma daha incelikli (PayApp, 60 satır):

| Katman | n | reddetme | jüri |
|---|---|---|---|
| Altın dosyaların **TAMAMI** getirildi | 27 | **%11** | **3.07** |
| **KISMEN** getirildi | 18 | **%50** | **2.17** |
| **HİÇ** getirilmedi | 15 | %40 | 2.42 |

| İlk altın isabetin rankı | n | reddetme | jüri |
|---|---|---|---|
| rank 1–3 (bağlamın başı) | 33 | %21 | **3.02** |
| rank 4–10 (bağlamın sonu) | 12 | %42 | **1.86** |
| getirilmedi | 15 | %40 | 2.42 |

Korelasyonlar: reddetme ile **sorunun kaç altın dosyaya ihtiyaç duyduğu**
+0.406, getirilen altın dosya oranı −0.352, ilk isabetin rankı yalnızca +0.141.

Üç çıkarım:

1. **Belirleyici olan "bir altın dosya geldi mi" değil, "hepsi geldi mi".**
   Tek dosyalık sorular büyük ölçüde başarılı; `Q5` (3 altın dosya), `Q12`
   (3), `Q19` (2) gibi çok-dosyalı sorularda üç model birden reddetti
   (3/3) — her birinde altın dosyalardan yalnızca **1'i** getirilmişti.
2. **Kısmi getirim, hiç getirmemekten DAHA KÖTÜ** (%50 vs %40 reddetme,
   jüri 2.17 vs 2.42). Olası mekanizma: ilgili ama eksik kod gören model
   "bu bilgi burada yok" sonucuna varıyor; hiç ilgili bağlam yokken ise
   bazen genel bilgisine dönüp kısmi puan alıyor. En uç örnek **Q1**:
   altın dosyaların hiçbiri getirilmemişken jüri puanı **4.89** — çünkü
   "iş mantığı hangi klasörde" sorusu MVVM genel bilgisiyle cevaplanabiliyor.
3. **Rank önemli.** Altın dosya rank 1–3'teyken jüri 3.02, rank 4–10'dayken
   1.86. Yani sıralama kalitesi (MRR) recall kadar belirleyici.

**Sonuç — optimize edilmesi gereken metrik `Recall@k` değil, `AllGold@k` ve
`MRR`.** Benimsenen düzeltme ikisini de doğru yönde hareket ettiriyor:
AllGold@10 0.558 → 0.708, MRR 0.453 → 0.686 (§8). Reddetmeye yol açan
Q5/Q12/Q19 tam olarak "kısmi getirim" vakalarıydı.

### 6.5 context_precision hakkında bir not

`ragas_context_precision` üç projede de **üç üretici model için birebir aynı**
(PayApp 0.154 / Kubernetes 0.347 / urllib3 0.454). Bu bir hata **değil**:
retriever deterministik, bağlamlar 20/20 soruda modeller arası özdeş, ve
RAGAS'ın context_precision'ı cevabı kullanmaz. Metrik bağımsız ölçümümle de
uyumlu (GoldPrec@10 = 0.170 ≈ ctx_precision 0.154), yani **gerçek bir şeyi
ölçüyor.**

> **Uyuşmazlık notu:** Görevde PayApp ~0.40, Kubernetes ~0.64, urllib3 ~0.73
> olarak anılıyor. CSV'lerde ve HTML raporlarında bulduğum değerler
> 0.154 / 0.347 / 0.454. **Sıralama aynı**, ölçek farklı — elimdeki
> `results_evaluated` dosyaları muhtemelen alıntılananlardan farklı bir koşu.
> Oranlar (PayApp ≈ Kubernetes'in yarısı) her iki sette de benzer.
>
> **§12.8 ÇÖZÜMÜ:** Farklı koşu değil. 0.40/0.64/0.73 aynı CSV'lerin üç hakem
> ortalaması (`generate_report.py`), 0.154/0.347/0.454 yalnız qwen hakemi
> dilimi. Yukarıdaki "GoldPrec ≈ ctx_precision" kıyası da yanlış ölçüyle
> yapılmıştı (rank-ağırlıksız vs rank-ağırlıklı). Resmi kabul §12.8'de.

---

## 7. Yapılan düzeltmeler

| # | Düzeltme | Dosya | Dayanak |
|---|---|---|---|
| 1 | **Dosya yolu header'ı** chunk metnine enjekte | `core/retriever.py` (`path_header`, `_with_path_header`) | §5 — tek en büyük etki |
| 2 | **`_format_docs` `[n] FILE: <yol>` etiketi** basıyor | `generation/chains.py` | §5 — metadata'dan, header kapalıyken de çalışır |
| 3 | MAUI şablon iskeleti korpus dışı | `config/settings.py` (`IGNORED_PATH_PREFIXES`), `core/document_loader.py` | §2 — hub chunk'lar |
| 4 | Üretilmiş C# dosya desenleri (`*.g.cs`, `*.Designer.cs`) + Python test desenleri | `config/settings.py` | savunma amaçlı |
| 5 | Parent chunk 1500/200 → **800/100** | `config/settings.py` | §3 — GoldPrec 0.355→0.386 |
| 6 | **İndeks sağlık kontrolü** (child/parent sayısı, boşsa ERROR) | `core/retriever.py` | sessiz boş-bağlam riskini kapatır |
| 7 | **Dil kapsamı uyarısı** (XAML'ın %29'u jenerik bölünüyor) | `core/retriever.py` (`_detect_language`) | §3 — durumu görünür kılar |
| 8 | **Vanilla prompt'a reddetme yasağı** | `generation/prompts.py` | §6.1 — taban çizgisini onarır |
| 9 | **Vanilla prompt'a aynı uzunluk bütçesi** (3-4 cümle) | `generation/prompts.py` | §6.3 — ROUGE-L'yi uzunluktan arındırır |
| 10 | **faithfulness yanlış-sıfır koruması** (NaN + `_raw` + `_suspect` sütunları) | `evaluation/ragas_eval.py` | §6.2 |
| 11 | **Hibrit dense+BM25 getirim** (RRF, kod-farkında tokenizasyon) | `core/hybrid.py` (yeni) | §8 — opsiyonel, varsayılan KAPALI |
| 12 | `RAG_IGNORED_PREFIXES="none"` sentinel'i | `config/settings.py` | A/B testinde boş override imkânsızdı |
| 13 | **`relative_path` POSIX'e normalize** | `core/document_loader.py` | Windows'ta `Services\X.cs` üretiliyordu; referanslar `Services/X.cs` yazıyor — yol artık bağlama basıldığı için eşleşmeyi bozuyordu |
| 14 | **Korpus manifesti** (`corpus_manifest.json`: kök, subdirs, dosya listesi, git SHA, kirli mi) | `core/document_loader.py`, `compare_models.py` | §8.2 — kapsam kaydedilmediği için Kubernetes'te Recall@k ölçülemedi |
| 15 | **`context_precision` tekilleştirme** — benzersiz (soru, bağlam) üzerinde bir kez | `evaluation/ragas_eval.py` | §10 — aynı hesap 3 üretici model için 3 kez yapılıyordu; sayılar değişmez, RAGAS maliyeti ~1/3 azalır |
| 16 | **`retrieved_contexts` artık modelin GÖRDÜĞÜ metin** (`format_docs_list`) | `generation/chains.py`, `main.py`, `compare_models.py` | CSV'ye ham `page_content` yazılıyordu; RAGAS modelin gördüğünden farklı bir metni puanlıyordu |
| 17 | **Embedding modeli `all-MiniLM-L6-v2` → `BAAI/bge-base-en-v1.5`** | `config/settings.py` | §4.3–4.4 — gerçek pipeline'da Recall@10 0.600→0.800, MRR 0.386→0.596 |
| 18 | **Asimetrik talimat öneki** (`EMBED_PREFIX_REGISTRY` + `PrefixedEmbeddings`) | `config/settings.py`, `core/llm_factory.py` | §4.2 — bge/e5/arctic/nomic öneksiz kullanılıyordu; sıralamayı iyileştirir (MRR +0.025…+0.047) |
| 19 | **`EMBEDDING_PROVIDER="ollama"` desteği** | `core/llm_factory.py` | atıf verilen çalışmanın `snowflake-arctic-embed` / `nomic-embed-text` kurulumunu birebir koşturabilmek için |
| 20 | **Manifest embedding yapılandırmasını kaydediyor** (model, önekler, chunk boyutları, k) | `core/document_loader.py` | indeksi belirleyen yapılandırma hiçbir yere yazılmıyordu; §4.2'deki hatanın fark edilmesini geciktirdi |

**8 ve 9 numaralı düzeltmeler RAG'ın görünür avantajını KÜÇÜLTÜR.** Bilinçli:
taban çizgisi yapay olarak zayıftı ve karşılaştırmayı RAG'ın lehine bozuyordu.

**17–20 numaralı düzeltmeler 2026-10-24'te eklendi** (atıf verilen Code-To-Paper
çalışmasının embedding seçimi incelendikten sonra); 17 ve 18 üç projenin de
yeniden indekslenmesini gerektirir.

---

## 8. Retrieval-only önce/sonra (pinlenmiş PayApp korpusu, 20 soru, k=10)

| Varyant | dosya | parent | child | Recall@10 | GoldPrec@10 | MRR | AllGold@10 | kaçırılan |
|---|---|---|---|---|---|---|---|---|
| ÖNCE (yayınlanan) | 92 | 451 | 2367 | 0.700 | 0.170 | 0.453 | 0.558 | Q1,Q3,Q8,Q9,Q11,Q19 |
| + dosya yolu header'ı | 92 | 451 | 2367 | 0.900 | 0.333 | 0.620 | 0.708 | Q1,Q8 |
| + iskelet dışlama | 82 | 435 | 2305 | 0.900 | 0.351 | 0.644 | 0.708 | Q1,Q8 |
| + parent 800/100 | 82 | 809 | 2288 | **0.900** | **0.368** | 0.642 | **0.708** | Q1,Q8 |
| + hibrit BM25 (RRF) | 82 | 809 | 2288 | 0.900 | 0.385 | **0.686** | 0.692 | Q8,Q11 |
| *[kontrol]* hibrit, ÖNCE yapılandırmasında | 92 | 451 | 2367 | 0.800 | 0.155 | 0.358 | 0.650 | Q1,Q8,Q9,Q11 |

### 8.1 Aynı ölçüm GERÇEK pipeline ile (ParentDocumentRetriever + Chroma)

Yukarıdaki tablo hızlı ablasyon için numpy kosinüs düzeneğiyle alındı. Benimsenen
yapılandırma ayrıca **deponun kendi kodu** ile uçtan uca doğrulandı — aynı
sonuç, yani ablasyon bulguları gerçek pipeline'a taşınıyor:

| Arm | dosya | child | parent | Recall@10 | GoldPrec@10 | MRR | altın ad bağlamda görünür | kaçırılan |
|---|---|---|---|---|---|---|---|---|
| **ÖNCE** | 92 | 2367 | 451 | 0.700 | 0.170 | 0.453 | **%0** (yayınlanan `_format_docs`) | Q1,Q3,Q8,Q9,Q11,Q19 |
| **SONRA** | 82 | 2549 | 809 | **0.900** | **0.367** | **0.607** | **%90** | Q1,Q8 |

*(Numpy düzeneği aynı yapılandırmada 0.900 / 0.368 / 0.642 veriyordu — MRR'daki
küçük fark Chroma'nın HNSW yaklaşıklığından.)*

Ayrıca iki ara sonuç:

* **Yalnızca `_format_docs`'u düzeltmek (3 satır, yeniden indeksleme YOK)**
  altın dosya adının bağlamda görünürlüğünü **%0 → %70** yapıyor (eski indeksle
  bile, çünkü getirilen her parça etiketlenir). Yeniden indeksleme bunu %90'a
  çıkarıyor. Yani en ucuz düzeltme tek başına büyük bir pay alıyor.
* Header'ın **her chunk'a** eklenmesi şart: belgenin tamamına bir kez eklemek
  yalnızca her dosyanın ilk parçasını etiketler (`FirebaseService.cs` → 81
  parent). Doğrulandı: 261/261 child ve 81/81 parent header taşıyor.

**Hibrit BM25 benimsenmedi (varsayılan kapalı).** Düzeltilmiş yapılandırmada
precision/MRR'ı biraz artırıyor ama Q11'i kaybedip Q19'u kazanıyor (net recall
değişimi yok) ve **düzeltilmemiş** yapılandırmada açıkça zarar veriyor
(GoldPrec 0.170→0.155). n=20'de bu fark gürültüden ayrışmıyor. `core/hybrid.py`
hazır, `HYBRID_RETRIEVAL=1` ile açılabilir.

**Havuz genişletme bir şey kazandırmıyor.** Parent'a maplemeden önce 10 yerine
30 child çekmek recall'u hiç değiştirmiyor (0.900) ve precision'ı hafifçe
düşürüyor (GoldPrec 0.368 → 0.355, AllGold 0.708 → 0.725). Yani benimsenen
`pool=10` doğru noktada.

**Cross-encoder reranker (adım 7d) SONUÇLANDIRILAMADI.** `bge-reranker-base` ve
`ms-marco-MiniLM-L-6-v2` indirildi ve koşu başlatıldı, ancak CPU-only makinede
(20 iş parçacığı) 20 soru × 30 aday = 600 çift, aynı anda süren üretim
doğrulamasıyla CPU için yarıştığı için zamanında bitmedi ve üretim doğrulamasına
öncelik verilerek durduruldu. `scratchpad/run_rerank.py` hazır; tek başına
koşturulduğunda ~15-20 dakika sürer. **Rapor bu nedenle reranker hakkında bir
iddia içermiyor.** Beklenti: havuz genişletmenin fayda sağlamaması (yukarı)
reranker'ın da sınırlı kalacağına işaret ediyor, çünkü yeniden sıralanacak
havuzda ek altın dosya yok — ama bu ÖLÇÜLMEDİ.

**Q8 ısrarlı kaçış** — "aktif grup verisi gerçek zamanlı nasıl senkron tutulur"
(altın: `FirebaseService.StartGroupSync` + `SessionContext`). Soruda hiçbir
sözlüksel çapa yok; ne dense, ne BM25, ne reranker yakalıyor. Gerçek bir
retrieval zorluğu, artefakt değil.

### 8.2 Aynı analiz urllib3'te — retrieval ORADA BOZUK DEĞİL

urllib3 deposu klonlanıp aynı ölçüm yapıldı (12 soru, altın etiketler:
Q1–Q11 → `urllib3/util/retry.py`, Q12 → `urllib3/connectionpool.py`):

| Varyant | Recall@10 | GoldPrec@10 | MRR | kaçırılan |
|---|---|---|---|---|
| ÖNCE (header yok, parent 1500) | **1.000** | 0.704 | 0.944 | — |
| + dosya yolu header'ı | **1.000** | **0.917** | 0.958 | — |
| + parent 800/100 | **1.000** | **0.917** | 0.958 | — |
| + hibrit BM25 | 1.000 | 0.883 | 0.931 | — |

İki sonuç:

1. **urllib3'te retrieval zaten kusursuz** (12/12, MRR 0.944) — yani
   §6'daki urllib3 anomalileri (deepseek reddi, faithfulness yanlış sıfırları,
   ROUGE uzunluk konfaundı) **tamamen üretim/ölçüm tarafında**, retrieval'de
   değil. Bu, retrieval kusurunun PayApp'e özgü olduğunu bağımsız olarak
   doğrular (PayApp 0.700 vs urllib3 1.000).
2. **Dosya yolu header'ı urllib3'e de yarıyor** (GoldPrec 0.704 → 0.917, %+30)
   ve recall'a zarar vermiyor. → **Düzeltme üç projeye de uygulanmalı**,
   PayApp'e özel tutulmamalı. (Jüri puanına urllib3'te etki etmesi beklenmez,
   çünkü referansları dosya adı içermiyor — ama bağlam kalitesi ölçülebilir
   biçimde artıyor.)

> **GoldPrec karşılaştırma uyarısı:** GoldPrec@10 *dosya* granülerliğinde.
> urllib3'te cevapların neredeyse tamamı tek büyük dosyada (`retry.py`)
> toplandığı için bu metrik orada doğal olarak yüksek çıkar. Projeler arası
> **mutlak** GoldPrec karşılaştırması yapılmamalı; proje *içi* önce/sonra
> karşılaştırması geçerli.

**urllib3 korpus kapsamı geriye dönük tespit edildi.** Kapsam kaydedilmemiş
olduğu için, loglanan `retrieved_contexts` parçaları diskteki dosyalara geri
eşlendi (PayApp'te kullanılan aynı köken tekniği): 78 parçanın 74'ü eşleşti ve
**hepsi `src/` altından; `test/` altından SIFIR parça** geldi. Yani yayınlanan
urllib3 koşusu yalnızca kaynak ağacını indekslemiş — depo kökü indekslenmiş
olsaydı korpusun neredeyse yarısı test olurdu (82 `.py`'nin 39'u `test/`
altında). Dolayısıyla §7'deki yeni Python test filtresi (`test_*`, `*_test.py`,
`conftest.py`) urllib3 için **davranış değiştirmiyor**; yalnızca depo kökü
indekslenirse diye konulmuş bir emniyet. Getirim dağılımı da ölçülen Recall@10
= 1.000 ile tutarlı: 74 parçanın 47'si `retry.py`, 16'sı `connectionpool.py`.

**Kubernetes için Recall@k hesaplanamadı:** korpus diskte yok ve koşuda
kullanılan `INCLUDE_SUBDIRS` kapsamı hiçbir yere kaydedilmemiş. (Aynı köken
tekniği Kubernetes için de uygulanabilir ama ~1 GB'lık depo klonu gerektirir ve
soru seti `staging/src/k8s.io/...` ile `pkg/registry/flowcontrol/...` gibi
birbirinden uzak ağaçlara dağılıyor.) Bu başlı başına bir yeniden-üretilebilirlik
açığı — sonuç CSV'lerinin yanına korpus kapsamı (kök yol, subdirs, dosya sayısı,
commit SHA) yazılmalı; §7'deki 14 numaralı düzeltme bunu yapıyor.

---

## 9. Uçtan uca doğrulama (adım 9)

### 9.1 Retrieval tarafı — TAMAMLANDI ve doğrulandı

§8.1'deki tablo deponun kendi kodu ile uçtan uca alındı (gerçek
`ParentDocumentRetriever` + Chroma, pinlenmiş korpus, 20 soru):
**Recall@10 0.700 → 0.900, GoldPrec@10 0.170 → 0.367, MRR 0.453 → 0.607,
altın dosya adının bağlamda görünürlüğü %0 → %90.**

Düzeneğin güvenilirliği iki bağımsız yolla doğrulandı:
* Numpy kosinüs düzeneği, yayınlanan koşuyu birebir yeniden üretti
  (Recall@10 = 0.750 ve **20/20 soruda aynı isabet örüntüsü**).
* Gerçek pipeline, numpy düzeneğiyle aynı sonucu verdi (0.900 / 0.367 vs
  0.900 / 0.368).

### 9.2 Üretim tarafı — 5 soruluk alt küme, gerçek pipeline, uçtan uca

Alt küme: **Q1, Q3, Q11** (yayınlanan koşunun kaçırdıkları — Q11 görevde anılan
`TrustedUtcNow` vakası) + **Q17, Q20** (regresyon nöbetçisi).
Üretici: `qwen2.5-coder:7b`. Korpus: pinlenmiş snapshot. Her iki arm deponun
gerçek kodunu koşuyor; BEFORE arm'ı yayınlanan davranışı birebir taklit ediyor
(`_format_docs` yalnızca `page_content`, header yok, parent 1500/200, iskelet
dahil, eski vanilla prompt).

| Soru | ÖNCE altın getirildi | SONRA altın getirildi | ÖNCE dosya adı görünür | SONRA dosya adı görünür |
|---|---|---|---|---|
| Q1 (MVVM klasörü) | hayır | hayır | hayır | hayır |
| Q3 (PaymentRequest / Group) | hayır | **evet** | hayır | **evet** |
| **Q11 (`TrustedUtcNow`)** | hayır | **evet** | hayır | **evet** |
| Q17 (InputValidator) | evet | evet | **hayır** | **evet** |
| Q20 (MauiProgram DI) | evet | evet | **hayır** | **evet** |
| **Toplam** | **2/5** | **4/5** | **0/5** | **4/5** |

**Q11 — görevde özellikle anılan vaka — tek başına tüm teşhisi doğruluyor:**

*ÖNCE* (getirilen dosyalar: `Platforms/Android/MainActivity.cs`,
`Platforms/Android/MainApplication.cs`, `Platforms/MacCatalyst/Program.cs`,
`Platforms/Windows/App.xaml.cs`, `MainPage.xaml.cs`, `AppShell.xaml.cs`):
> "I cannot find this information in the provided codebase."

*SONRA* (getirilen dosyalar: **`Services/FirebaseService.cs`**,
`Services/ExpenseManager.cs`, `ViewModels/PendingApprovalsViewModel.cs` …):
> "PayApp automatically approves an expense that has been pending for too long
> by checking the time elapsed since the expense was created using
> `FirebaseService.TrustedUtcNow`, which is synchronized with the server time,
> not the device clock. If the elapsed time is 12 hours or more, the expense is
> automatically approved."

Yani ÖNCE koşusunda modelin top-10'u **tamamen MAUI şablon iskeletiyle dolmuş**
(§2'deki hub etkisi) ve model doğru biçimde "bulamıyorum" demiş. SONRA
doğru dosyayı getiriyor ve doğru tanımlayıcıyı (`TrustedUtcNow`), doğru eşiği
(12 saat) ve doğru gerekçeyi (sunucu saati, cihaz saati değil) veriyor.

**Q20 — sadece isimlendirme değil, DOĞRULUK kazancı.** Bu soruda altın dosya
(`MauiProgram.cs`) iki arm'da da getirilmişti, ama getirilen *parça* farklıydı:

*ÖNCE* (parent 1500, header yok) — **ters cevap:**
> "In `MauiProgram.cs`, the following services are registered as singletons:
> `LoginPage`, `GroupSelectionPage`, `CreateGroupPage`, `JoinGroupPage`,
> `AddExpensePage` …"

*SONRA* (parent 800 + header) — **referansla birebir:**
> "singletons: `FirebaseService`, `SessionContext`, `NotificationService`,
> `AdService`. The following registrations are transient: `LoginViewModel`,
> `GroupSelectionViewModel` …"

Referans: *"FirebaseService, SessionContext, NotificationService and AdService
are registered with AddSingleton. ExpenseManager, every ViewModel … and every
Page … are registered with AddTransient."* Yani ÖNCE arm'ı singleton/transient
ayrımını **tam tersine** söylemiş. Doğru dosya getirildiği hâlde yanlış cevap:
1500 karakterlik parent, `MauiProgram.cs`'in yanlış bölümünü (Page kayıtları)
getirmişti. Bu, §3'teki parent-boyutu düşürmenin ve §6.4'teki rank
duyarlılığının somut karşılığı — **dosya adı meselesinden bağımsız bir
doğruluk kazancı.**

**Q17 ise kök nedenin ikinci yarısını ama aynı zamanda SINIRINI gösteriyor:**
ÖNCE arm'ı sınıf adını (`InputValidator`) ve namespace'i (`PayApp.Services`)
söylemiş ama dosya yolunu söyleyememiş; SONRA arm'ı `Services/InputValidator.cs`
yolunu tam veriyor. **Ancak jüri ÖNCE cevabına da 5 verdi** — yani yerel 7B
hakem, sınıf adını dosya adına denk saydı ve rubriğin dosya-adı bileşenini
burada SIKI uygulamadı.

> **Buradan çıkan dürüst uyarı:** §5.2'deki "RAG dosya adı bileşeninde
> vanilla'ya göre sıfır avantaj sağlıyor" ölçümü *toplamda* geçerli (altın
> dosya adlarının yalnızca %6.7'si kurtarılıyordu, vanilla ile aynı), ama
> **hakemin bu bileşeni ne kadar sıkı uyguladığı soru bazında değişiyor.**
> Dolayısıyla jüri puanındaki iyileşmenin bir kısmı isimlendirmeden, bir kısmı
> da Q20'deki gibi gerçek doğruluk kazancından geliyor; ikisinin payı bu alt
> kümede ayrıştırılamaz.

**Dürüstçe: her şey tek yönde değil.** Q3'te ÖNCE arm'ı altın dosyaları
getirmediği hâlde doğru cevap vermişti (`PaymentRequest`, `PendingPayments`,
`Group.cs` — kısmi bağlam + genel çıkarımla); SONRA arm'ı `Models/Group.cs`'i
getirdi ama cevabında `PendingPayments` adını düşürdü. Q1 ise iki arm'da da
altın dosyaları getiremedi. Tek bir model ve 5 soruda bunlar beklenen
varyans — asıl sinyal 2/5 → 4/5 ve 0/5 → 4/5.

### 9.3 Jüri puanı — önce/sonra (aynı rubrik, `evaluation/judge_eval.py`)

Üretici `qwen2.5-coder:7b`; **iki hakem** (biri kendisi, biri bağımsız).
Aynı hakem her iki arm'a uygulandığı için hakem-kayırması karşılaştırmada
sadeleşiyor.

| Hakem | Arm | RAG (1-5) | Vanilla (1-5) | RAG − Vanilla | altın hit |
|---|---|---|---|---|---|
| qwen2.5-coder:7b | ÖNCE | 3.40 | 2.80 | +0.60 | %40 |
| qwen2.5-coder:7b | SONRA | **4.40** | 3.40 | **+1.00** | %80 |
| llama3:latest | ÖNCE | 3.40 | 3.40 | +0.00 | %40 |
| llama3:latest | SONRA | **5.00** | 4.00 | **+1.00** | %80 |
| **İKİ HAKEM ORT.** | **ÖNCE** | **3.40** | 3.10 | **+0.30** | %40 |
| **İKİ HAKEM ORT.** | **SONRA** | **4.70** | 3.70 | **+1.00** | %80 |

**İki hakem bağımsız olarak aynı sonuca varıyor: RAG'ın vanilla'ya üstünlüğü
+1.00'a çıkıyor.** Ayrıca RAG koşulunun "cannot find" reddetme oranı
**%20 → %0**, altın dosya adının bağlamda görünürlüğü **%0 → %80**.

Dikkat çekici: ÖNCE koşusunda **llama3 hakemi için RAG ile vanilla arasında
hiç fark yoktu (3.40 vs 3.40, +0.00)** — yani "PayApp'te RAG işe yaramıyor"
görüntüsü bağımsız hakemde daha da belirgindi. Düzeltmeden sonra aynı hakem
+1.00 fark ölçüyor.

Soru bazında RAG puanı (iki hakem ortalaması):

| Soru | ÖNCE | SONRA | fark | altın hit ÖNCE→SONRA |
|---|---|---|---|---|
| Q1 (MVVM klasörü) | 5.00 | 4.50 | −0.50 | hayır → hayır |
| Q3 (PaymentRequest) | 5.00 | 5.00 | ±0.00 | hayır → **evet** |
| **Q11 (`TrustedUtcNow`)** | **1.00** | **5.00** | **+4.00** | hayır → **evet** |
| Q17 (InputValidator) | 5.00 | 4.50 | −0.50 | evet → evet |
| **Q20 (MauiProgram DI)** | **1.00** | **4.50** | **+3.50** | evet → evet |

**Okunuşu — iyileşme ortalamayı kaydırmaktan değil, iki tam başarısızlığı
onarmaktan geliyor.** Zaten doğru cevaplanan üç soru 5.00 → 4.50 bandında
hafifçe geriliyor (gürültü; n=2 hakem), **tamamen başarısız olan iki soru
1.00'dan 4.50-5.00'a çıkıyor.** Bu, kusurun "her şeyi biraz bozan" değil
"bazı soruları tamamen kaybeden" bir kusur olduğu teşhisiyle (§6.4: kısmi
getirim → reddetme) birebir tutarlı. Q11 retrieval'in onarılmasıyla, Q20 ise
doğru dosyanın doğru parçasının getirilmesiyle düzeldi.

**Vanilla da yükseldi (3.10 → 3.70)** — §7'deki 8 ve 9 numaralı prompt
düzeltmeleri yüzünden. `qwen2.5-coder`'ın PayApp vanilla reddetme oranı zaten
%0 olduğu için buradaki kazanç reddetme yasağından değil, **uzunluk bütçesinin
eşitlenmesinden** geliyor. §6.1'deki reddetme düzeltmesinin RAG avantajını
KÜÇÜLTME etkisi yalnızca `deepseek-coder` için geçerliydi ve o model kurulu
olmadığı için bu alt kümede hiç görünmüyor — yani **buradaki +0.30 → +1.00
artışı, deepseek dahil edildiğinde bu kadar büyük olmayabilir.**

> **§12.5 notu:** Bu ölçüm MiniLM ile yapıldı. bge-base eklendiğinde aynı
> dilim (qwen üretici, aynı 2 hakem, aynı 5 soru) **+0.30** veriyor: bge Q3 ve
> Q11'in altın dosyalarını top-10'dan düşürüyor.

**İki sınırlama:**
1. **Tek üretici model (`qwen2.5-coder:7b`).** CPU-only makinede ölçülen hız
   ~2-10 dk/soru-çifti olduğu için iki model × iki arm bu oturumda bitmiyordu;
   alt küme bilinçli olarak tek modele indirildi.
2. **`deepseek-coder:6.7b` yerel Ollama'dan silinmiş** (yalnızca
   `qwen2.5-coder:7b` ve `llama3:latest` kurulu), dolayısıyla §6.1'deki
   vanilla-reddetme düzeltmesi — ki en çok o modeli etkiliyor — hiç
   doğrulanamadı. Tam koşu öncesi `ollama pull deepseek-coder:6.7b` şart.

---

## 10. Tam yeniden koşunun maliyeti (ölçülmüş)

Makine **yalnızca CPU** (torch 2.11.0+cpu, CUDA yok, Intel Iris Xe iGPU,
20 iş parçacığı). Maliyet, yayınlanan koşuların kendi `*_latency_s`
sütunlarından ve `pipeline.log`'dan çıkarıldı:

| Aşama | Maliyet | Not |
|---|---|---|
| **Üretim** (3 proje × 3 model × 2 koşul = 336 cevap) | **~35 dakika** | RAG 6–10 s, vanilla 2.5–6.4 s / soru |
| **Jüri** (168 satır × 2 cevap × 3 hakem = 1008 çağrı) | **~5.6 saat** | ~20 s/çağrı (2026-09-02 log'u) |
| **RAGAS**, tek hakem (9 proje×model çifti) | **6.5–8.2 saat** | 43–55 dk/çift (pipeline.log) |
| **RAGAS**, 3-hakem ensemble | 19–25 saat | |
| **GENEL TOPLAM** | **~14 saat** (tek hakem) / **~28 saat** (ensemble) | |

> **UYARI — bu tablo yayınlanan koşuların latency'lerine dayanıyor ve o koşular
> bu makinede yapılmamış olabilir.** Kodda Kaggle/Colab'a özgü düzeltmeler var
> (`/kaggle/working`, torch 2.10 dairesel import yaması, `EMBED_DEVICE=auto`),
> yani loglanan 6–10 s/sorgu değerleri büyük olasılıkla GPU'lu bir ortamdan.
> Bu makinede (CPU-only) alt küme doğrulaması sırasında ölçülen gerçek hız
> **~68 s/soru-çifti**, yani loglanan ~15 s/çiftin **~4.5 katı yavaş**.
> Yukarıdaki süreleri bu makine için **4–5 ile çarpın**: üretim ~35 dk değil
> **~2.5-3 saat**, genel toplam tek hakemle **~14 saat değil 2-3 gün**.
> **Pratik sonuç: tam koşu Kaggle/Colab GPU'sunda yapılmalı, bu makinede
> yalnızca retrieval-only ölçümleri (saniyeler-dakikalar) koşulmalı.**

**Kritik tasarruf — `context_precision` üretici modelden BAĞIMSIZ.** RAGAS'ın
context_precision'ı yalnızca `user_input`, `retrieved_contexts` ve `reference`
kullanır; `response`'u kullanmaz. §6.5'te gösterildiği gibi üç üretici model
için değerler birebir aynı çıkıyor — çünkü aynı şey üç kez hesaplanıyor.
**Proje başına bir kez hesaplamak yeterli: 9 çift yerine 3 → RAGAS maliyeti
~3× düşer (~2.5 saate).** `faithfulness` ve `answer_relevancy` cevaba bağlı
olduğu için model başına hesaplanmaya devam etmeli.

---

## 11. Tavsiye

*(§9'daki doğrulama sonuçlarıyla birlikte okunmalı)*

**Tam yeniden koşu DEĞER — ama yalnızca aşağıdaki koşullarla.**

Gerekçe üç kattan oluşuyor:

1. **Kusur bir ölçüm hatası, "RAG işe yaramadı" bulgusu değil.** Mevcut PayApp
   sayıları yayınlanabilir değil çünkü RAG koşulu, rubriğin soruların %75'inde
   geçerli olan bir bileşenini kazanamayacak biçimde sakatlanmıştı (§5).
2. **Retrieval tarafı ölçülerek düzeldi** (§8.1, gerçek pipeline):
   Recall@10 0.700 → 0.900, GoldPrec@10 2.2×, MRR 0.453 → 0.607, altın dosya
   adının bağlamda görünürlüğü %0 → %90.
3. **Üretim+jüri tarafı alt kümede doğrulandı** (§9.2-9.3, iki hakem):
   altın getirim 2/5 → 4/5, jüri RAG 3.40 → 4.70, RAG−vanilla +0.30 → +1.00,
   reddetme %20 → %0. `TrustedUtcNow` sorusu jüri 1.00 → 5.00; Q20'de
   singleton/transient ayrımı ters cevaplanmışken referansla birebir uyumlu
   hâle geldi (jüri 1.00 → 4.50). İyileşme ortalamayı kaydırmaktan değil,
   **tamamen başarısız iki soruyu onarmaktan** geliyor.

Ancak:

1. **PayApp'i bir commit'e sabitle** (§2 sonu). Şu an tek yeniden-üretilemeyen
   korpus; 3 takipsiz dosya oturum sırasında geldi.
2. **`deepseek-coder:6.7b`'yi geri kur.** Üç modelin üçü olmadan
   karşılaştırma tamamlanmaz ve §6.1 düzeltmesi en çok onu etkiliyor.
3. **Embedding'i `BAAI/bge-base-en-v1.5`'e al — ÜÇ PROJEDE DE.** (Bu madde
   2026-10-24'te tersine çevrildi; eski hâli "MiniLM'de bırak" diyordu ve
   §4.2'deki sakat ablasyona dayanıyordu.) Gerçek pipeline'da ölçülen kazanç
   Recall@10 0.600 -> 0.800, GoldPrec 0.230 -> 0.311, MRR 0.386 -> 0.596;
   bedeli yalnızca ~3.5x yavaş indeksleme. Talimat öneki otomatik uygulanıyor
   (`EMBED_PREFIX_REGISTRY`). `snowflake-arctic-embed` atıf verilen çalışmanın
   en iyi modeli olsa da BİZDE daha kötü ölçüldü — benimsenmedi (§4.3).
4. **Hibrit BM25'i kapalı tut** (§8).
5. **Makalede üç şeyi açıkça yaz:** (a) soru setlerinin tür olarak farklı
   olduğu (§5.3), (b) vanilla taban çizgisi düzeltmesinin RAG avantajını
   küçülttüğü ve eski sayıların şişik olduğu (§6.1), (c) ROUGE-L'nin uzunluk
   konfaundu nedeniyle ikincil metrik sayılması gerektiği (§6.3).

### 11.1 Aşamalı koşu planı (maliyeti 28 saatten ~9 saate indirir)

§10'daki ölçümler, pahalı olanın üretim değil **değerlendirme** olduğunu
gösteriyor. Sıra şu olmalı:

| Aşama | Süre | Karar noktası |
|---|---|---|
| **A.** Üretimi üç projede yeniden koş (`--eval none`) | ~35 dk | Ucuz; koşulsuz yap |
| **B.** Retrieval-only Recall@k'i üç projede ölç | ~5 dk | §8/§8.1 düzeyinde iyileşme var mı? |
| **C.** Tek hakemle (qwen) jüri puanı | ~1.9 sa | PayApp'te RAG ≥ vanilla'ya döndü mü? |
| **D.** `context_precision`, proje başına **bir kez** | ~0.8 sa | §10'daki 3× tasarruf |
| **E.** `faithfulness` + `answer_relevancy`, model başına | ~4 sa | yanlış-sıfır koruması aktif |
| **F.** Hakem-kayırma için 3 hakemi tamamla | +3.7 sa | yalnızca C olumluysa |

**A + B + C ≈ 2.5 saat** ve "düzeltme işe yaradı mı" sorusunu tek başına
cevaplıyor. Tam RAGAS setine (D+E+F) ancak C olumluysa girilmeli.

**Beklenti konusunda dürüst olmak gerekirse:** PayApp'te RAG'ın vanilla'ya
üstünlüğü düzeltmelerden sonra da diğer iki projeden **daha küçük** kalabilir.
Üç bağımsız neden: (i) soru setinin %35'i soruda zaten dosya adı veriyor, bu da
vanilla'ya ipucu sağlıyor; (ii) referanslar daha uzun (48 vs 14–22 kelime), bu
da tam isabeti zorlaştırıyor; (iii) MVVM/MAUI konvansiyonları modellerin
ön-eğitiminde iyi temsil edildiği için vanilla "iş mantığı ViewModels/'de"
türü sorulara retrieval olmadan makul cevap verebiliyor — Kubernetes'in
`flowcontrol` iç API'si veya urllib3'ün `Retry` sabitleri için bu geçerli değil.
Yani **"küçük ölçekli, iyi bilinen mimarili projelerde RAG'ın marjinal faydası
azalır" bulgusu düzeltmelerden sonra da geçerli ve ilginç kalabilir** — ama
artık bir pipeline kusurunun gölgesinde değil, temiz bir ölçümle söylenebilir.

---

## 12. Kombine doğrulama — yedi düzeltme BİRLİKTE, üç projede (2026-10-26/27)

**Amaç:** §4–§9'daki düzeltmeler (path-header, parent 800/100, MAUI iskelet
dışlama, vanilla reddetme yasağı, uzunluk bütçesi eşitleme, faithfulness
yanlış-sıfır koruması, bge-base-en-v1.5 + asimetrik önek) şimdiye kadar hep
**ayrı ayrı** test edilmişti. Bu bölüm hepsini aynı anda, deponun kendi kodu ile
(`load_code_files` → `create_parent_document_retriever` → `_format_docs` →
`RAG_PROMPT_TEMPLATE`/`VANILLA_PROMPT_TEMPLATE` → `judge_eval._score_one`,
`ragas_eval.evaluate_with_ragas`) üç projede küçük ölçekte koşturur. Tam koşu
öncesi go/no-go kapısıdır.

Betikler ve ham çıktılar: `validation/combined_2026-10-26/` (`combined.py`,
`judge45.py`, `analyze45.py`, `cp_validity.py`, `van_ablate.py`,
`van_sysfix.py`, `ragas45.py`, `gen_*.jsonl`, `judged45.jsonl`, `retr_*.json`).

### 12.0 Pinlenmiş korpuslar (yeniden-üretilebilirlik açıkları kapatıldı)

| proje | kaynak | commit SHA | kapsam | dosya | child / parent | manifest |
|---|---|---|---|---|---|---|
| PayApp | yerel depo, `main` | **`4acb12b58e1c2061494fc0c1508bbe7058bba16e`** | depo kökü (`Platforms/`, `Properties/` hariç) | 87 | 2854 / 902 | `manifests/corpus_manifest_payapp.json` |
| Kubernetes | github.com/kubernetes/kubernetes, tag **v1.32.0** (tag nesnesi `7e247d1a…`) | **`70d3cc986aa8221cd1dfb1121852688902d3bf53`** | sparse checkout, 5 alt ağaç (aşağıda) | 87 | 4373 / 1359 | `manifests/corpus_manifest_kubernetes.json` |
| urllib3 | github.com/urllib3/urllib3 (etiketsiz `main`) | **`8883fd900057ee65f553586389ecd70269f05e04`** | `src/` | 34 | 2512 / 788 | `manifests/corpus_manifest_urllib3.json` |

Üçünde de `git_dirty: false`.

* **PayApp:** 87 dosyalık çalışma ağacı (22 değiştirilmiş + 10 takipsiz dosya)
  `4acb12b` olarak commit'lendi. Bu commit'ten önceki hiçbir PayApp ölçümü
  (§2–§9 dahil) resmi değildir.
* **Kubernetes:** Önceki raporda kullanılan kapsam hiçbir yere yazılmamıştı
  (§8.2). Soru setinin anahtar tanımlayıcılarından kapsam yeniden çıkarıldı:
  `pkg/apis/flowcontrol`, `pkg/registry/flowcontrol`,
  `staging/src/k8s.io/api/flowcontrol`,
  `staging/src/k8s.io/apiserver/pkg/apis/flowcontrol`,
  `staging/src/k8s.io/apiserver/pkg/util/flowcontrol`.
  **Doğrulama:** yayınlanan koşunun 117 benzersiz `retrieved_context`'inin
  **117'si** bu v1.32.0 kapsamında birebir bulundu, hiçbiri test dosyasından
  değil. Bu, kapsamın en az yayınlanan koşununki kadar geniş olduğunu gösterir;
  daha dar bir alt kümeyle birebir aynı olduğunu **kanıtlamaz** (getirilmemiş
  dosyalar görünmez).
* **urllib3:** §8.2'deki ölçümün yapıldığı SHA'nın aynısı; kalıcı konuma
  (`Desktop/corpora/urllib3`) klonlandı.
* Kubernetes ve urllib3 soru setleri depoda yoktu; yayınlanan CSV'lerden
  `queries/kubernetes.csv` (24) ve `queries/urllib3.csv` (12) olarak çıkarıldı.
  Yayınlanan PayApp referansları ile güncel `queries/payapp.csv` **birebir
  aynı** (20/20; git farkı yalnızca biçimsel).
* `deepseek-coder:6.7b` `ollama list`'te yoktu → `ollama pull` ile kuruldu
  (ID `ce298d984115`).

**Hâlâ açık bir manifest kusuru:** `compare_models.py` manifesti her projede
aynı dosyaya (`corpus_manifest.json`) yazıyor; üç proje aynı dizinde art arda
koşulursa ilk ikisinin kaydı ezilir. Tam koşuda her proje ayrı dizinde
koşulmalı veya dosya adı proje adını içermeli.

### 12.1 Etkileşim kontrolleri — düzeltmeler birbirini bozuyor mu?

| kontrol | PayApp | Kubernetes | urllib3 | sonuç |
|---|---|---|---|---|
| child'larda yol header'ı | 2854/2854 | 4373/4373 | 2512/2512 | ✓ |
| parent'larda yol header'ı | 902/902 | 1359/1359 | 788/788 | ✓ |
| saklanan metinde sorgu öneki (`Represent this…`) | 0 | 0 | 0 | ✓ önek yalnız gömme girdisinde |
| en uzun parent (header hariç, karakter) | 796 | 799 | 797 | ✓ ≤ 800 |
| `Platforms/`, `Properties/` dosyası korpusta | 0 | 0 | 0 | ✓ |
| bağlamda çift yol satırı (`// file:` + `[n] FILE:`) | yok | yok | yok | ✓ `format_docs_list` header'ı soyuyor |
| Ollama prompt kırpması (üretim aşaması) | 0 | 0 | 0 | ✓ (aşağıya bkz.) |
| altın dosya adı bağlamda görünür (seçilen 5 soru) | 2/5 | 4/5 | 5/5 | getirimle birebir aynı |

**Yeni risk — Ollama bağlam penceresi.** Bu makinedeki Ollama (0.40.11)
modeli `n_ctx = 4096` ile yüklüyor ve aşan prompt'ları **baştan** kırpıyor
(sunucu logu: `truncating input prompt limit=2050 prompt=5841`). İğne testi:
2841 token'da prompt başındaki iğne bulunuyor, 5841 token'da kayboluyor,
`num_ctx=8192` ile geri geliyor. RAG prompt'unda talimatlar ve en üst
sıradaki parçalar **baştadır**; kırpma sessizce en iyi bağlamı ve "cannot find"
kuralını silerdi. Bu koşuda RAG prompt'ları en fazla **2281 token** (ortalama
PayApp 1344, Kubernetes 1662, urllib3 1562; dedup sonrası 6–10 parent) —
sınırın %56'sı; bu koşuya ait kırpma kaydı **0** (logdaki tek iki kayıt
bilerek yapılan iğne testleri). Önceki oturumun 82 log kaydının hepsi
`truncated = 0`, en büyüğü 3661 token. **Ancak parent 1500 ile yayınlanan
koşularda (Kaggle/Colab, farklı Ollama sürümü, log yok) kırpma olup olmadığı
doğrulanamıyor.** Tam koşuda `num_ctx` açıkça verilmeli (ör. 8192) ve
`prompt_eval_count` kaydedilmeli.

### 12.2 Retrieval-only — üç proje, iki embedding kolu, aynı pipeline

Gerçek `ParentDocumentRetriever` + Chroma, k=10. bge kolunda tüm düzeltmeler
açık; MiniLM kolunda **yalnızca** `LOCAL_EMBEDDING_MODEL` farklı (header,
800/100, iskelet dışlama aynı) — yani kollar arası fark yalnız embedding'e
aittir.

| proje | n | embedding | Recall@10 | GoldPrec@10 | MRR | AllGold@10 | kaçırılan | indeksleme (CPU) |
|---|---|---|---|---|---|---|---|---|
| PayApp | 20 | all-MiniLM-L6-v2 | **0.850** | 0.370 | 0.563 | **0.683** | 1, 8, 9 | 110 s |
| PayApp | 20 | **bge-base + önek** | 0.750 | 0.371 | **0.604** | 0.600 | 1, 3, 9, 10, 11 | 554 s |
| Kubernetes | 24 | all-MiniLM-L6-v2 | 0.833 | **0.357** | 0.637 | 0.773 | 9, 10, 12, 21 | 152 s |
| Kubernetes | 24 | **bge-base + önek** | 0.833 | 0.303 | **0.668** | **0.796** | 2, 5, 10, 11 | 607 s |
| urllib3 | 12 | all-MiniLM-L6-v2 | 1.000 | **0.911** | 0.958 | 0.958 | — | 100 s |
| urllib3 | 12 | **bge-base + önek** | **1.000** | 0.866 | **1.000** | 0.958 | — | 308–564 s |

Altın etiketler: PayApp için §8/§9'da kullanılan elle etiketlenmiş 20 soru;
urllib3 için §8.2 ile aynı (Q1–11 `retry.py`, Q12 `connectionpool.py` +
`retry.py`); **Kubernetes için ilk kez** — her sorunun anahtar tanımlayıcısının
*tanımlandığı* dosya(lar), grep ile (`_test.go` hariç; birden çok API
sürümünde tanımlıysa hepsi kabul, `combined.py:K8S_GOLD`). Kubernetes'in
önceki bir retrieval ölçümü olmadığı için karşılaştırma tabanı aynı koşudaki
MiniLM kolu.

**Okuma:**

* **urllib3 — bozulma yok.** Recall@10 **1.000** korunuyor (§8.2'nin
  1.000'ının altına düşmedi), MRR 0.958 → 1.000. GoldPrec 0.911 → 0.866 hafif
  düşüyor (§8.2 numpy düzeneği MiniLM ile 0.917 vermişti).
* **Kubernetes — recall eşit, kaçırılan sorular farklı.** İki kol da 20/24;
  bge K9, K12, K21'i kazanıyor, K2, K5, K11'i kaybediyor. MRR +0.031, AllGold
  +0.023, **GoldPrec −0.054**. Net: ne açık iyileşme ne gerileme.
* **PayApp — bge recall'u DÜŞÜRÜYOR.** Elle etiketli 20 soruda 0.850 → 0.750:
  bge **Q3, Q10, Q11**'i kaybediyor (MiniLM'de rank 5, 5, 4), yalnız Q8'i
  kazanıyor (rank 4). MRR yükseliyor (0.563 → 0.604) çünkü bulduğu sorularda
  altın dosyayı daha üste koyuyor (Q13: 7 → 1, Q19: 8 → 1). **Q3 ve Q11 tam
  olarak §9.2'nin "onarılan" vitrin soruları** (`TrustedUtcNow` = Q11).

### 12.3 §4.4'teki embedding kazancı altın-etiketleme hatasına duyarlı — DÜZELTME

§4.3–4.4'teki "MiniLM → bge: Recall@10 0.600 → 0.800" sonucu bu koşuda
**birebir yeniden üretiliyor** (aynı protokolle 0.600/0.230/0.386/0.533 ve
0.800/0.311/0.596/0.628) — pipeline deterministik, korpus aynı. Ama o ölçüm
altın etiketleri `expected_answer` metnindeki dosya adlarından regex ile
türeten `gold.py`'ye dayanıyordu ve bu regex'in **somut hataları** var:

* `\b([A-Za-z0-9_]+\.(?:cs|xaml|xml))\b`, `AppShell.xaml.cs`'i `AppShell.xaml`
  olarak yakalıyor (`\b` iki uzantı arasındaki noktada eşleşiyor). Q10'un
  referansı açıkça "It appears in AppShell.xaml.cs" diyor; `gold.py` altını
  `AppShell.xaml` yapıyor. Q1 (`WalletPage.xaml.cs` → `.xaml`) ve Q6
  (`App.xaml.cs` → `App.xaml` **ve korpus dışı** `Platforms/Windows/App.xaml`)
  aynı hatadan.
* Referansta uzantılı dosya adı geçmeyen 5 soru (Q14, 15, 16, 18, 19) hiç
  ölçülmüyor.

Aynı iki koşu, dört protokolle:

| altın protokol | n | MiniLM R@10 / GoldPrec / MRR / AllGold | bge R@10 / GoldPrec / MRR / AllGold | bge − MiniLM recall |
|---|---|---|---|---|
| `gold.py` (§4.4, hatalı regex) | 15 | 0.600 / 0.230 / 0.386 / 0.533 | 0.800 / 0.311 / 0.596 / 0.628 | **+0.200** |
| regex düzeltilmiş (`.xaml.cs` ayrı, korpus dışı atılır) | 15 | 0.600 / 0.230 / 0.382 / 0.522 | 0.667 / 0.292 / 0.522 / 0.522 | +0.067 |
| elle etiket (§8/§9) | 20 | 0.850 / 0.370 / 0.563 / 0.683 | 0.750 / 0.371 / 0.604 / 0.600 | **−0.100** |
| elle ∪ düzeltilmiş regex | 20 | 0.850 / 0.380 / 0.575 / 0.671 | 0.850 / 0.420 / 0.692 / 0.642 | ±0.000 |

**Dürüst sonuç:** bge'nin PayApp'te **recall** üzerindeki etkisi etiketlemeye
göre −0.100 ile +0.200 arasında değişiyor ve n=15–20'de gürültüden
ayrışmıyor. **Protokolden bağımsız tek tutarlı bulgu MRR artışı**
(PayApp +0.041 … +0.210; Kubernetes +0.031; urllib3 +0.042). §0 ve §4'teki
"Recall@10 0.600 → 0.800" ifadesi bu nedenle **abartılı**: recall kazancı
büyük ölçüde etiket hatasından, MRR kazancı gerçek. Embedding seçimine tam
koşudan ÖNCE, **önceden sabitlenmiş tek bir altın etiket setiyle** yeniden
karar verilmeli (12.9).

### 12.4 Üretim + jüri — 45 soru-cevap çifti

Tasarım: proje başına 5 soru × 3 üretici (`qwen2.5-coder:7b`, `llama3:latest`,
`deepseek-coder:6.7b`) × {RAG, vanilla} = 90 cevap; **2 hakem**
(`qwen2.5-coder:7b`, `llama3:latest`) × 90 = 180 puan; depo rubriği. Hakem
ayrıştırma hatası **0**; hakemler arası uyum r = 0.88 (RAG), 0.77 (vanilla).

Soru seçimi — her projede **3 eski başarısızlık + 2 nöbetçi**: PayApp Q1, Q3,
Q11, Q17, Q20 (§9 ile aynı); Kubernetes K2, K12, K18 (eski RAG 1.00–1.33) +
K6, K20 (eski 5.00 / 4.83; beş farklı alt ağaç); urllib3 U1, U4, U12 (eski
1.33–2.00) + U5, U8. Kubernetes ve urllib3'te daha önce hiç küçük-ölçek üretim
doğrulaması yapılmamıştı.

**Karşılaştırma tabanı ("ESKİ"):** yayınlanan `results_evaluated` CSV'leri,
**aynı 5 soru, aynı 3 üretici, aynı 2 hakem** — yalnız pipeline farklı.
(Yayınlanan koşunun deepseek hakemi burada dışarıda.)

| proje | ESKİ RAG | ESKİ vanilla | **ESKİ fark** | YENİ RAG | YENİ vanilla | **YENİ fark** | RAG ret ESKİ→YENİ | vanilla ret ESKİ→YENİ |
|---|---|---|---|---|---|---|---|---|
| PayApp | 3.067 | 2.667 | **+0.400** | 3.567 | 3.000 | **+0.567** | %20 → %27 | %20 → %27 |
| Kubernetes | 2.633 | 1.500 | **+1.133** | 3.067 | 1.633 | **+1.433** | %53 → %13 | %33 → %33 |
| urllib3 | 2.933 | 1.967 | **+0.967** | 4.633 | 2.467 | **+2.167** | %20 → %7 | %0 → %13 |

(n = 30 puan/proje/koşul; ret = `is_noncommittal` regex'i, puan satırı başına.)

Proje × model (2 hakem ortalaması):

| proje | model | ESKİ RAG / van / fark | YENİ RAG / van / fark |
|---|---|---|---|
| PayApp | qwen2.5-coder | 2.5 / 3.0 / −0.5 | 4.1 / 3.8 / +0.3 |
| PayApp | llama3 | 3.3 / 3.3 / 0.0 | 3.6 / 3.0 / +0.6 |
| PayApp | deepseek-coder | 3.4 / 1.7 / +1.7 | 3.0 / 2.2 / +0.8 |
| Kubernetes | qwen2.5-coder | 2.6 / 2.0 / +0.6 | 3.3 / 1.8 / +1.5 |
| Kubernetes | llama3 | 2.6 / 1.5 / +1.1 | 3.1 / 2.1 / +1.0 |
| Kubernetes | deepseek-coder | 2.7 / 1.0 / +1.7 | 2.8 / 1.0 / +1.8 |
| urllib3 | qwen2.5-coder | 2.8 / 1.9 / +0.9 | 4.7 / 2.6 / +2.1 |
| urllib3 | llama3 | 2.9 / 1.8 / +1.1 | 5.0 / 2.6 / +2.4 |
| urllib3 | deepseek-coder | 3.1 / 2.2 / +0.9 | 4.2 / 2.2 / +2.0 |

Soru bazında (3 model × 2 hakem ortalaması):

| soru | ESKİ RAG | YENİ RAG | YENİ vanilla | YENİ fark | YENİ altın getirildi |
|---|---|---|---|---|---|
| PayApp Q1 | 4.83 | **3.00** | 4.50 | −1.50 | hayır |
| PayApp Q3 | 3.17 | **1.00** | 2.50 | −1.50 | hayır (3 modelin 3'ü "cannot find") |
| PayApp Q11 | 1.33 | **5.00** | 3.83 | +1.17 | hayır* |
| PayApp Q17 | 4.33 | 4.67 | 2.17 | +2.50 | evet |
| PayApp Q20 | 1.67 | **4.17** | 2.00 | +2.17 | evet |
| Kubernetes K2 | 1.00 | 1.33 | 1.17 | +0.17 | hayır |
| Kubernetes K6 | 5.00 | 5.00 | 2.17 | +2.83 | evet |
| Kubernetes K12 | 1.00 | 1.67 | 1.50 | +0.17 | evet |
| Kubernetes K18 | 1.33 | **3.50** | 1.33 | +2.17 | evet |
| Kubernetes K20 | 4.83 | **3.83** | 2.00 | +1.83 | evet |
| urllib3 U1 | 1.67 | **5.00** | 4.00 | +1.00 | evet |
| urllib3 U4 | 1.33 | **5.00** | 2.17 | +2.83 | evet |
| urllib3 U5 | 5.00 | 5.00 | 2.83 | +2.17 | evet |
| urllib3 U8 | 4.67 | 4.83 | 1.50 | +3.33 | evet |
| urllib3 U12 | 2.00 | 3.33 | 1.83 | +1.50 | evet |

\* Q11: elle etiketlenen altın `Services/FirebaseService.cs` getirilmedi; ama
getirilen `ViewModels/PendingApprovalsViewModel.cs`, referansın dediği gibi
"aynı 12 saat kuralını yansıttığı" için modeller doğru cevabı oradan kurdu.
Yani Q11'in 5.00'ı retrieval'in altın dosyayı bulmasından değil, kuralın iki
dosyada tekrarlanmasından.

### 12.5 Görevin üç sorusu

**(a) PayApp'teki kazanç embedding eklenince büyüdü mü, küçüldü mü?**
**Küçüldü** — doğrudan karşılaştırılabilir dilimde (üretici qwen2.5-coder,
hakemler qwen + llama3, aynı 5 soru):

| dilim | RAG | vanilla | RAG − vanilla | altın getirim |
|---|---|---|---|---|
| §9.3 ÖNCE (yayınlanan pipeline, MiniLM) | 3.40 | 3.10 | +0.30 | 2/5 |
| §9.3 SONRA (düzeltmeler, **MiniLM**) | 4.70 | 3.70 | **+1.00** | 4/5 |
| **§12 (düzeltmeler + bge)** | **4.10** | 3.80 | **+0.30** | **2/5** |

Hakem bazında §12: qwen hakemi +0.80, llama3 hakemi **−0.20**.

Neden: bge Q3 ve Q11'in altın dosyalarını top-10'dan düşürdü; MiniLM aynı
87-dosyalık korpusta onları rank 5 ve rank 4'te buluyor (12.2) — yani kayıp
korpus kaymasından değil, embedding'den. Q3 "cannot find" ile 1.00'a düştü;
Q11 tesadüfen (yukarıdaki dipnot) kurtuldu. Üç model birlikte alındığında
PayApp farkı +0.400 → +0.567 (yayınlanan koşuya göre küçük artış), ama bunun
içinde deepseek'in farkı +1.7 → +0.8'e **düşüyor**, qwen −0.5 → +0.3 ve llama3
0.0 → +0.6'ya **çıkıyor**. **§9.3'teki "+0.30 → +1.00" sonucu bge ile birlikte
tutmuyor.**

**(b) Kubernetes / urllib3'te beklenmedik gerileme var mı?**
**Toplamda hayır; soru bazında ve retrieval hassasiyetinde küçük gerilemeler
var.** Fark Kubernetes'te +1.133 → +1.433, urllib3'te +0.967 → +2.167; RAG
reddetme oranı %53 → %13 ve %20 → %7. urllib3'teki sıçrama (U1, U4: 1.3–1.7 →
5.00) dikkat çekici: eski koşuda da dosya düzeyinde recall 1.000'dı ama
modeller "cannot find" diyordu; şimdi doğru cevaplıyorlar. Bu kazancı hangi
düzeltmenin (parent 800, header, embedding) sağladığı bu tasarımla
**ayrıştırılamıyor**. Gerilemeler: **K20** RAG 4.83 → 3.83 (altın getirildi,
rank 1); retrieval'de Kubernetes GoldPrec 0.357 → 0.303, urllib3 0.911 → 0.866
(12.2). Önceki raporun proje toplamları (§6.1: Kubernetes +1.43, urllib3 +1.12;
3 hakem, tüm sorular) bu 5-soruluk dilimle doğrudan kıyaslanamaz; aynı-dilim
karşılaştırması yukarıdaki tablodur.

**(c) deepseek-coder'ın vanilla reddetme oranı düştü mü?**
**Hayır. Düşmedi; aynı 5 soruda arttı.**

| proje | ESKİ, tüm sorular | ESKİ, aynı 5 soru | YENİ, aynı 5 soru |
|---|---|---|---|
| PayApp | 12/20 (%60) | 3/5 | **4/5** (2 tam ret + 2 özür + jenerik cevap) |
| Kubernetes | 20/24 (%83) | 5/5 | **5/5** (5 tam ret) |
| urllib3 | 5/12 (%42) | 0/5 | **2/5** (2 tam ret) |
| **toplam** | | **8/15** | **11/15 (%73)** |

(Elle sınıflandırma ile regex 15/15 uyumlu.) qwen2.5-coder ve llama3'ün vanilla
reddi %0. Ayrıca deepseek'in **RAG** reddi 5/15 (%33); bunların 2'sinde
(K12, U12) altın dosya getirilmişti.

### 12.6 deepseek reddinin kök nedeni — prompt değil, model

Aynı 15 soru, deepseek-coder:6.7b, aynı ayarlar, yalnız vanilla prompt'u
değiştirilerek (`van_ablate.py`, `van_sysfix.py`):

| vanilla prompt varyantı | ret |
|---|---|
| yayınlanan (eski) prompt | 8/15 |
| §7 #8–9 düzeltilmiş prompt (yürürlükteki) | **11/15** |
| düzeltilmiş prompt, "You have no access to the source code…" maddesi çıkarılmış | 9/15 |
| düzeltilmiş prompt + Ollama varsayılan SYSTEM mesajını ezen açık sistem mesajı | 10/15 |

* Eski prompt bugün de 8/15 veriyor — yayınlanan koşunun aynı-5-soru oranını
  birebir yeniden üretiyor.
* **Reddetme yasağı reddi azaltmıyor.** Eklenen "no access to the source code"
  maddesi deepseek'e hazır bir ret gerekçesi veriyor ("I don't have access to
  the source code"); urllib3'teki 2 yeni ret bu madde çıkarılınca kayboluyor.
* Ollama'nın `deepseek-coder:6.7b` modelfile'ında varsayılan bir SYSTEM mesajı
  var: *"…you only answer questions related to computer science. For …
  non-computer science questions, you will refuse to answer."* Pipeline
  prompt'u yalnız kullanıcı mesajı olarak gönderdiği için bu mesaj her
  çağrıda devrede. Ezmek "developed by Deepseek" persona kalıbını yok ediyor
  ama reddi yalnız 11 → 10'a indiriyor; "without the specific context … I
  can't provide" retleri sürüyor.

**Sonuç: §6.1 / §7 #8 düzeltmesi deepseek-coder:6.7b için etkisiz.** Ret,
prompt düzeyinde çözülemeyen bir model davranışı (tek örnekleme, n=15 —
11 vs 8 farkı da gürültü sınırında; kesin olan, düşmediği). Reddetme satırları
çıkarıldığında bu dilimde fark: PayApp +0.091 (n=22), Kubernetes +1.250
(n=20), urllib3 +2.192 (n=26); deepseek tamamen çıkarıldığında +0.45 / +1.25 /
+2.25.

### 12.7 RAGAS — faithfulness yanlış-sıfır koruması kombine hâlde

**Yerelde tamamlanmadı — Kaggle tam koşusuna bırakıldı.** CPU'da ~100 s/örnek (45 satır ≈ 3 saat); ilk deneme faithfulness + answer_relevancy aşamasını (90/90) bitirdi ama sonuçlar yalnız sonda diske yazıldığı için oturum kapanınca kayboldu, ikinci deneme kullanıcı kararıyla durduruldu. Yani düzeltme #6'nın kombine hâlde çalıştığı **doğrulanmadı**: Kaggle koşusunda `ragas_faithfulness_raw` / `_suspect` sütunlarının dolduğu ve NaN sayısı ilk iş olarak kontrol edilmeli.

### 12.8 context_precision uyuşmazlığı — ÇÖZÜLDÜ

**Farklı koşu değil, aynı koşunun farklı dilimi.** Görevde anılan
~0.40 / 0.64 / 0.73 ile §6.5'teki 0.154 / 0.347 / 0.454 **aynı
`results_evaluated` CSV'lerinden** geliyor:

| proje | CSV | deepseek hakemi | llama3 hakemi | qwen hakemi | **3 hakem ort.** |
|---|---|---|---|---|---|
| PayApp | `Downloads/results_evaluated (2).csv` (180 satır) | 0.749 | 0.295 | **0.154** | **0.399** |
| Kubernetes | `Desktop/kubernetes test/results_evaluated (1).csv` (216) | 0.938 | 0.644 | **0.347** | **0.643** |
| urllib3 | `Downloads/results_evaluated (1).csv` (108) | 0.958 | 0.792 | **0.454** | **0.735** |

* **0.40 / 0.64 / 0.73** = `reporting/generate_report.py:65`'teki
  `df.groupby('model').mean()` — üç hakemin satırlarını **havuzlayarak**
  ortalıyor. `kubernetes test/rapor_degerlendirme (2).html` tam olarak
  0.642 / 0.644 / 0.645 (üç üretici) gösteriyor.
* **0.154 / 0.347 / 0.454** = §6.5'te yalnız qwen hakemi satırlarından alınan
  değer. Oradaki "muhtemelen farklı bir koşu" tahmini **yanlıştı**.
* Dördüncü bir dosya, `Downloads/results_evaluated.csv` (72 satır, 8 soru,
  2026-09-02), daha eski ve küçük bir Kubernetes koşusu; resmi değil.

**Hangisi gerçek bir şey ölçüyor?** Yayınlanan bağlamlar pinlenmiş korpusa geri
eşlendi (PayApp 165/184, Kubernetes 210/210, urllib3 73/78 parça) ve her soru
için RAGAS'ın kendi biçimiyle (rank-ağırlıklı ortalama hassasiyet; "ilgili" =
altın dosyadan) bağımsız bir **gold-AP** hesaplandı (`cp_validity.py`):

| proje | gold-AP | qwen (MAE, r) | qwen+llama3 (MAE, r) | 3 hakem (MAE, r) | deepseek r |
|---|---|---|---|---|---|
| PayApp | 0.378 | 0.154 (0.277, +0.38) | 0.225 (0.259, +0.42) | **0.399 (0.244, +0.50)** | +0.38 |
| Kubernetes | 0.625 | 0.347 (0.347, **+0.44**) | 0.496 (0.287, +0.35) | **0.643 (0.264, +0.30)** | **−0.25** |
| urllib3 | 0.826 | 0.454 (0.441, +0.32) | 0.623 (0.237, +0.47) | **0.735 (0.152, +0.48)** | +0.28 |

* Hakemler aynı girdiye **2.1–4.9 kat** farklı değer veriyor; metrik hakemin
  gölgesinde.
* **deepseek hakemi doymuş** (Kubernetes/urllib3'te 0.94–0.96) ve
  Kubernetes'te altın ölçüyle **negatif** korele → bilgi taşımıyor.
* **qwen hakemi deterministik** (üreticiler arası SD 0.000 — cevaba bağlı
  olmayan bir metrikte olması gereken) ama mutlak düzeyde sistematik olarak
  ~yarı yarıya düşük (MAE 0.28–0.44).
* §6.5'teki "GoldPrec 0.170 ≈ ctx_precision 0.154 → gerçek bir şeyi ölçüyor"
  argümanı **yanlış ölçüyle kıyas**tı: GoldPrec rank-ağırlıksız, RAGAS
  context_precision rank-ağırlıklı; doğru karşılığı gold-AP = 0.378.

**Resmi kabul:** makalede **3 hakem ortalaması (0.399 / 0.643 / 0.735)**
raporlanmalı, çünkü (i) yayınlanan raporu üreten hattın (`generate_report.py`)
çıktısı ve görevde anılan sayı bu, (ii) üç projenin üçünde de bağımsız gold-AP'ye
en düşük mutlak hatayı veren bu. **Ama tek başına değil:** her zaman hakem
başına aralıkla (ör. PayApp 0.154–0.749) ve context_precision birincil
retrieval metriği **olmadan**; birincil metrik deterministik altın-dosya
ölçüleri (Recall@10 / GoldPrec@10 / MRR, 12.2). Bu kabulün zayıf noktası
açıkça yazılmalı: ensemble'ın gold-AP'ye yakınlığı kısmen doymuş deepseek
hakemi ile düşük qwen hakeminin birbirini götürmesinden geliyor, ve
korelasyonlar n=12–24'te zayıf (+0.30…+0.50). §6.5'teki 0.154/0.347/0.454
"yalnız qwen hakemi" diye etiketlenmeli.

Not — düzeltme #15 (context_precision tekilleştirme) yalnız `run_ragas_eval.py`
yolunda etkili (tüm modellerin satırları hakem başına tek çağrıda veriliyor);
`compare_models.py --eval ragas` modelleri tek tek verdiği için orada
tekilleştirme olmuyor (zararsız, tasarruf yok).

### 12.9 GO / NO-GO

**Tavsiye: NO-GO — tam koşu şu hâliyle başlatılmamalı.** Pipeline'ın
mekaniği sağlam (12.1: düzeltmeler arasında etkileşim bugı bulunmadı;
Kubernetes ve urllib3'te toplam gerileme yok, RAG reddi düştü). Ama tam koşunun
baş sonuçlarını doğrudan etkileyen **iki çözülmemiş karar ve bir doğrulanmamış
varsayım** var; üçü de ucuz:

1. **Embedding seçimi kanıtlanmış değil (12.2–12.3).** bge'nin PayApp'teki
   recall kazancı bir altın-etiket regex hatasına dayanıyordu; elle etiketlerle
   bge recall'u 0.850 → 0.750 düşürüyor ve tam olarak §9'un onardığı Q3/Q11'i
   kaybediyor; bu yüzden PayApp'te §9.3'ün +1.00'ı +0.30'a iniyor. Kubernetes'te
   recall eşit, urllib3'te tavan. Tek tutarlı kazanç MRR. **Yapılacak:** PayApp
   altın etiketlerini tek bir sette sabitleyip (`.xaml.cs` hatası düzeltilmiş,
   20 soru, sonuç görülmeden) iki kolu bir kez daha karşılaştırmak —
   retrieval-only, CPU'da ~15 dk. Bu karar verilmeden yapılan tam koşu,
   makalenin baş projesinde hangi embedding'in "doğru" olduğu belirsiz bir
   sayı üretir.
2. **deepseek-coder vanilla reddi çözülmedi (12.5c, 12.6).** Düzeltme #8
   etkisiz; 15 sorunun 11'inde ret. Tam koşuya deepseek ile girilirse
   deepseek'in RAG−vanilla farkı yine ret artefaktı taşır. **Yapılacak (bir
   raporlama kararı):** ya (a) deepseek'in vanilla satırları `is_noncommittal`
   ile işaretlenip birincil tabloda ret-hariç fark raporlanır ve ret oranı
   ayrı sütun olur, ya da (b) deepseek-coder:6.7b yerine retsiz bir üçüncü
   model seçilir. Bu, tam koşudan **önce** sabitlenmeli (sonuçları gördükten
   sonra seçmek p-hacking olur). Ayrıca "You have no access to the source code"
   maddesi kaldırılmalı — ölçülebilir biçimde zararlı (11 → 9).
3. **Ollama `num_ctx` (12.1).** Bu koşuda kırpma yok (en büyük prompt 2281 /
   4096 token), ama GPU ortamındaki Ollama sürümünün varsayılanı bilinmiyor
   ve kırpma prompt'un **başını** siler. Tam koşuda `num_ctx` açıkça
   ayarlanmalı ve her RAG çağrısının `prompt_eval_count`'u CSV'ye yazılmalı.

Küçük ama yapılmalı: `compare_models.py` manifest dosya adı proje adını
içermeli (12.0); context_precision hakem başına aralıkla raporlanmalı (12.8).

**2026-10-27'de koda uygulananlar:** `OLLAMA_NUM_CTX` (varsayılan 8192)
`get_llm` ve `get_judge_llm`'e veriliyor (madde 3); vanilla prompt'tan
"You have no access to the source code" ifadesi çıkarıldı (madde 2'nin kod
kısmı); manifest `corpus_manifest_<proje>.json` adıyla yazılıyor. Madde 1
(embedding) ve madde 2'nin raporlama kararı hâlâ açık.

Bu üç madde kapatıldığında tavsiye **GO** olur: sıra §11.1 ile aynı (üretim →
retrieval-only → tek hakem jüri → RAGAS), GPU'lu ortamda. Bu doğrulamada ölçülen
CPU maliyetleri: bge indeksleme 5–10 dk/proje, üretim ~45–110 s/soru-çifti,
jüri ~15–30 s/çağrı, RAGAS (faithfulness + answer_relevancy) ~100 s/örnek.

**Bu bölümün sınırları:** 5 soru/proje, 2 hakem, tek örnekleme (temperature
0.1), CPU. Soru bazındaki ±1 puanlık farklar gürültü bandında; yukarıdaki
kararlar soru bazındaki farklara değil, **retrieval'in deterministik**
ölçümlerine (12.2–12.3) ve **ret sayımlarına** (12.6) dayanıyor.

---

## 13. NO-GO maddelerinin kapatılması ve ön-kayıt (2026-10-27)

**Ön-kayıt commit'i:** `373c1814f45bf0f88bd479da738180f56401fb34` (git geçmişi 2026-12-05'te özel PayApp kodunu çıkarmak için yeniden yazıldı; aynı içerikli yeni commit: `5614ef1f98f92b9309f3fc2226bdd1606cfa7b3b`, bkz. README)
Bu commit `PREREGISTRATION.md`, `preregistration/lock.json` ve aşağıdaki tüm kod
değişikliklerini tek seferde içerir. Bu commit'ten sonra yapılandırma, prompt'lar, altın
etiketler, metrik tanımları ve ret kuralı değişmez. (SHA, commit'in kendi içine
yazılamayacağı için bu satır ayrı ve yalnız bu dosyaya dokunan bir sonraki commit'te
eklendi.) Bu adımda **hiçbir değerlendirme koşusu yapılmadı**; yalnız kod yolu testleri
(aşağıda) koşuldu.

### 13.1 §12.9'daki maddeler

| §12.9 maddesi | karar / değişiklik | dosya |
|---|---|---|
| 1. Embedding kanıtlanmamış | `LOCAL_EMBEDDING_MODEL` varsayılanı **`all-MiniLM-L6-v2`**'ye geri alındı (yayınlanan baz çizgisi). Önek mekanizması kodda kaldı (MiniLM'de devre dışı). bge-base + önek, tam koşudan sonra yalnız retrieval-only ablasyon (`run_retrieval_eval.py`, notebook hücre 12) | `config/settings.py`, `run_retrieval_eval.py` |
| 2. deepseek vanilla reddi | Reddetme yasağı **geri alındı** (§12.6'da etkisiz: 8 → 11 → 9). Uzunluk bütçesi kaldı. Her cevap için `rag_noncommittal` / `vanilla_noncommittal` CSV'ye yazılıyor; birincil tablo ham fark + ret-hariç fark + ret oranı üretiyor | `generation/prompts.py`, `evaluation/refusal.py`, `compare_models.py`, `reporting/primary_table.py`, `run_ragas_eval.py` |
| 3. Ollama `num_ctx` | `OLLAMA_NUM_CTX = 8192` her üretici ve hakem çağrısına veriliyor; her RAG ve vanilla çağrısının `prompt_eval_count`, `prompt_chars`, `num_ctx` ve kırpma bayrağı CSV'ye yazılıyor; şüpheli satırda uyarı | `config/settings.py`, `core/llm_factory.py`, `generation/chains.py`, `generation/generator.py`, `core/provenance.py`, `compare_models.py` |
| küçük: manifest ezilmesi | `corpus_manifest_<proje>.json`; manifest artık üretici model digest'lerini ve korpus içerik özetini (`content_sha256`) içeriyor | `compare_models.py`, `core/document_loader.py` |
| küçük: context_precision | hakem başına + aralık raporlama kuralı ön-kayıtta (§8) | `PREREGISTRATION.md` |

### 13.2 Vanilla prompt — yayınlanan prompt'tan fark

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

RAG prompt'u ve jüri rubriği yayınlananla birebir aynı. Üç şablonun sha256'sı
`preregistration/lock.json` içinde.

### 13.3 Yeniden-üretilebilirlik

* **Model digest'leri** (tam, `/api/tags`): qwen2.5-coder:7b `dae161e2…f4364`,
  llama3:latest `365c0bd3…8ad1`, deepseek-coder:6.7b `ce298d98…dcd13` (tamamı
  `PREREGISTRATION.md` §2). Manifestlere ve her üretim satırına (`model_digest`) yazılıyor.
* **Kilit denetimi** (`core/provenance.py`): `compare_models.py --project <p>` ve
  `run_ragas_eval.py --project <p>` model digest'lerini, korpus içerik özetini, üç prompt'un
  hash'ini ve yapılandırmayı `lock.json` ile karşılaştırır; uyuşmazlıkta **durur**.
  Kaggle notebook'u (hücre 5) aynı denetimi koşudan önce yapar.
* **Kırpma bayrağı — istenen kuraldan bir sapma, bilerek:** `prompt_eval_count >= num_ctx`
  denetimi tek başına yetmiyor, çünkü Ollama kırptığında `prompt_eval_count` pencereye
  ulaşmıyor, yaklaşık yarısına iniyor (§12.1: 4096 pencerede 5841 → 2050). Bu yüzden
  ikinci bir kural eklendi: değerlendirilen token sayısı gönderilen metnin muhafazakâr
  alt tahmininin (karakter/4.5) %60'ının altındaysa `suspect_truncated`. İki kural
  §12.1'in gerçek gözlemleriyle test edildi (iğne testi kırpılmış → işaretli; 2841 token
  ve gerçek RAG çağrıları → `ok`).
* **Altın etiketler dondu:** `gold/payapp.json` (elle, 20), `gold/kubernetes.json`
  (`K8S_GOLD`, 24), `gold/urllib3.json` (§8.2, 12). Metrikler yalnız bunlardan
  (`evaluation/retrieval_metrics.py`); referanstan regex türetmesi (eski `gold.py`)
  emekliye ayrıldı. Modül §12.2'nin altı kolunu (3 proje × 2 embedding) **birebir**
  yeniden üretiyor.
* **Korpus içerik özetleri** (`content_sha256`) üç proje için `lock.json`'da; Kaggle'a zip
  ile yüklenen PayApp'in kimliğini bu belirler.

### 13.4 Kaggle hazırlığı

`kaggle/rag_full_run.ipynb` (14 hücre). Eski notebook'tan farkları:
* Eski hücre 5, **8 soruluk eski Kubernetes setini `queries/kubernetes.csv` üzerine
  yazıyordu** — kaldırıldı; soru setleri depodan okunur.
* Korpuslar pinlenmiş SHA'larla çekilir ve SHA doğrulanır (hücre 4); kilit denetimi
  (hücre 5).
* **Smoke test (hücre 7):** 5 satır üretim + 5 satır jüri/RAGAS; `prompt_eval_count`
  kaydı, kırpma yokluğu, `num_ctx`, model digest'i, `ragas_faithfulness_raw/_suspect`
  sütunları, faithfulness NaN ≤ 2/5, answer_relevancy/context_precision doluluğu, jüri
  ayrıştırması, ara kayıt dosyası ve birincil tablo kontrol edilir; biri başarısızsa tam
  koşu başlamaz.
* **Ara kayıt:** `run_ragas_eval.py --checkpoint-every 5` her 5 soruda bir
  `results_judged_by_<hakem>.partial.csv`'ye ekler; aynı komut kaldığı yerden devam eder
  (§12.7'deki kayıp). Parçalar soru bazında kesilir, böylece context_precision
  tekilleştirmesi bozulmaz.
* Aşamalar §11.1 sırasıyla (A üretim → B retrieval → C jüri → D/E RAGAS → bge ablasyonu),
  **sonuca bağlı atlama olmadan**.

### 13.5 Kod yolu testleri (değerlendirme değil)

| test | sonuç |
|---|---|
| `truncation_flag`, §12.1 gözlemleri (kırpılmış iğne / kırpılmamış / gerçek RAG / sınırda / bilinmiyor) | 5/5 |
| Gerçek tek çağrı: vanilla ve RAG `prompt_eval_count` döndürüyor; `get_llm().num_ctx == 8192` | ✓ (99 ve 183 token) |
| `run_ragas_eval` ara kayıt: 2. parçada simüle kesinti → yalnız ilk parça diskte; yeniden çalıştırınca yalnız kalan sorular işleniyor, son dosya girdi sırasında | ✓ |
| Birincil tablo, yayınlanan Kubernetes CSV'sinde | §6.1'i birebir: deepseek ham +1.847, ret-hariç +0.833, vanilla ret %83.3 |
| `retrieval_metrics.score`, §12.2 listeleri | 6/6 kol birebir |
| Kilit: üç manifest temiz; kurcalanmış içerik özeti, ön-kayıtta olmayan model, ezilmiş `LOCAL_EMBEDDING_MODEL` | üçü de yakalandı |

### 13.6 Ön-kayıtta açıkça yazılan, bu adımda alınan iki yorum kararı

1. **Ret-hariç fark yalnız vanilla retlerini çıkarır** (eşli). RAG'ın "I cannot find…"
   cevabı prompt'un talimat ettiği meşru bir sonuç ve sistemin başarısızlığıdır;
   çıkarılmaz, oranı raporlanır. Ret-hariç n < 5 hücre yorumlanmaz.
2. **§11.1'deki "yalnız C olumluysa F" koşulu kaldırıldı.** Aşamaları ara sonuca göre
   atlamak ön-kayıtla çelişir; tüm aşamalar koşulur, yalnız teknik hata durdurur.

### 13.7 Amendment 1 — urllib3 2.8.0'a sabitlendi (2026-10-27)

**Amendment commit'i:** `8e4b66f5ffaff074f424f8f7e0aba4a93853ffcd` (yeniden yazılmış geçmişte: `f4fcc05f89cfb54b3449c086b12f186b658a6c49`, bkz. README)

Tam koşu başlamadan, sonuç görülmeden yapılan denetimde bulundu: ön-kayıttaki urllib3
commit'i `8883fd9` (2026-10-23) yayınlanan koşudan sonra geliyor ve
`get_backoff_time()` formülünü `math.ldexp`'e çeviriyor. U3'ün referansı ise 2.8.0
formülünü (`backoff_factor * (2 ** (consecutive_errors_len - 1))`) harfiyen yazıyor.
Yayınlanan 30 benzersiz bağlamın korpusta bulunma oranı 2.8.0'da daha yüksek
(25/30 → 29/30; ilk-150-karakter eşleştirmesiyle 29/30 → 30/30). urllib3 tag **2.8.0**'a
(`b1d30ab61fe0db8f11092805e8c5ac43e091064a`) sabitlendi. Dosya kümesi aynı (34), içerik özeti
`4da97643…`; altın yolların hepsi mevcut. Gerekçe ve ayrıntılar: `PREREGISTRATION.md`
"Amendment 1".

**§12'deki urllib3 sayıları için not:** §12.2–§12.5'teki urllib3 ölçümleri (Recall@10
1.000, jüri farkları) `8883fd9` korpusuyla alınmıştı. U3/U4 dışındaki sorularda kod
değişmediği için bu sayıların büyük ölçüde geçerli kalması beklenir, ama tam koşunun
urllib3 sonuçları §12 ile birebir karşılaştırılmamalı.

Aynı commit'te notebook'a oturumlar arası devam eklendi: RESTORE hücresi (3b), hücre 8'de
"üretim varsa atla" koruması, hücre 10/11'de `PROJECTS_TO_RUN` ve `results/` zip'i. RESTORE
mantığı sahte bir `/kaggle/input` yapısıyla test edildi (kısmi dosyalar geri yükleniyor,
hedefteki dosya ezilmiyor). Ayrıca `check_lock(models=[])` hatası düzeltildi (boş liste
tüm modelleri denetliyordu).

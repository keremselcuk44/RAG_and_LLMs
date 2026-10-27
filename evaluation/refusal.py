"""
================================================================================
evaluation/refusal.py
================================================================================
Reddetme / "bulamıyorum" (noncommittal) cevap tespiti.

ragas'a bağımlı OLMAYAN hafif modül: üretim aşaması (compare_models.py) her
cevap için bu bayrağı CSV'ye yazar, raporlama (reporting/primary_table.py)
ret-hariç farkı ve ret oranını bundan hesaplar, RAGAS koruması
(ragas_eval.flag_suspect_faithfulness) da aynı tanımı kullanır.

Regex ÖN-KAYITLIDIR (PREREGISTRATION.md §6): tam koşudan sonra değiştirilmez.
Ölçülen kapsamı: §12.5c'de deepseek-coder'ın 15 vanilla cevabında elle
sınıflandırma ile 15/15 uyumlu.
================================================================================
"""
import re

# İki ayrı amaç için gerekli:
#  1. answer_relevancy == 0 bu cevaplarda DOĞRU davranıştır (RAGAS'ın
#     "noncommittal" bayrağı). Analizde ayırt edilebilmesi için işaretliyoruz.
#  2. faithfulness == 0 ise YALNIZCA bu cevaplarda doğru davranıştır. Esaslı
#     bir cevapta tam 0.0 görülmesi, yerel 7B hakemin ifade/yargı çıkarımının
#     başarısız olduğunun işaretidir.
_NONCOMMITTAL = re.compile(
    r"cannot find this information|can ?not find|could not find|"
    r"I don't (?:know|have)|I do not (?:know|have)|no information|"
    r"not (?:found|present|available|mentioned) in the (?:provided|given)|"
    r"I'?m sorry|I am sorry|as an AI|outside of my expertise|"
    r"I can'?t provide|I cannot provide|without (?:the |more )?context",
    re.I,
)


def is_noncommittal(answer: str) -> bool:
    a = (answer or "").strip()
    return (not a) or a.lower() in {"nan", "none"} or bool(_NONCOMMITTAL.search(a))

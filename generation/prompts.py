# ── ENGLISH RAG PROMPT ────────────────────────────────────────────────
RAG_PROMPT_TEMPLATE = """You are a senior technical documentation expert analyzing source code.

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
ANSWER:"""

# ── ENGLISH VANILLA PROMPT ─────────────────────────────────────────────
#
# ÖN-KAYITLI (PREREGISTRATION.md §5). Yayınlanan prompt'tan TEK fark uzunluk
# bütçesi: "Keep your answer concise and direct." yerine RAG prompt'u ile aynı
# "Keep your answer CONCISE. Maximum 3-4 sentences." + giriş/sonuç cümlesi yasağı.
#
# UZUNLUK BÜTÇESİ NEDEN EŞİTLENDİ (rapor §6.3): RAG prompt'u "Maximum 3-4
# sentences" diyordu, vanilla prompt'unda üst sınır yoktu. Vanilla cevaplar
# referansın 2-8 katı uzunlukta geldi (Kubernetes'te 8.3x), RAG cevapları
# 0.8-4 katı. ROUGE-L F1 uzunluk uyumsuzluğunu cezalandırdığı için
# (|log uzunluk oranı| ile korelasyon -0.31…-0.67) bu, ROUGE-L'de RAG'a
# projeye göre değişen yapay bir avantaj veriyordu.
#
# REDDETME YASAĞI GERİ ALINDI (rapor §12.6): deepseek-coder:6.7b'nin vanilla
# persona reddini önlemek için eklenen "Do NOT refuse… / You have no access to
# the source code…" maddeleri ETKİSİZ çıktı. Aynı 15 soruda ret: yayınlanan
# prompt 8/15, yasaklı prompt 11/15, "no access" maddesi çıkarılınca 9/15;
# Ollama'nın varsayılan SYSTEM mesajını ezmek de yalnız 10/15. Ret model
# davranışı, prompt düzeyinde çözülmüyor. Bunun yerine her cevap
# `is_noncommittal` ile işaretlenir ve birincil tabloda ham fark, ret-hariç
# fark ve ret oranı birlikte raporlanır (reporting/primary_table.py).
VANILLA_PROMPT_TEMPLATE = """You are a senior software engineering expert.

Answer the following question based on your general knowledge as accurately as possible.
Use a professional, documentation-style tone.
Keep your answer CONCISE. Maximum 3-4 sentences.
Do not use unnecessary introductory or concluding sentences.

QUESTION: {question}
ANSWER:"""

"""
================================================================================
core/provenance.py
================================================================================
Tam koşunun yeniden-üretilebilirlik denetimleri (PREREGISTRATION.md §4):

  * ollama_digests()   — kurulu Ollama modellerinin TAM digest'leri
  * truncation_flag()  — bir çağrının Ollama bağlam penceresinde kırpılıp
                         kırpılmadığının tahmini
  * check_lock()       — kurulu modeller + korpus, ön-kayıt kilidiyle
                         (preregistration/lock.json) birebir aynı mı?

NEDEN AYRI MODÜL: compare_models.py (üretim), run_ragas_eval.py (jüri) ve Kaggle
notebook'u aynı denetimi kullanır; tek tanım, tek davranış.
================================================================================
"""
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from core.logger import logger

LOCK_PATH = Path(__file__).resolve().parent.parent / "preregistration" / "lock.json"

# Kod token'ı başına karakter: bu korpuslarda 3.8–4.9 ölçüldü (rapor §12.1).
# Tahmin bilinçli olarak YÜKSEK karakter/token ile yapılır (= düşük token
# tahmini), yani "kırpıldı" işareti yalnızca açık durumlarda düşer.
_CHARS_PER_TOKEN_HI = 4.5


def ollama_digests(models: Optional[Iterable[str]] = None) -> Dict[str, Optional[str]]:
    """{model_adı: tam sha256 digest} — Ollama HTTP API'sinden (/api/tags).

    `ollama list` yalnızca 12 karakterlik kısa ID gösterir; tam digest API'de.
    API'ye ulaşılamazsa kısa ID'ye düşer (değer 'short:<id>' biçiminde).
    """
    host = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
    if not host.startswith("http"):
        host = "http://" + host
    found: Dict[str, str] = {}
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=15) as r:
            for m in json.load(r).get("models", []):
                found[m.get("name") or m.get("model")] = m.get("digest")
    except Exception as exc:
        logger.warning(f"[provenance] /api/tags okunamadı ({exc}); `ollama list` kısa ID'sine düşülüyor.")
        try:
            out = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=30).stdout
            for line in out.strip().splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2:
                    found[parts[0]] = f"short:{parts[1]}"
        except Exception as exc2:
            logger.warning(f"[provenance] `ollama list` da başarısız: {exc2}")
    if models is None:
        return found
    return {m: found.get(m) for m in models}


def truncation_flag(prompt_eval_count, prompt_chars, num_ctx) -> str:
    """'ok' | 'at_limit' | 'suspect_truncated' | 'unknown'.

    İKİ ayrı imza denetlenir, çünkü Ollama kırptığında prompt_eval_count
    num_ctx'e ULAŞMAZ: ölçülen davranış (rapor §12.1) prompt'u yaklaşık
    num_ctx/2'ye indirmek (4096 pencerede 5841 -> 2050). Yani yalnız
    `prompt_eval_count >= num_ctx` denetimi gerçek kırpmayı kaçırır.
      at_limit          : prompt_eval_count >= num_ctx
      suspect_truncated : değerlendirilen token sayısı, gönderilen metnin
                          muhafazakâr alt tahmininin %60'ından az
    """
    try:
        pec = int(prompt_eval_count)
    except (TypeError, ValueError):
        return "unknown"
    if num_ctx and pec >= int(num_ctx):
        return "at_limit"
    try:
        est = float(prompt_chars) / _CHARS_PER_TOKEN_HI
    except (TypeError, ValueError):
        return "ok"
    if num_ctx and est > 0.5 * int(num_ctx) and pec < 0.6 * est:
        return "suspect_truncated"
    return "ok"


def prompt_hashes() -> Dict[str, str]:
    """RAG, vanilla ve jüri rubriği şablonlarının sha256'sı (satır sonları normalize)."""
    import hashlib
    from generation.prompts import RAG_PROMPT_TEMPLATE, VANILLA_PROMPT_TEMPLATE
    from evaluation.judge_eval import RUBRIC
    h = lambda s: hashlib.sha256(s.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    return {"RAG_PROMPT_TEMPLATE": h(RAG_PROMPT_TEMPLATE),
            "VANILLA_PROMPT_TEMPLATE": h(VANILLA_PROMPT_TEMPLATE),
            "JUDGE_RUBRIC": h(RUBRIC)}


def load_lock(path: Optional[str] = None) -> dict:
    p = Path(path) if path else LOCK_PATH
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def check_lock(models: Optional[List[str]] = None, manifest: Optional[dict] = None,
               project: Optional[str] = None, lock_path: Optional[str] = None) -> List[str]:
    """Ön-kayıt kilidine göre uyuşmazlıkların listesini döner (boş = temiz).

    models   : denetlenecek Ollama modelleri (verilmezse kilitteki hepsi)
    manifest : core.document_loader.corpus_manifest() çıktısı (verilirse
               korpus içerik özeti ve git commit'i denetlenir)
    project  : kilitteki korpus anahtarı (payapp | kubernetes | urllib3)
    """
    lock = load_lock(lock_path)
    problems: List[str] = []

    want = lock.get("models", {})
    # None = kilitteki tüm modeller; [] = model denetimi YOK (yalnız korpus/prompt/yapılandırma)
    names = list(want) if models is None else list(models)
    have = ollama_digests(names) if names else {}
    for m in names:
        exp = (want.get(m) or {}).get("digest")
        got = have.get(m)
        if exp is None:
            problems.append(f"model '{m}' ön-kayıtta yok")
        elif got is None:
            problems.append(f"model '{m}' kurulu değil (beklenen {exp[:19]}…)")
        elif got.startswith("short:"):
            if not exp.split(":")[-1].startswith(got[len("short:"):]):
                problems.append(f"model '{m}' digest uyuşmuyor: {got} ≠ {exp[:19]}…")
        elif got != exp:
            problems.append(f"model '{m}' digest uyuşmuyor: {got[:19]}… ≠ {exp[:19]}…")

    if manifest is not None and project:
        c = lock.get("corpora", {}).get(project)
        if c is None:
            problems.append(f"korpus '{project}' ön-kayıtta yok")
        else:
            if manifest.get("content_sha256") != c.get("content_sha256"):
                problems.append(
                    f"korpus '{project}' içerik özeti uyuşmuyor: "
                    f"{str(manifest.get('content_sha256'))[:16]}… ≠ {c.get('content_sha256', '')[:16]}… "
                    f"({manifest.get('n_files')} dosya, beklenen {c.get('n_files')})")
            # git commit yalnızca biliniyorsa denetlenir: Kaggle'a zip olarak
            # yüklenen PayApp'te .git yoktur, orada içerik özeti belirleyicidir.
            if manifest.get("git_commit") and c.get("git_commit") \
                    and manifest["git_commit"] != c["git_commit"]:
                problems.append(f"korpus '{project}' commit uyuşmuyor: "
                                f"{manifest['git_commit'][:12]} ≠ {c['git_commit'][:12]}")

    for name, exp in lock.get("prompts_sha256", {}).items():
        got = prompt_hashes().get(name)
        if got != exp:
            problems.append(f"prompt {name} değişmiş: {str(got)[:12]}… ≠ {exp[:12]}…")

    cfg = lock.get("config", {})
    if cfg:
        from config import settings as S
        for key, exp in cfg.items():
            got = getattr(S, key, None)
            if isinstance(got, tuple):
                got = list(got)
            if got != exp:
                problems.append(f"yapılandırma {key} = {got!r}, ön-kayıt {exp!r}")
    return problems


def ollama_version() -> Optional[str]:
    """`ollama --version` çıktısından sürüm (ör. '0.40.11'); okunamazsa None."""
    import re
    try:
        out = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=30)
        m = re.search(r"version is (\S+)", (out.stdout or "") + (out.stderr or ""))
        return m.group(1) if m else None
    except Exception:
        return None


def check_runtime(lock_path: Optional[str] = None) -> List[str]:
    """Ollama ve sabitlenmiş pip paketlerinin sürümleri kilitteki 'runtime' ile aynı mı?

    Projeler farklı haftalarda koşulduğu için (PREREGISTRATION.md Amendment 2)
    kütüphane/sunucu sürümü oturumlar arasında sessizce kaymamalı.
    """
    import importlib.metadata as md
    rt = load_lock(lock_path).get("runtime", {})
    problems: List[str] = []
    exp_ollama = rt.get("ollama")
    if exp_ollama:
        got = ollama_version()
        if got != exp_ollama:
            problems.append(f"Ollama sürümü {got} ≠ ön-kayıt {exp_ollama}")
    for pkg, exp in rt.get("pip", {}).items():
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            got = None
        if got != exp:
            problems.append(f"paket {pkg} = {got} ≠ ön-kayıt {exp}")
    return problems


def session_env(extra: Optional[dict] = None) -> dict:
    """Oturum ortamı kaydı: tarih, GPU, Ollama sürümü, model digest'leri, pip freeze."""
    import datetime
    import platform
    import sys
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        pass
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                timeout=300).stdout.splitlines()
    except Exception as exc:
        freeze = [f"pip freeze başarısız: {exc}"]
    rec = {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "gpu": gpu,
        "ollama_version": ollama_version(),
        "model_digests": ollama_digests(list(load_lock().get("models", {}))),
        "python": sys.version,
        "platform": platform.platform(),
        "pip_freeze": freeze,
    }
    rec.update(extra or {})
    return rec


def append_session_env(path: str, extra: Optional[dict] = None) -> dict:
    """results/<proje>/env.json'a bu oturumun kaydını EKLER (liste; önceki oturumlar korunur)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    hist = []
    if p.exists():
        try:
            hist = json.load(open(p, encoding="utf-8"))
            if isinstance(hist, dict):
                hist = [hist]
        except Exception:
            hist = []
    rec = session_env(extra)
    hist.append(rec)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(hist, fh, ensure_ascii=False, indent=1)
    return rec


def enforce_lock(**kw) -> None:
    """check_lock uyuşmazlık bulursa koşuyu DURDURUR (SystemExit).

    Bilinçli bir sapma gerekiyorsa PREREG_LOCK=off ile kapatılabilir; bu
    durumda çıktı ön-kayıtlı koşu SAYILMAZ ve bu satır loga düşer.
    """
    if os.getenv("PREREG_LOCK", "on").lower() in {"off", "0", "false"}:
        logger.warning("[provenance] PREREG_LOCK=off — ön-kayıt denetimi ATLANDI; "
                       "bu koşu ön-kayıtlı koşu sayılmaz.")
        return
    problems = check_lock(**kw)
    if problems:
        for p in problems:
            logger.error(f"[provenance] {p}")
        raise SystemExit("Ön-kayıt kilidi ile uyuşmazlık — koşu durduruldu "
                         "(ayrıntı yukarıda; bkz. PREREGISTRATION.md §4).")
    logger.info("[provenance] ✓ ön-kayıt kilidi ile birebir uyumlu")

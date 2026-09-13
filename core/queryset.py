"""
core/queryset.py
================================================================================
Her proje kendi değerlendirme sorularıyla test edilir. Bu modül, verilen kod
tabanı klasörünün adına bakarak ilgili soru setini (queries/<ad>.csv) bulur.

Örnek:
    ./PayApp            -> queries/payapp.csv
    ./kubernetes        -> queries/kubernetes.csv
    ./k8s_deployment    -> queries/k8s_deployment.csv
"""
from pathlib import Path
from typing import Optional

QUERYSET_DIR = Path(__file__).resolve().parent.parent / "queries"


def resolve_queryset(codebase_dir: str) -> Optional[Path]:
    """Kod tabanı klasörünün adına karşılık gelen queries/<ad>.csv yolunu döner.

    Dosya yoksa None döner (çağıran taraf kullanıcıya sorabilir).
    """
    if not codebase_dir:
        return None
    name = Path(codebase_dir).resolve().name.lower()
    candidate = QUERYSET_DIR / f"{name}.csv"
    return candidate if candidate.exists() else None

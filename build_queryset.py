#!/usr/bin/env python3
"""
================================================================================
build_queryset.py — Projeye özgü soru seti hazırlamak için kod tabanı envanteri
================================================================================
Değerlendirme soruları ELLE yazılır; bu script yalnızca soruları yazarken
kullanacağın haritayı çıkarır. Pipeline ile AYNI yükleyiciyi kullanır, yani
envanter tam olarak indekslenecek dosyaları yansıtır (test/üretilmiş dosyalar
config/settings.py filtreleriyle hariç tutulmuştur).

Kullanım:
    python build_queryset.py <kod_tabanı_klasörü> [--name kubernetes]

Üretir:
    queries/<name>_inventory.md   → dosya haritası (paket, satır sayısı, dışa açık semboller)
    queries/<name>.csv            → yoksa boş şablon:  query,expected_answer
================================================================================
"""
import re
import sys
import argparse
from pathlib import Path
from collections import Counter

from core.logger import logger
from core.document_loader import load_code_files

# Go: dışa açık (exported) tanımlar büyük harfle başlar
EXPORTED_RE = re.compile(r"^\s*(?:func|type|const|var)\s+(?:\([^)]*\)\s*)?([A-Z]\w*)", re.M)
PACKAGE_RE = re.compile(r"^\s*package\s+([\w]+)", re.M)


def main() -> None:
    ap = argparse.ArgumentParser(description="Kod tabanı envanteri çıkarır (soru seti yazımı için).")
    ap.add_argument("folder", help="Kod tabanı klasörü")
    ap.add_argument("--name", help="Çıktı adı (varsayılan: klasör adı). queries/<name>.csv / <name>_inventory.md")
    ap.add_argument("--subdirs", help="Virgülle ayrılmış alt dizinler (pipeline ile aynı kapsam)")
    ap.add_argument("--max-symbols", type=int, default=20, help="Dosya başına listelenecek maksimum sembol")
    args = ap.parse_args()

    folder = Path(args.folder).resolve()
    name = (args.name or folder.name).lower()

    qdir = Path(__file__).resolve().parent / "queries"
    qdir.mkdir(exist_ok=True)

    subdirs = [s.strip() for s in args.subdirs.split(",") if s.strip()] if args.subdirs else None
    docs = load_code_files(str(folder), subdirs=subdirs)
    if not docs:
        logger.error(f"Kod bulunamadı: {folder}")
        sys.exit(1)

    docs.sort(key=lambda d: d.metadata["relative_path"])

    # Dizine göre grupla
    by_dir: dict = {}
    for d in docs:
        rel = d.metadata["relative_path"]
        by_dir.setdefault(str(Path(rel).parent), []).append(d)

    pkg_counter: Counter = Counter()
    total_loc = 0
    md = [
        f"# Kod Tabanı Envanteri — {name}",
        "",
        f"- Kaynak: `{folder}`",
        f"- İndekslenecek dosya sayısı: **{len(docs)}**",
        "",
        "> Soruları yalnızca aşağıdaki dosyaların içeriğinden cevaplanabilecek",
        "> şekilde yaz. Her `expected_answer` ilgili dosya adını içermeli.",
        "",
    ]

    for top in sorted(by_dir):
        md.append(f"## {top}/")
        for d in by_dir[top]:
            txt = d.page_content
            loc = txt.count("\n") + 1
            total_loc += loc
            pkg_m = PACKAGE_RE.search(txt)
            pkg = pkg_m.group(1) if pkg_m else "?"
            pkg_counter[pkg] += 1

            seen: list = []
            for s in EXPORTED_RE.findall(txt):
                if s not in seen:
                    seen.append(s)
            sym_str = ", ".join(seen[: args.max_symbols])
            if len(seen) > args.max_symbols:
                sym_str += " …"

            fname = Path(d.metadata["relative_path"]).name
            md.append(f"- **{fname}** — `package {pkg}`, {loc} satır")
            if sym_str:
                md.append(f"  - Dışa açık: {sym_str}")
        md.append("")

    md.append("## Paket dağılımı")
    for pkg, c in pkg_counter.most_common():
        md.append(f"- `{pkg}`: {c} dosya")
    md.append("")
    md.append(f"_Toplam ~{total_loc} satır kod._")

    inv_path = qdir / f"{name}_inventory.md"
    inv_path.write_text("\n".join(md), encoding="utf-8")
    logger.info(f"✓ Envanter yazıldı: {inv_path}")

    csv_path = qdir / f"{name}.csv"
    if not csv_path.exists():
        csv_path.write_text("query,expected_answer\n", encoding="utf-8")
        logger.info(f"✓ Boş soru şablonu oluşturuldu: {csv_path}")
    else:
        logger.info(f"• Zaten var, dokunulmadı: {csv_path}")

    print(f"\nSonraki adım: {inv_path.name} dosyasına bakarak {csv_path.name} içine "
          f"query,expected_answer satırlarını elle yaz.")


if __name__ == "__main__":
    main()

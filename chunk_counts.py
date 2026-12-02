#!/usr/bin/env python3
"""Amendment 6 (hakem, Tablo II): korpus başına parent/child chunk sayısı.
Ön-kayıtlı splitter ayarlarıyla, ParentDocumentRetriever'ın yaptığı bölmenin aynısı
(parent_splitter → her parent'ı child_splitter). Embedding/Chroma kullanmaz.

Kullanım: python chunk_counts.py --root <korpus> [--subdirs a,b,c] [--project ad]
"""
import argparse, json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.document_loader import load_code_files
from core.retriever import _detect_language, PathHeaderRecursiveSplitter
from config.settings import (CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP, PARENT_CHUNK_SIZE,
                             PARENT_CHUNK_OVERLAP, INJECT_PATH_HEADER)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--subdirs", default="")
ap.add_argument("--project", default="")
a = ap.parse_args()
docs = load_code_files(a.root, subdirs=[s for s in a.subdirs.split(",") if s] or None)
lang = _detect_language(docs)
S = PathHeaderRecursiveSplitter if INJECT_PATH_HEADER else RecursiveCharacterTextSplitter
if lang:   # create_parent_document_retriever ile aynı kurallar
    parent = S.from_language(language=lang, chunk_size=PARENT_CHUNK_SIZE, chunk_overlap=PARENT_CHUNK_OVERLAP)
    child = S.from_language(language=lang, chunk_size=CHILD_CHUNK_SIZE, chunk_overlap=CHILD_CHUNK_OVERLAP)
else:
    child = S(chunk_size=CHILD_CHUNK_SIZE, chunk_overlap=CHILD_CHUNK_OVERLAP, separators=["\nclass ", "\ndef ", "\n    ", "\n", " "])
    parent = S(chunk_size=PARENT_CHUNK_SIZE, chunk_overlap=PARENT_CHUNK_OVERLAP, separators=["\n\n", "\n"])
parents = parent.split_documents(docs)
children = sum(len(child.split_documents([p])) for p in parents)
out = dict(project=a.project, files=len(docs), parents=len(parents), children=children, language=str(lang))
print(json.dumps(out))

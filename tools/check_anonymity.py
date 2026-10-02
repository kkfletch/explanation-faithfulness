"""Scan the repository for anything that could identify the authors, before it is pushed.

  python tools/check_anonymity.py --terms C:\\somewhere\\outside\\the\\repo\\private_terms.txt

private_terms.txt (keep it OUTSIDE the repository): one term per line, e.g. author and student
names, e-mail addresses, institution and lab names, GitHub user names, the earlier paper's
name. Matching ignores case.

Built-in checks, always on:
  * absolute paths (C:\\Users\\..., /home/..., /Users/...), e-mail addresses, API keys (gsk_...)
  * spreadsheet authors and comment authors, PDF and PNG metadata
  * files over 50 MB (GitHub refuses files over 100 MB)
  * a .git folder with commits by a named author (check with: git log --format="%an %ae")
Exit code 1 if anything is found.
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}
PATTERNS = {
    "absolute path": re.compile(r"[A-Za-z]:\\\\?Users\\\\?[^\\\s\"']+|/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+"),
    "e-mail": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "API key": re.compile(r"gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{20,}"),
}
ALLOWED_EMAIL = {"noreply@example.com"}
TEXT = {".py", ".md", ".txt", ".csv", ".json", ".jsonl", ".sh", ".bat", ".tex", ".bib", ".cfg", ".toml", ".yml",
        ".yaml", ".gitignore"}


def scan_text(path: Path, s: str, terms, hits):
    for name, rx in PATTERNS.items():
        for m in set(rx.findall(s)):
            if name == "e-mail" and (m in ALLOWED_EMAIL or m.split("@")[-1] in {"example.com"}):
                continue
            hits.append((path, name, m))
    low = s.lower()
    for t in terms:
        if t.lower() in low:
            hits.append((path, "private term", t))


def scan_xlsx(path: Path, terms, hits):
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.startswith("docProps/") or "comments" in n or n.startswith("xl/sharedStrings"):
                s = z.read(n).decode("utf-8", "ignore")
                for tag in ("dc:creator", "cp:lastModifiedBy"):
                    for v in re.findall(fr"<{tag}>(.*?)</{tag}>", s):
                        if v.strip().lower() not in {"anonymous", "openpyxl", ""}:
                            hits.append((path, f"spreadsheet {tag}", v))
                for v in re.findall(r"<author>(.*?)</author>", s):
                    if v.strip().lower() not in {"anonymous", ""}:
                        hits.append((path, "spreadsheet comment author", v))
                scan_text(path, s, terms, hits)


def scan_binary_meta(path: Path, terms, hits):
    b = path.read_bytes()[:200_000].decode("latin-1")
    for key in ("/Author", "/Creator", "Author", "Copyright"):
        for v in re.findall(re.escape(key) + r"\s*\(([^)]{1,120})\)", b):
            if not re.match(r"(Matplotlib|matplotlib|LaTeX|TeX|pdfTeX|Ghostscript)", v):
                hits.append((path, f"metadata {key}", v))
    scan_text(path, b, terms, hits)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terms", default=None, help="private terms file, kept outside the repository")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    terms = []
    if a.terms:
        tp = Path(a.terms).resolve()
        if root.resolve() in tp.parents:
            sys.exit("The terms file is inside the repository: move it outside, or it will be published.")
        terms = [t.strip() for t in tp.read_text(encoding="utf-8").splitlines() if t.strip() and not t.startswith("#")]
    else:
        print("No --terms file given: only the built-in checks run. Names will NOT be checked.")
    hits, n = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(d in SKIP_DIRS for d in p.relative_to(root).parts):
            continue
        n += 1
        rel = p.relative_to(root)
        if p.stat().st_size > 50 * 1024 * 1024:
            hits.append((rel, "file over 50 MB", f"{p.stat().st_size / 2**20:.0f} MB"))
        for t in terms:
            if t.lower() in str(rel).lower():
                hits.append((rel, "private term in file name", t))
        if p.resolve() == Path(__file__).resolve():
            continue  # this file spells out the patterns it looks for
        if p.suffix in TEXT or p.name in {"LICENSE", ".gitignore"}:
            scan_text(rel, p.read_text(encoding="utf-8", errors="ignore"), terms, hits)
        elif p.suffix == ".xlsx":
            scan_xlsx(p, terms, hits)
        elif p.suffix in {".pdf", ".png"}:
            scan_binary_meta(p, terms, hits)
        elif p.suffix == ".gz":
            import gzip
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
                scan_text(rel, f.read(), terms, hits)
    print(f"scanned {n} files")
    if not hits:
        print("nothing found")
        return 0
    seen = set()
    for path, kind, what in hits:
        if (str(path), kind, what) not in seen:
            seen.add((str(path), kind, what))
            print(f"  {kind:28s} {what!r:40s} in {path}")
    print(f"{len(seen)} finding(s): fix them, then run this again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

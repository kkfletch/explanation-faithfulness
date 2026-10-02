"""Copy the paper's outputs from a working folder into results/, anonymised.

  python tools/collect_results.py --work C:\\path\\to\\work_folder --annotation C:\\path\\to\\annotation_files

--work        the folder the experiments were run from (it holds results\\<dataset>\\groq,
              results\\testbed and results\\annotation)
--annotation  the folder holding the two filled sheets, annotation_key.csv and
              adjudication_filled.csv (often the same as --work)

Only whitelisted files are copied. On the way:
  * with --rename-label OLD, the condition label OLD is renamed "true_evidence" in every text
    file (use it if your outputs still carry the earlier label for the true-evidence condition),
  * spreadsheet metadata (author, last modified by, comment authors) is cleared,
  * files over 40 MB are gzipped (GitHub refuses files over 100 MB).
Run tools/check_anonymity.py afterwards.
"""
from __future__ import annotations

import argparse
import gzip
import re
import shutil
from pathlib import Path

DATASETS = ["ml1m", "rtr", "douban_book", "douban_music", "douban_movie"]
GROQ = ["texts_v1.jsonl", "texts_v2.jsonl", "results_v1.json", "results_v2.json", "summary.md", "summary_v1.md",
        "summary_v2.md", "cache.jsonl", "texts.jsonl", "results.json"]
TESTBED = ["scores.csv", "scores_local.csv", "run.json", "cache.jsonl", "llm_texts_extractor_b.jsonl"]
ANALYSIS = ["detection.csv", "detection.md", "means.csv", "extractors.md", "llm_texts_extractor_agreement.csv",
            "detection_heatmap.png"]
ANNOT_OUT = ["annotation_report.md", "adjudication.csv"]
ANNOT_IN = ["annotation_sheet_annotator_1.xlsx", "annotation_sheet_annotator_2.xlsx", "annotation_key.csv",
            "adjudication_filled.csv"]
TEXT = {".jsonl", ".json", ".csv", ".md", ".txt"}
BIG = 40 * 1024 * 1024
LABEL = None  # set from --rename-label


def put(src: Path, dst: Path, log):
    if not src.exists():
        log["missing"].append(str(src))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT:
        s = src.read_text(encoding="utf-8")
        dst.write_text(LABEL.sub("true_evidence", s) if LABEL else s, encoding="utf-8")
    elif src.suffix == ".xlsx":
        scrub_xlsx(src, dst)
    else:
        shutil.copy(src, dst)
    if dst.stat().st_size > BIG:
        with open(dst, "rb") as f, gzip.open(str(dst) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
        dst.unlink()
        log["gzipped"].append(str(dst) + ".gz")
    log["copied"] += 1


def scrub_xlsx(src: Path, dst: Path):
    """Clear author fields inside the .xlsx package without re-saving the workbook: re-saving with
    openpyxl would drop the cached results of formula cells, which the scoring script reads."""
    import zipfile
    tags = [r"(<dc:creator>)(.*?)(</dc:creator>)", r"(<cp:lastModifiedBy>)(.*?)(</cp:lastModifiedBy>)",
            r"(<Company>)(.*?)(</Company>)", r"(<Manager>)(.*?)(</Manager>)", r"(<author>)(.*?)(</author>)",
            r'(<person displayName=")([^"]*)(")', r'(userId=")([^"]*)(")']
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            n = item.filename
            if n.startswith("docProps/") or "comments" in n or "persons" in n or "threadedComments" in n:
                t = data.decode("utf-8")
                for rx in tags:
                    t = re.sub(rx, r"\1anonymous\3", t)
                data = t.encode("utf-8")
            if LABEL is not None and n.startswith("xl/sharedStrings"):
                t = data.decode("utf-8")
                data = re.sub(r"(<t[^>]*>)" + LABEL.pattern + r"(</t>)", r"\1true_evidence\2", t).encode("utf-8")
            zout.writestr(item, data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--annotation", default=None)
    ap.add_argument("--rename-label", default=None, help="old name of the true-evidence condition label")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = ap.parse_args(argv)
    global LABEL
    if a.rename_label:
        LABEL = re.compile(r"(?<![A-Za-z_])" + re.escape(a.rename_label) + r"(?![A-Za-z_])")
    w, out = Path(a.work) / "results", Path(a.out)
    ann = Path(a.annotation or a.work)
    log = {"copied": 0, "missing": [], "gzipped": []}
    for ds in DATASETS:
        for f in GROQ:
            if (w / ds / "groq" / f).exists():
                put(w / ds / "groq" / f, out / ds / "groq" / f, log)
        for f in TESTBED:
            put(w / "testbed" / ds / f, out / "testbed" / ds / f, log)
    for f in ANALYSIS:
        put(w / "testbed" / "analysis" / f, out / "testbed" / "analysis" / f, log)
    for f in ANNOT_OUT:
        put(w / "annotation" / f, out / "annotation" / f, log)
    for f in ANNOT_IN:
        put(ann / f, out / "annotation" / "inputs" / f, log)
    for ds in DATASETS:
        if not (out / ds / "groq" / "texts_v2.jsonl").exists():
            log["missing"].append(f"{w / ds / 'groq' / 'texts_v2.jsonl'} (LLM explanations)")
    print(f"copied {log['copied']} files into {out}")
    for g in log["gzipped"]:
        print(f"  gzipped (over 40 MB): {g}")
    if log["missing"]:
        print("not found (check the paths, or ignore if that output does not exist):")
        for m in log["missing"]:
            print("  " + m)
    print("Next: python tools/check_anonymity.py --terms <your private terms file>")


if __name__ == "__main__":
    main()

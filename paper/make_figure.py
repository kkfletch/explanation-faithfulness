"""Rebuild fig_detection.pdf from testbed_analyze's detection.csv.
   python make_figure.py path/to/detection.csv"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

det = pd.read_csv(sys.argv[1])
_a = det[det.column == "sf1_a"].set_index("corruption").auroc.round(2)
_b = det[det.column == "sf1_b"].set_index("corruption").auroc.round(2)
assert _a.equals(_b), "extractors A and B differ at 2 decimals: show them as separate rows"
rows = [("sf1_a", "Statement-F1 (extr. A or B)"),
        ("judge_with_evidence", "LLM judge, with evidence"), ("nli", "NLI, mean entailment"),
        ("nli_nocontra", "NLI, 1 $-$ max contradiction"),
        ("fasc", "FASC-style units"), ("judge_no_evidence", "LLM judge, no evidence"),
        ("bertscore", "BERTScore"), ("baa", "BAA (keywords)"), ("rubric_pass", "FIRE-style rubric"),
        ("rouge_l", "ROUGE-L")]
rows = [r for r in rows if (det.column == r[0]).any()]
cols = ["C1 sign flip", "C2 magnitude", "C3 factor swap", "C4 fabricated factor", "C5 omission",
        "C6 net change", "false alarm: C0 vs C0p"]
lab = ["Sign\nflip", "Magni-\ntude", "Factor\nswap", "Fabri-\ncated", "Omis-\nsion", "Net\nchange", "Para-\nphrase"]
M = np.array([[det[(det.column == c) & (det.corruption == k)].auroc.iloc[0] for k in cols] for c, _ in rows])
fig, ax = plt.subplots(figsize=(4.8, 0.3 * len(rows) + 0.5))
d = np.ma.masked_array(M, mask=np.zeros_like(M, bool)); d.mask[:, -1] = True
f = np.ma.masked_array(M, mask=np.ones_like(M, bool)); f.mask[:, -1] = False
ax.imshow(d, cmap="Blues", vmin=0.5, vmax=1.15, aspect="auto")
ax.imshow(f, cmap="Reds", vmin=0.5, vmax=1.3, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                fontweight="bold" if (j < 6 and M[i, j] >= 0.95) else "normal",
                color="0.45" if M[i, j] < 0.5 else "black")
ax.set_xticks(range(len(lab)), lab, fontsize=7)
ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=7)
n_ev = sum(r[0] in ("sf1_a", "sf1_b", "judge_with_evidence", "nli", "nli_nocontra") for r in rows)
ax.axhline(n_ev - 0.5, color="black", lw=0.8)
ax.axvline(5.5, color="white", lw=3)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig("fig_detection.pdf")
fig.savefig("fig_detection.png", dpi=200)

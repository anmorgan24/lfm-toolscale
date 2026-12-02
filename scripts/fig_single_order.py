"""Figure: MiniCPM5's single-order laptop runs, where the drop at 108 coincides with search_contacts joining.

  python3 -I fig_single_order.py <repo_root> <out_dir>

Matches the style of the repo's scripts/make_figures.py (MiniCPM5 orange, red for lookups).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ORANGE, RED, LIGHT_RED = "#e08e3c", "#c0392b", "#e8a39b"
INK, QUIET, GRID = "#1f2328", "#57606a", "#e6e9ed"
SIZES = [18, 36, 72, 108]

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": QUIET, "axes.labelcolor": QUIET, "xtick.color": QUIET,
    "ytick.color": QUIET, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": INK,
    "svg.fonttype": "none",
})

# Accuracy and intervals from the laptop summary (order 0, 30 requests per size).
summary = {}
for r in csv.DictReader(open(ROOT / "results" / "laptop" / "summary.csv")):
    stem = Path(r["file"]).stem
    if r["model"] == "minicpm5" and stem.endswith("_latency_greedy") and stem.split("_")[0].isdigit():
        summary[int(r["size"])] = r
acc = [float(summary[s]["accuracy"]) for s in SIZES]
lo = [float(summary[s]["ci_low"]) for s in SIZES]
hi = [float(summary[s]["ci_high"]) for s in SIZES]
n = int(summary[108]["n"])

# Mistakes at 108, from the raw outputs.
gold = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "eval_set.jsonl")}
outs = [json.loads(l) for l in open(ROOT / "results" / "laptop" / "minicpm5" / "108_latency_greedy.jsonl")]


def names(calls):
    if not calls:
        return []
    calls = calls if isinstance(calls, list) else json.loads(calls)
    return sorted(c.get("name") or c.get("function", {}).get("name") for c in calls)


search_contacts = other_lookup = other_wrong = 0
for o in outs:
    g, got = sorted(c["name"] for c in json.loads(gold[o["id"]]["calls"])), names(o["calls"])
    if g == got:
        continue
    if "search_contacts" in got:
        search_contacts += 1
    elif any(t.startswith(("search_", "list_", "get_")) for t in got if t not in g):
        other_lookup += 1
    else:
        other_wrong += 1
s108 = summary[108]
arg_errors = int(s108["argument_error"])
total_wrong = n - int(s108["correct"])
assert search_contacts + other_lookup + other_wrong + arg_errors == total_wrong, "mistake counts don't add up"
assert other_lookup + search_contacts == int(s108["sub_lookup"]), "lookup count disagrees with summary.csv"

fig, ax1 = plt.subplots(figsize=(6.2, 4.2))

# Left: accuracy by catalog size, one arrival order.
x = range(len(SIZES))
ax1.vlines(x, lo, hi, color=ORANGE, alpha=0.35, linewidth=6, zorder=1)
ax1.plot(x, acc, color=ORANGE, linewidth=2, marker="o", markersize=8,
         markeredgecolor="white", markeredgewidth=1.5, zorder=3)
for i, a in enumerate(acc):
    ax1.text(i + 0.12, a, f"{a:.0%}", va="center", color=INK, fontsize=10)
ax1.annotate("search_contacts\njoins the catalog", xy=(3, acc[3]), xytext=(1.7, 0.47),
             color=RED, fontsize=9.5, ha="center",
             arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.2))
ax1.set_xticks(list(x), [str(s) for s in SIZES])
ax1.set_xlim(-0.4, 3.6)
ax1.set_ylim(0.35, 1.02)
ax1.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax1.grid(axis="y", color=GRID)
ax1.set_axisbelow(True)
ax1.set_xlabel("tools in the catalog")
ax1.set_ylabel("accuracy")
ax1.set_title("MiniCPM5 with one arrival order", loc="left", pad=26)
ax1.text(0, 1.03, f"Laptop runs, {n} requests per size. Bands: 95% intervals.",
         transform=ax1.transAxes, color=QUIET, fontsize=9.5)

fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"fig_single_order.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("acc", acc, "ci", list(zip(lo, hi)))
print("search_contacts", search_contacts, "other_lookup", other_lookup, "other_wrong", other_wrong, "args", arg_errors)

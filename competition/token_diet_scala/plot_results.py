"""Plot Multi-LCB Scala (131 problems x 3 seeds) results: accuracy vs tokens, bars, length CDF, outcome mix.

Reads results/<run_id>/graded.jsonl (rows from modal_grade_scala.py) for each run that exists,
writes PNGs and summary.csv to results/plots/.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CAP = 28672

# (run_id, label, color): Diet-Coke palette, fixed per model (adapter red, base black / mid grey, B60 light grey).
RUNS = [
    ("scala131-base-low", "Base, low effort", "#7a7f87"),
    ("scala131-base-high", "Base, high effort", "#111111"),
    ("scala131-a60-high", "A60 (adaptive), high", "#e41e2b"),
    ("scala131-b60-high", "B60, high", "#b3b3b3"),
]
# Outcome buckets -> (name, status keys, bar color, label color); wrong answer / runtime / TLE share one bucket.
OUTCOMES = [
    ("Pass", {"pass"}, "#2f7d4a", "#ffffff"),
    ("Wrong answer / runtime / TLE", {"wrong_answer", "runtime_error", "tle"}, "#e41e2b", "#ffffff"),
    ("Compile error", {"compile_error"}, "#f08a24", "#111111"),
    ("No code", {"no_code"}, "#7a7f87", "#111111"),
    ("Truncated at cap", {"truncated"}, "#c8ccd2", "#111111"),
]
INK, INK2, GRID, BG, SPINE = "#111111", "#3a3d42", "#c8ccd2", "#e9ebee", "#8a9099"
TITLE = {"fontfamily": "DejaVu Serif", "fontweight": "bold"}

plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": SPINE, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titlecolor": INK,
})


def save(fig, out: Path):
    fig.savefig(out)
    fig.savefig(out.with_name(f"{out.stem}_transparent.png"), transparent=True)


def summarize(rows: list[dict]) -> dict:
    seeds = sorted({r["experiment_seed"] for r in rows})
    per_seed = {s: float(np.mean([r["all_passed"] for r in rows if r["experiment_seed"] == s])) for s in seeds}
    return {
        "n": len(rows), "seeds": seeds, "per_seed": per_seed,
        "pass": float(np.mean([r["all_passed"] for r in rows])),
        "tokens": float(np.mean([r["total_tokens"] for r in rows])),
        "median_tokens": float(np.median([r["total_tokens"] for r in rows])),
        "lengths": np.array([r["total_tokens"] for r in rows]),
        "status": Counter(r["status"] for r in rows),
    }


def plot_frontier(data, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rid, label, color in RUNS:
        if rid not in data:
            continue
        d = data[rid]
        ps = [100 * v for v in d["per_seed"].values()]
        ax.scatter([d["tokens"]] * len(ps), ps, s=22, color=color, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter(d["tokens"], 100 * d["pass"], s=90, color=color, edgecolors=BG, linewidths=2, zorder=3,
                   label=label)
        ax.annotate(f"{label}\n{100 * d['pass']:.1f}%, {d['tokens']:,.0f} tok", (d["tokens"], 100 * d["pass"]),
                    xytext=(-8, 8) if "a60" in rid else (8, -22) if "b60" in rid else (10, -30) if rid.endswith("base-high") else (8, 6),
                    ha="right" if "a60" in rid else "left", textcoords="offset points", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Mean completion tokens per attempt (log scale)")
    ax.set_ylabel("pass@1 (%)")
    ax.set_title("Accuracy vs tokens: up and left is better", pad=18, **TITLE)
    ax.text(0, 1.01, "Large dot = mean of 3 seeds, small dots = each seed. Multi-LCB Scala, 131 problems.",
            transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")
    ax.margins(x=0.35, y=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, out)
    plt.close(fig)


def plot_bars(data, out: Path):
    present = [(rid, label, color) for rid, label, color in RUNS if rid in data]
    y = np.arange(len(present))
    colors = [color for _, _, color in present]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.7 * len(present) + 1.6), sharey=True)
    pas = [100 * data[rid]["pass"] for rid, _, _ in present]
    lo = [p - 100 * min(data[rid]["per_seed"].values()) for p, (rid, _, _) in zip(pas, present)]
    hi = [100 * max(data[rid]["per_seed"].values()) - p for p, (rid, _, _) in zip(pas, present)]
    a1.barh(y, pas, height=0.55, color=colors, edgecolor=BG, linewidth=2)
    a1.errorbar(pas, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
    for yi, p, h in zip(y, pas, hi):
        a1.text(p + h + 0.8, yi, f"{p:.1f}%", va="center", color=INK, fontsize=9)
    a1.set_title("pass@1 (%), whiskers = seed range", **TITLE)
    a1.set_xlim(0, max(pas) * 1.3)
    toks = [data[rid]["tokens"] for rid, _, _ in present]
    a2.barh(y, toks, height=0.55, color=colors, edgecolor=BG, linewidth=2)
    for yi, t in zip(y, toks):
        a2.text(t + max(toks) * 0.02, yi, f"{t:,.0f}", va="center", color=INK, fontsize=9)
    a2.set_title("Mean completion tokens per attempt", **TITLE)
    a2.set_xlim(0, max(toks) * 1.2)
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    a1.set_yticks(y, [label for _, label, _ in present])
    a1.invert_yaxis()
    fig.tight_layout()
    save(fig, out)
    plt.close(fig)


def plot_cdf(data, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rid, label, color in RUNS:
        if rid not in data:
            continue
        xs = np.sort(data[rid]["lengths"])
        ax.step(xs, np.arange(1, len(xs) + 1) / len(xs) * 100, where="post", color=color, linewidth=2, label=label)
    ax.axvline(CAP, color=INK2, linestyle="--", linewidth=1.2)
    ax.text(CAP, 3, f" {CAP:,}-token cap ", color=INK2, fontsize=8.5, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("Completion tokens per attempt (log scale)")
    ax.set_ylabel("Attempts at or below this length (%)")
    ax.set_title("Answer length distribution", **TITLE)
    ax.set_ylim(0, 102)
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, out)
    plt.close(fig)


def plot_outcomes(data, out: Path):
    present = [(rid, label) for rid, label, _ in RUNS if rid in data]
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(present) + 1.8))
    y = np.arange(len(present))
    left = np.zeros(len(present))
    for name, keys, color, text_color in OUTCOMES:
        vals = np.array([100 * sum(data[rid]["status"][k] for k in keys) / data[rid]["n"] for rid, _ in present])
        ax.barh(y, vals, left=left, height=0.55, color=color, edgecolor=BG, linewidth=2, label=name)
        for yi, l, v in zip(y, left, vals):
            if v >= 4:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color=text_color, fontsize=8.5)
        left += vals
    ax.set_yticks(y, [label for _, label in present])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of attempts (%)")
    ax.set_title("Where attempts end up", **TITLE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(OUTCOMES), fontsize=8.5)
    save(fig, out)
    plt.close(fig)


def write_summary(data, out: Path):
    keys = [k for _, ks, _, _ in OUTCOMES for k in sorted(ks)]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "label", "n", "seeds", "pass_at_1", "pass_seed_min", "pass_seed_max",
                    "mean_tokens", "median_tokens", *keys])
        for rid, label, _ in RUNS:
            if rid not in data:
                continue
            d = data[rid]
            w.writerow([rid, label, d["n"], " ".join(map(str, d["seeds"])), f"{d['pass']:.4f}",
                        f"{min(d['per_seed'].values()):.4f}", f"{max(d['per_seed'].values()):.4f}",
                        f"{d['tokens']:.0f}", f"{d['median_tokens']:.0f}", *[d["status"][k] for k in keys]])
            print(f"{label:24} n={d['n']:4} pass@1={100 * d['pass']:5.1f}%  mean tok={d['tokens']:7,.0f}  "
                  f"per-seed={[round(100 * v, 1) for v in d['per_seed'].values()]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=HERE / "results")
    args = ap.parse_args()
    data = {}
    for rid, _, _ in RUNS:
        p = args.results / rid / "graded.jsonl"
        if p.exists():
            data[rid] = summarize([json.loads(line) for line in p.open()])
    if not data:
        raise SystemExit(f"no graded.jsonl under {args.results}")
    out = args.results / "plots"
    out.mkdir(exist_ok=True)
    plot_frontier(data, out / "pass_vs_tokens.png")
    plot_bars(data, out / "pass_and_tokens_bars.png")
    plot_cdf(data, out / "length_cdf.png")
    plot_outcomes(data, out / "outcomes.png")
    write_summary(data, out / "summary.csv")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

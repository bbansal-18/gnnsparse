#!/usr/bin/env python
"""Draw the charts and fill in the README's results table from bench/results/*.csv.

    python bench/make_figures.py           # rewrite both
    python bench/make_figures.py --check   # fail if the README does not match the CSV files

gnnsparse appears with its default settings (int64 indices, index check on). PyTorch appears
with whichever of its variants was fastest for that op and graph.
"""

import argparse
import csv
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
README = BENCH.parent / "README.md"
START, END = "<!-- results:start -->\n", "<!-- results:end -->"
OPS = {
    "spmm": "SpMM",
    "gather": "Gather",
    "scatter_add": "Scatter-add",
    "train_step": "LightGCN training step",
}
GRAPHS = {"ml-100k": "MovieLens-100K", "ml-1m": "MovieLens-1M", "gowalla": "Gowalla"}
COLORS = {"gnnsparse": "#257de0", "torch": "#f47230", "scipy": "#00b894"}
LABELS = {
    "gnnsparse": "gnnsparse",
    "torch": "PyTorch (fastest tried)",
    "scipy": "SciPy (1 thread)",
}
TEXT = "#333333"


def load(device):
    path = BENCH / "results" / f"{device}.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["default_threads"] == "1"]
    for r in rows:
        r["ms"] = float(r["median_ms"])
    return rows


def pick(rows, graph, op, library):
    """The row to report for one library, or None if it was not measured."""
    found = [r for r in rows if (r["graph"], r["op"], r["library"]) == (graph, op, library)]
    if library == "gnnsparse":
        found = [r for r in found if r["variant"] not in ("int32 indices", "index check off")]
    return min(found, key=lambda r: r["ms"], default=None)


def ms(x):
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def hardware(rows):
    r = rows[0]
    where = f", {r['threads']} threads" if r["device"] == "cpu" else ""
    return f"{r['machine']}{where}, PyTorch {r['torch']}"


def table(device, rows):
    lines = [
        f"**{'CPU' if device == 'cpu' else 'GPU'}** ({hardware(rows)}; "
        f"[all measurements](bench/results/{device}.csv)):",
        "",
        "| Gowalla, ms per call | gnnsparse | PyTorch | Fastest PyTorch variant tried | Ratio |",
        "|---|---|---|---|---|",
    ]
    for op, title in OPS.items():
        a, b = (pick(rows, "gowalla", op, lib) for lib in ("gnnsparse", "torch"))
        ratio = f"{b['ms'] / a['ms']:.1f}x"
        lines.append(f"| {title} | {ms(a['ms'])} | {ms(b['ms'])} | {b['variant']} | {ratio} |")
    # The fastest training variant has a hand-written backward; also report the best without.
    ours = pick(rows, "gowalla", "train_step", "gnnsparse")
    plain = pick(
        [r for r in rows if "custom" not in r["variant"]], "gowalla", "train_step", "torch"
    )
    lines += [
        "",
        f"Training with PyTorch's built-in gradients only: {ms(plain['ms'])} ms at best "
        f"({plain['variant']}), {plain['ms'] / ours['ms']:.1f}x our time.",
    ]
    return lines


def memory(rows):
    r = next(r for r in rows if r["graph"] == "gowalla")
    n, nnz = int(r["nodes"]), int(r["nnz"])
    csr64, csr32 = (nnz * (4 + w) + (n + 1) * w for w in (8, 4))
    return (
        f"Memory for the same Gowalla matrix ({n:,} nodes, {nnz:,} stored values, float32), "
        f"computed from its size: {n * n * 4 / 1e9:.1f} GB dense, {csr64 / 1e6:.1f} MB as CSR "
        f"with int64 indices, {csr32 / 1e6:.1f} MB with int32 indices."
    )


def readme_section(results):
    parts = ["\n".join(table(d, rows)) for d, rows in results.items() if rows]
    parts += [f"![Benchmark charts, {d}](bench/figures/{d}.png)" for d in results if results[d]]
    return "\n" + "\n\n".join([*parts, memory(results["cpu"])]) + "\n\n"


def draw(device, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graphs = [g for g in GRAPHS if any(r["graph"] == g for r in rows)]
    fig, axes = plt.subplots(1, len(OPS), figsize=(13, 3.5), dpi=150)
    handles = {}
    for ax, (op, title) in zip(axes, OPS.items()):
        libraries = [lib for lib in LABELS if pick(rows, graphs[0], op, lib)]
        width = 0.8 / len(libraries)
        for k, lib in enumerate(libraries):
            values = [pick(rows, g, op, lib)["ms"] for g in graphs]
            x = [i + (k - (len(libraries) - 1) / 2) * width for i in range(len(graphs))]
            # The white edge leaves a thin gap between neighboring bars.
            bars = ax.bar(x, values, width, color=COLORS[lib], edgecolor="white", linewidth=1.5)
            handles.setdefault(LABELS[lib], bars)
            ax.bar_label(bars, [ms(v) for v in values], padding=2, fontsize=6.5, color=TEXT)
        ax.margins(y=0.12)
        ax.set_xticks(range(len(graphs)), [GRAPHS[g].replace("-", "\n", 1) for g in graphs])
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.grid(True, axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Median time per call (ms)", fontsize=8, color=TEXT)
    top = dict(loc="upper center", bbox_to_anchor=(0.5, 0.94), frameon=False, fontsize=8)
    fig.legend(handles.values(), handles.keys(), ncol=len(handles), **top)
    fig.suptitle(hardware(rows), fontsize=10, color=TEXT, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = BENCH / "figures" / f"{device}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white", metadata={"Software": None})
    print(f"wrote bench/figures/{out.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    results = {device: load(device) for device in ("cpu", "cuda")}
    text = README.read_text()
    before, rest = text.split(START)
    new = before + START + readme_section(results) + END + rest.split(END)[1]
    if args.check:
        if new != text:
            sys.exit("README results are out of date; run: python bench/make_figures.py")
        print("README results match bench/results/")
        return
    README.write_text(new)
    for device, rows in results.items():
        if rows:
            draw(device, rows)


if __name__ == "__main__":
    main()

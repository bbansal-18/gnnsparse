#!/usr/bin/env python
"""Fill in the README's Gowalla training results from bench/results/gowalla-seed*.{csv,json}.

    python bench/make_training_results.py           # rewrite the section
    python bench/make_training_results.py --check   # fail if the README does not match

The files are the logs of examples/lightgcn_gowalla.py. The table reports the last epoch of
every run, never the best one, because the metrics are computed on the test set.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- training:start -->\n", "<!-- training:end -->"
METRICS = ("recall@20", "ndcg@20")
SEEDS = [0, 1, 2]
# The paper's 3-layer setting. A run with anything else is not comparable, so it is refused.
SETTINGS = {
    "dataset": "gowalla",
    "epochs": 1000,
    "dim": 64,
    "layers": 3,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 2048,
    "k": 20,
}


def load(folder):
    """[(settings, last row, training seconds)] by seed, or [] if there are no logs yet."""
    runs = []
    for path in sorted(folder.glob("gowalla-seed*.csv")):
        info = json.loads(path.with_suffix(".json").read_text())
        wrong = [k for k, v in SETTINGS.items() if info[k] != v]
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if wrong or [int(r["epoch"]) for r in rows] != list(range(1, SETTINGS["epochs"] + 1)):
            sys.exit(f"{path.name}: unfinished, or different settings: {wrong}")
        runs.append((info, rows[-1], sum(float(r["train_seconds"]) for r in rows)))
    if runs and [info["seed"] for info, _, _ in runs] != SEEDS:
        sys.exit(f"expected seeds {SEEDS}, one log each")
    return runs


def section(runs):
    if not runs:
        return ""
    values = {m: [float(last[m]) for _, last, _ in runs] for m in METRICS}
    ours = [f"{statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}" for v in values.values()]
    where = " and ".join(sorted({f"{i.get('gpu', i['machine'])}" for i, _, _ in runs}))
    hours = statistics.mean(seconds for _, _, seconds in runs) / 3600
    return f"""
## Training results

LightGCN on Gowalla with the paper's 3-layer settings, after 1,000 epochs:

| | Recall@20 | NDCG@20 |
|---|---|---|
| gnnsparse, mean ± standard deviation of 3 seeds | {ours[0]} | {ours[1]} |
| [LightGCN paper](https://arxiv.org/abs/2002.02126), Table 3 | 0.1823 | 0.1555 |
| [Authors' PyTorch code](https://github.com/gusye1234/LightGCN-PyTorch#results), 1 seed | \
0.1824 | 0.1547 |

These are the scores at the last epoch, not the best epoch, and nothing was tuned on the test
set. One run took about {hours:.1f} hours of training on a {where}. The logs are in
[bench/results](bench/results).

"""


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("--logs", type=Path, default=ROOT / "bench" / "results")
    p.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = p.parse_args()
    text = args.readme.read_text()
    before, rest = text.split(START)
    new = before + START + section(load(args.logs)) + END + rest.split(END)[1]
    if args.check:
        if new != text:
            sys.exit("Training results are out of date; run: python bench/make_training_results.py")
        print("README training results match the logs")
        return
    args.readme.write_text(new)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train LightGCN with gnnsparse and log Recall@20 and NDCG@20.

    python scripts/download_data.py gowalla
    python examples/lightgcn_gowalla.py --epochs 1000 --seed 0

    python scripts/download_data.py ml-100k
    python examples/lightgcn_gowalla.py --dataset ml-100k --epochs 60     # under a minute

Hyperparameters default to the paper's Gowalla setting. Results go to
runs/<dataset>-seed<seed>.csv, with the settings and library versions in a .json next to it.
After an interruption, run the same command with --resume.

The test set is only for reporting: do not pick the best epoch or tune settings on it.
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch

import gnnsparse
from gnnsparse.data import BPRSampler, datasets, load
from gnnsparse.metrics import evaluate
from gnnsparse.models import LightGCN

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", choices=datasets.NAMES, default="gowalla")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4, help="on batch embeddings only")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=10, help="epochs between evaluations")
    p.add_argument("--checkpoint-every", type=int, default=100, help="epochs between saves")
    p.add_argument("--seed", type=int, default=0, help="initialization and sampling")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=None, help="path of the .csv log")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    return p.parse_args()


def save_checkpoint(path, **state):
    partial = path.with_suffix(".tmp")  # an interruption must not damage the last good one
    torch.save(state, partial)
    partial.replace(path)


def load_checkpoint(path, settings):
    """The saved state, or None if there is none. Refuses to mix two configurations."""
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    changed = [k for k in state["settings"] if state["settings"][k] != settings[k]]
    if changed:
        raise SystemExit(f"{path} was written with different settings: {', '.join(changed)}")
    return state


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    data = load(args.dataset, args.data_dir)
    print(data)
    model = LightGCN(data.adjacency(args.device), data.n_users, data.n_items, args.dim, args.layers)
    sampler = BPRSampler(data.train, args.batch_size, args.seed, args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out = args.out or ROOT / "runs" / f"{args.dataset}-seed{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out.with_suffix(".pt")
    run_only = (
        "data_dir",
        "out",
        "resume",
        "epochs",
        "device",
        "checkpoint_every",
    )  # may differ after a resume
    settings = {k: v for k, v in vars(args).items() if k not in run_only}
    state, rows = load_checkpoint(checkpoint, settings) if args.resume else None, []
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        with open(out, newline="") as f:  # drop epochs logged after the checkpoint
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= state["epoch"]]
        print(f"resuming after epoch {state['epoch']}")
    info = dict(
        settings,
        epochs=args.epochs,
        device=args.device,
        torch=torch.__version__,
        gnnsparse=gnnsparse.__version__,
        threads=torch.get_num_threads(),
        machine=f"{platform.system()} {platform.machine()}",
    )
    if args.device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(args.device)
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")

    metrics = [f"recall@{args.k}", f"ndcg@{args.k}"]
    with open(out, "w", newline="") as f:
        log = csv.DictWriter(f, ["epoch", "loss", "train_seconds", *metrics])
        log.writeheader()
        log.writerows(rows)
        for epoch in range(len(rows) + 1, args.epochs + 1):
            start, total = time.perf_counter(), 0.0
            for users, pos, neg in sampler:
                loss = model.loss(users, pos, neg, args.weight_decay)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
            row = {
                "epoch": epoch,
                "loss": f"{total / len(sampler):.6f}",
                "train_seconds": f"{time.perf_counter() - start:.3f}",
            }
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                with torch.no_grad():
                    scores = evaluate(*model.embeddings(), data, args.k)
                row.update({m: f"{v:.6f}" for m, v in scores.items()})
            log.writerow(row)
            f.flush()
            if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
                save_checkpoint(
                    checkpoint,
                    epoch=epoch,
                    settings=settings,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    sampler=sampler.state_dict(),
                )
            print("  ".join(f"{k} {v}" for k, v in row.items()), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

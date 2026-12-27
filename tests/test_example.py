"""The training script, run the way a user runs it, on a small file in MovieLens format."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "lightgcn_gowalla.py"


@pytest.fixture
def train(tmp_path, dev):
    rng = np.random.default_rng(0)
    (tmp_path / "ml-100k").mkdir()
    pairs = sorted({(int(u), int(i)) for u, i in rng.integers(0, 50, (900, 2))})
    text = "".join(f"{u}\t{i}\t5\t0\n" for u, i in pairs)
    (tmp_path / "ml-100k" / "u.data").write_text(text)

    def run(out, *extra, ok=True):
        base = ["--dataset", "ml-100k", "--data-dir", tmp_path, "--device", dev.type]
        base += [
            "--eval-every",
            2,
            "--checkpoint-every",
            2,
            "--batch-size",
            128,
            "--dim",
            8,
            "--out",
            tmp_path / out,
        ]
        cmd = [sys.executable, SCRIPT, *base, *extra]
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
        assert (p.returncode == 0) == ok, p.stderr
        if not ok:
            return p.stderr
        with open(tmp_path / out, newline="") as f:
            return list(csv.DictReader(f))

    return run


def test_resumed_run_matches_an_uninterrupted_one(train, tmp_path, dev):
    full = train("full.csv", "--epochs", 6)
    train("cut.csv", "--epochs", 4)
    with open(tmp_path / "cut.csv", "a") as f:
        f.write("5,9.9,9.9,,\n")  # an epoch that was logged but never checkpointed
    resumed = train("cut.csv", "--epochs", 6, "--resume")
    assert [r["epoch"] for r in resumed] == [str(e) for e in range(1, 7)]
    assert float(full[-1]["loss"]) < float(full[0]["loss"])
    tol = 1e-3 if dev.type == "cuda" else 0  # GPU scatter-add order varies between runs
    for a, b in zip(full, resumed):
        assert float(a["loss"]) == pytest.approx(float(b["loss"]), rel=tol, abs=0)
        assert a["recall@20"] == b["recall@20"] or dev.type == "cuda"
        assert bool(a["recall@20"]) == (int(a["epoch"]) % 2 == 0)


def test_resume_refuses_different_settings(train):
    train("a.csv", "--epochs", 2)
    assert "lr" in train("a.csv", "--epochs", 4, "--resume", "--lr", 0.1, ok=False)


def test_resume_without_a_checkpoint_starts_fresh(train):
    assert len(train("new.csv", "--epochs", 1, "--resume")) == 1

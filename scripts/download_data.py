#!/usr/bin/env python
"""Download the Gowalla user-item dataset (LightGCN split) into data/gowalla/.

    python scripts/download_data.py

Source: the LightGCN reference implementation (He et al., SIGIR 2020),
github.com/gusye1234/LightGCN-PyTorch, folder data/gowalla, derived from the SNAP
loc-gowalla check-ins (snap.stanford.edu/data/loc-gowalla.html). About 6 MB.

Format: one line per user, "user_id item_id item_id ...", 0-based ids.
train.txt is what LightGCN builds its propagation matrix from; test.txt holds the
held-out interactions.
"""

import shutil
import ssl
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "gowalla"
BASE = "https://raw.githubusercontent.com/gusye1234/LightGCN-PyTorch/master/data/gowalla/"
FILES = ["train.txt", "test.txt"]


def fetch(url, dest):
    """Download with certificate verification. The python.org macOS installer ships
    without root certificates, so prefer certifi's bundle, then fall back to curl."""
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, timeout=60, context=ctx) as r, open(dest, "wb") as f:
            f.write(r.read())
    except urllib.error.URLError as e:
        if shutil.which("curl") is None:
            raise
        print(f"  urllib failed ({e.reason}); retrying with curl", flush=True)
        subprocess.run(["curl", "-fsSL", "--max-time", "120", "-o", str(dest), url], check=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = DEST / name
        if path.exists() and path.stat().st_size > 0:
            print(f"{path.relative_to(ROOT)} already present ({path.stat().st_size:,} bytes)")
            continue
        tmp = path.with_suffix(".part")
        print(f"downloading {name} ...", flush=True)
        fetch(BASE + name, tmp)
        tmp.rename(path)
        print(f"  wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

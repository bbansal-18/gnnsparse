#!/usr/bin/env python
"""Download datasets into data/, which git ignores.

    python scripts/download_data.py gowalla ml-100k ml-1m

gowalla  The train/test split published with the LightGCN authors' PyTorch code,
         github.com/gusye1234/LightGCN-PyTorch, derived from the SNAP loc-gowalla
         check-ins (snap.stanford.edu/data/loc-gowalla.html). About 6 MB.
ml-100k  MovieLens ratings from GroupLens (grouplens.org/datasets/movielens). 5 MB and
ml-1m    6 MB zipped. Their license does not allow redistribution; see their README files.
"""

import argparse
import io
import shutil
import ssl
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
GOWALLA = "https://raw.githubusercontent.com/gusye1234/LightGCN-PyTorch/master/data/gowalla/"
MOVIELENS = "https://files.grouplens.org/datasets/movielens/"
FILES = {  # dataset -> [(file to write, URL, member to extract if the URL is a zip)]
    "gowalla": [(name, GOWALLA + name, None) for name in ("train.txt", "test.txt")],
    "ml-100k": [("u.data", MOVIELENS + "ml-100k.zip", "ml-100k/u.data")],
    "ml-1m": [("ratings.dat", MOVIELENS + "ml-1m.zip", "ml-1m/ratings.dat")],
}


def fetch(url: str) -> bytes:
    """Download with certificate checks. python.org's macOS builds come without root
    certificates, so try certifi's bundle first and fall back to curl."""
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, timeout=60, context=context) as response:
            return response.read()
    except urllib.error.URLError as e:
        if isinstance(e, urllib.error.HTTPError) or shutil.which("curl") is None:
            raise
        print(f"  urllib failed ({e.reason}); retrying with curl", flush=True)
        command = ["curl", "-fsSL", "--max-time", "120", url]
        return subprocess.run(command, check=True, capture_output=True).stdout


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("datasets", nargs="+", choices=sorted(FILES))
    for dataset in p.parse_args().datasets:
        for name, url, member in FILES[dataset]:
            path = DATA / dataset / name
            if path.exists():
                print(f"{dataset}/{name}: already present")
                continue
            content = fetch(url)
            if member:
                content = zipfile.ZipFile(io.BytesIO(content)).read(member)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")  # never leave a half-written file in place
            partial.write_bytes(content)
            partial.rename(path)
            print(f"{dataset}/{name}: {len(content):,} bytes")


if __name__ == "__main__":
    main()

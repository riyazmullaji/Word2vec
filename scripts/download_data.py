"""
download_data.py
================
Downloads, verifies, and extracts the Text8 corpus.

Text8 is a 100 MB preprocessed slice of English Wikipedia (2006 dump)
created by Matt Mahoney.  It is the de facto standard benchmark dataset
for word vector models, making our results directly comparable to numbers
in the literature.

URL: http://mattmahoney.net/dc/text8.zip
MD5: 6c70299b93b7e1f927b42cd8f6ac1a31

Usage
-----
    python scripts/download_data.py [--data-dir data/]
"""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
TEXT8_MD5 = "6c70299b93b7e1f927b42cd8f6ac1a31"
TEXT8_FILENAME = "text8"


def md5(path: Path) -> str:
    """Compute MD5 of a file in 8 MB chunks (avoids loading into memory)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Stream-download `url` to `dest`, showing a tqdm progress bar."""
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()

    total = int(resp.headers.get("Content-Length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=f"Downloading {dest.name}",
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            f.write(chunk)
            bar.update(len(chunk))


def main(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    text8_path = data_dir / TEXT8_FILENAME
    zip_path   = data_dir / "text8.zip"

    # ---- Already extracted? ----
    if text8_path.exists():
        print(f"text8 already exists at {text8_path}  ({text8_path.stat().st_size:,} bytes)")
        return

    # ---- Download zip if needed ----
    if not zip_path.exists():
        print(f"Downloading from {TEXT8_URL} ...")
        download(TEXT8_URL, zip_path)
    else:
        print(f"Found existing zip at {zip_path}, skipping download.")

    # ---- MD5 verification ----
    print("Verifying MD5 checksum ...")
    actual_md5 = md5(zip_path)
    if actual_md5 != TEXT8_MD5:
        raise RuntimeError(
            f"MD5 mismatch: expected {TEXT8_MD5}, got {actual_md5}.\n"
            "The file may be corrupted. Delete it and re-run."
        )
    print(f"  MD5 OK ({actual_md5})")

    # ---- Extract ----
    print(f"Extracting to {data_dir} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)

    print(f"Done.  Text8 corpus: {text8_path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the Text8 corpus.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data",
        help="Directory to save the corpus (default: data/)",
    )
    args = parser.parse_args()
    main(args.data_dir)

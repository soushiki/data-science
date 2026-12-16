"""Download the 3 theft datasets and the DIVIPOLA reference from datos.gov.co (Socrata)."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.config import DATASETS, MANIFEST, RAW_DIR

VIEW_URL = "https://www.datos.gov.co/api/views/{id}/rows.csv?accessType=DOWNLOAD"
SODA_URL = "https://www.datos.gov.co/resource/{id}.csv"
PAGE = 50_000
TIMEOUT = 60
RETRIES = 3


def _request(url: str, params: dict | None = None) -> requests.Response:
    """GET with a 60 s timeout and 3 retries with exponential backoff."""
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, params=params, stream=True, timeout=TIMEOUT)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            wait = 2 ** attempt * 2
            print(f"  request failed ({e}); retry in {wait}s")
            if attempt == RETRIES - 1:
                raise
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _stream_to_disk(url: str, path: Path) -> int:
    r = _request(url)
    n = 0
    with open(path, "wb") as f:
        for block in r.iter_content(1 << 20):
            f.write(block)
            n += len(block)
    return n


def _page_soda(dataset_id: str, path: Path) -> int:
    """Fallback: page the SODA endpoint until a page has fewer than PAGE rows."""
    offset, n = 0, 0
    with open(path, "wb") as f:
        while True:
            r = _request(SODA_URL.format(id=dataset_id),
                         {"$order": ":id", "$limit": PAGE, "$offset": offset})
            body = r.content
            lines = body.count(b"\n")
            # every page repeats the header line; keep it only on the first page
            if offset:
                body = body.split(b"\n", 1)[1] if b"\n" in body else b""
            f.write(body)
            n += len(body)
            print(f"  offset {offset}: ~{max(lines - 1, 0)} rows")
            if lines - 1 < PAGE:
                break
            offset += PAGE
    return n


def _describe(dataset_id: str, path: Path, url: str, downloaded_at: str) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    rows = sum(len(c) for c in pd.read_csv(path, usecols=[0], dtype=str,
                                           keep_default_na=False, chunksize=500_000))
    return {"id": dataset_id, "name": DATASETS[dataset_id], "url": url,
            "downloaded_at_utc": downloaded_at, "bytes": path.stat().st_size,
            "rows": rows, "sha256": h.hexdigest()}


def main(refresh: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    old = {m["id"]: m for m in json.loads(MANIFEST.read_text("utf-8"))["datasets"]} \
        if MANIFEST.exists() else {}
    out = []
    for ds in DATASETS:
        path = RAW_DIR / f"{ds}.csv"
        url = VIEW_URL.format(id=ds)
        if path.exists() and path.stat().st_size and not refresh:
            print(f"{path.name} exists; skipping download (use --refresh)")
            out.append(old.get(ds) or _describe(
                ds, path, url,
                datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")))
            continue
        print(f"downloading {ds} ({DATASETS[ds]})")
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        size = _stream_to_disk(url, path)
        if size == 0:
            print("  0 bytes from the bulk URL; paging the SODA endpoint")
            url = SODA_URL.format(id=ds) + "?$order=:id&$limit=50000&$offset=N"
            _page_soda(ds, path)
        m = _describe(ds, path, url, stamp)
        print(f"  {m['rows']:,} rows, {m['bytes']:,} bytes")
        out.append(m)
    MANIFEST.write_text(json.dumps({"datasets": out}, indent=2, ensure_ascii=False), "utf-8")
    print(f"manifest -> {MANIFEST}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args().refresh)

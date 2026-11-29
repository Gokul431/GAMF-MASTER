"""Verify that the local Stack Overflow files are official releases (writes outputs/results/provenance_official_sources.csv).

For each year the SHA-256 of the local survey_results_public.csv is compared with an official source:
  - 2023, 2024: the Git LFS pointer of the official archive (github.com/StackExchange/Survey), which states the
    SHA-256 and size of the official file;
  - 2025: the local file is compared with (a) the current official archive file and (b) the original release zip
    (survey.stackoverflow.co/datasets/...-2025.zip) as captured by the Internet Archive, because Stack Overflow
    replaced the 2025 file with a second version in November 2025.
Downloads are held in memory only. Retrieval time (UTC) is recorded for every check.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import urllib.request
import zipfile
from datetime import datetime, timezone

import pandas as pd

from gamf.analysis.common import RAW_DIR, RESULTS_DIR

LFS = "https://raw.githubusercontent.com/StackExchange/Survey/main/packages/archive/{y}/results.csv"
WAYBACK = ("https://web.archive.org/web/{ts}id_/https://survey.stackoverflow.co/datasets/stack-overflow-developer-survey-2025.zip",
           ["20250916150131", "20251024003026", "20251130124543"])
UA = {"User-Agent": "thesis-provenance-check/1.0"}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read()


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    rows = []
    local = {y: RAW_DIR / f"so{y}" / "survey_results_public.csv" for y in (2023, 2024, 2025)}
    for y, p in local.items():
        lh, size = sha_file(p), p.stat().st_size
        ptr = get(LFS.format(y=y)).decode()
        oid = next(l.split(":", 1)[1] for l in ptr.splitlines() if l.startswith("oid"))
        osize = int(next(l.split()[1] for l in ptr.splitlines() if l.startswith("size")))
        rows.append({"year": y, "official_source": f"Current official archive file (Git LFS pointer) {LFS.format(y=y)}", "retrieved_utc": now(),
                     "official_sha256": oid, "official_bytes": osize, "local_sha256": lh, "local_bytes": size, "identical": oid == lh})
    url, stamps = WAYBACK
    for ts in stamps:
        u = url.format(ts=ts)
        raw = get(u)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            info = z.getinfo("survey_results_public.csv")
            b = z.read(info)
        rows.append({"year": 2025, "official_source": f"Original release zip, Internet Archive capture {ts}: {u}", "retrieved_utc": now(),
                     "official_sha256": hashlib.sha256(b).hexdigest(), "official_bytes": len(b), "local_sha256": sha_file(local[2025]),
                     "local_bytes": local[2025].stat().st_size, "identical": hashlib.sha256(b).hexdigest() == sha_file(local[2025]),
                     "note": "CSV file date inside zip: " + "-".join(f"{x:02d}" for x in info.date_time[:3])})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "provenance_official_sources.csv", index=False)
    print(out[["year", "retrieved_utc", "official_bytes", "local_bytes", "identical", "official_source"]].to_string(index=False))


if __name__ == "__main__":
    main()

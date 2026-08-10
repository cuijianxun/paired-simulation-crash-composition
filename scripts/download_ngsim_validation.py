"""Download the analyzed FHWA NGSIM US-101 observation periods.

The script retrieves only analysis-required columns, writes through a partial
file, and records the exact query, row count, and SHA-256 digest. Existing raw
data are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

DATASET_ID = "8ect-6jqj"
RESOURCE_URL = f"https://data.transportation.gov/resource/{DATASET_ID}.csv"
METADATA_URL = f"https://data.transportation.gov/api/views/{DATASET_ID}"
LOCATION = "us-101"
START_GLOBAL_TIME = 1_118_846_979_700
END_GLOBAL_TIME = 1_118_847_879_700
ALL_US101_END_GLOBAL_TIME = 1_118_849_752_200
PAGE_SIZE = 50_000
MAX_PAGE_ATTEMPTS = 5
COLUMNS = (
    "vehicle_id",
    "frame_id",
    "total_frames",
    "global_time",
    "local_x",
    "local_y",
    "v_length",
    "v_width",
    "v_class",
    "v_vel",
    "lane_id",
    "preceding",
    "space_headway",
    "location",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--scope", choices=("first15min", "all-us101"), default="first15min"
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_partial(path: Path) -> int:
    """Return complete data rows in a resumable partial CSV."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if tuple(header or ()) != COLUMNS:
            raise RuntimeError(f"unexpected partial schema: {header}")
        row_count = sum(1 for row in reader if row)
    if row_count % PAGE_SIZE:
        raise RuntimeError(
            "partial file ends inside an API page and cannot be safely resumed"
        )
    return row_count


def request_page(
    session: requests.Session, *, offset: int, end_global_time: int
) -> requests.Response:
    """Request one deterministic page with bounded retry on server errors."""

    last_error: Exception | None = None
    for attempt in range(1, MAX_PAGE_ATTEMPTS + 1):
        try:
            response = session.get(
                RESOURCE_URL,
                params={
                    "$select": ",".join(COLUMNS),
                    "$where": analysis_where_clause(end_global_time=end_global_time),
                    "$order": "global_time,vehicle_id",
                    "$limit": PAGE_SIZE,
                    "$offset": offset,
                },
                timeout=120,
            )
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt == MAX_PAGE_ATTEMPTS:
                break
            time.sleep(2 ** (attempt - 1))
    assert last_error is not None
    raise last_error


def analysis_where_clause(*, end_global_time: int) -> str:
    return (
        f"location='{LOCATION}' AND global_time between "
        f"{START_GLOBAL_TIME} and {end_global_time}"
    )


def fetch_expected_count(session: requests.Session, *, end_global_time: int) -> int:
    response = session.get(
        RESOURCE_URL,
        params={
            "$select": "count(*) as n",
            "$where": analysis_where_clause(end_global_time=end_global_time),
        },
        timeout=60,
    )
    response.raise_for_status()
    rows = list(csv.DictReader(response.text.splitlines()))
    if len(rows) != 1:
        raise RuntimeError("count query did not return exactly one row")
    return int(rows[0]["n"])


def download() -> None:
    args = parse_args()
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("raw output and manifest are immutable once created")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")

    session = requests.Session()
    session.headers.update({"User-Agent": "AAP-NGSIM-validation/1.0"})
    end_global_time = (
        END_GLOBAL_TIME if args.scope == "first15min" else ALL_US101_END_GLOBAL_TIME
    )
    expected_count = fetch_expected_count(session, end_global_time=end_global_time)
    metadata = session.get(METADATA_URL, timeout=60)
    metadata.raise_for_status()
    metadata_payload = metadata.json()

    row_count = inspect_partial(partial) if partial.exists() else 0
    mode = "a" if partial.exists() else "w"
    with partial.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        if row_count == 0:
            writer.writeheader()
        for offset in range(row_count, expected_count, PAGE_SIZE):
            response = request_page(
                session, offset=offset, end_global_time=end_global_time
            )
            reader = csv.DictReader(response.text.splitlines())
            fieldnames = list(reader.fieldnames or ())
            if tuple(fieldnames) != COLUMNS:
                raise RuntimeError(f"unexpected API schema: {fieldnames}")
            page_rows = 0
            for row in reader:
                writer.writerow(row)
                row_count += 1
                page_rows += 1
            if page_rows == 0:
                break
            print(json.dumps({"offset": offset, "rows": row_count}), flush=True)

    if row_count != expected_count:
        raise RuntimeError(
            f"row-count mismatch: downloaded {row_count}, expected {expected_count}"
        )
    os.replace(partial, args.output)
    manifest = {
        "protocol_version": "1.0.0",
        "dataset_id": DATASET_ID,
        "dataset_name": metadata_payload.get("name"),
        "provider": metadata_payload.get("attribution"),
        "license_id": metadata_payload.get("licenseId"),
        "resource_url": RESOURCE_URL,
        "metadata_url": METADATA_URL,
        "location": LOCATION,
        "start_global_time": START_GLOBAL_TIME,
        "end_global_time": end_global_time,
        "where": analysis_where_clause(end_global_time=end_global_time),
        "scope": args.scope,
        "order": "global_time,vehicle_id",
        "columns": list(COLUMNS),
        "row_count": row_count,
        "sha256": sha256_file(args.output),
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "output_file": args.output.name,
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    download()

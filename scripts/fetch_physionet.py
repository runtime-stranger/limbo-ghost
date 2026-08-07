"""Download a PhysioNet database subset for offline analysis.

Usage:
    python scripts/fetch_physionet.py --database nbed --dest data/raw

Note: downloading clinical data requires you to accept the dataset's own
terms on physionet.org. De-identification is applied downstream at
ingestion time in src/limbo_ghost/data/physionet.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from limbo_ghost.data import download_physionet_dataset


def main() -> None:
    """Parse args and download the requested PhysioNet database."""
    parser = argparse.ArgumentParser(description="Fetch PhysioNet EEG data.")
    parser.add_argument("--database", type=str, default="nbed")
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--records", type=str, nargs="*", default=None,
        help="Subset of record names; defaults to the whole manifest.",
    )
    args = parser.parse_args()

    paths = download_physionet_dataset(
        database=args.database,
        local_dir=args.dest,
        records=args.records,
    )
    print(f"downloaded {len(paths)} record files to {args.dest}")


if __name__ == "__main__":
    main()

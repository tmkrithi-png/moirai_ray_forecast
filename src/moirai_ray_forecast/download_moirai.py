from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="moirai-download",
        description="Download Salesforce/moirai-2.0-R-small model locally via Hugging Face Hub.",
    )
    parser.add_argument(
        "--repo-id",
        default="Salesforce/moirai-2.0-R-small",
        help="Hugging Face model repo id (default: Salesforce/moirai-2.0-R-small)",
    )
    parser.add_argument(
        "--target-dir",
        default=os.path.join(os.getcwd(), "models"),
        help="Directory to place the downloaded model snapshot (default: ./models)",
    )
    args = parser.parse_args(argv)

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001
        parser.error(
            "huggingface_hub is required. Install with: pip install -e .[moirai]  (or pip install huggingface_hub)"
        )
        return 2

    os.makedirs(args.target_dir, exist_ok=True)
    try:
        local_dir = snapshot_download(
            repo_id=args.repo_id,
            local_dir=args.target_dir,
            local_dir_use_symlinks=False,
        )
    except Exception as exc:  # noqa: BLE001
        parser.error(str(exc))
        return 2

    print(local_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())


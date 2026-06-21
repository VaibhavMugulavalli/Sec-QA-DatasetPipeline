from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a verified JSONL QA dataset from a SEC 10-K.")
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol, for example AAPL.")
    parser.add_argument("--company", default="Apple Inc.", help="Company display name.")
    parser.add_argument("--target-count", type=int, default=100, help="Number of verified rows to keep.")
    parser.add_argument("--max-chunks", type=int, default=None, help="Optional cap on chunks to process.")
    parser.add_argument("--force-download", action="store_true", help="Ignore cached filing and download again.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSONL output path.")
    parser.add_argument("--skip-fetch", action="store_true", help="Use a local filing instead of SEC download.")
    parser.add_argument("--local-file", type=Path, default=None, help="Path to local 10-K file with --skip-fetch.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from src.pipeline import QAPipeline

    summary = QAPipeline().run(
        ticker=args.ticker,
        company=args.company,
        target_count=args.target_count,
        max_chunks=args.max_chunks,
        force_download=args.force_download,
        output=args.output,
        skip_fetch=args.skip_fetch,
        local_file=args.local_file,
    )

    print("\nPipeline summary")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

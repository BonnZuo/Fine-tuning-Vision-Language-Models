#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chartqa.data import load_annotations


def main():
    parser = argparse.ArgumentParser(description="Validate ChartQA JSONL annotations and images")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        samples = load_annotations(args.annotations, args.data_root)
        if not samples:
            raise ValueError("annotation file contains no samples")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(f"Validated {len(samples)} samples, {sum(len(s.get('evidence') or []) for s in samples)} evidence boxes.")


if __name__ == "__main__":
    main()

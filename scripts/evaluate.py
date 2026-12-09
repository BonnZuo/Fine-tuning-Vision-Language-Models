#!/usr/bin/env python3
"""Evaluate JSONL records: {id, raw_output}; labels are loaded separately."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chartqa.data import load_annotations
from chartqa.evaluation import evaluate, summarize


def main():
    parser = argparse.ArgumentParser(description="Evaluate answer and evidence predictions")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label-version", required=True, help="Identifier for the label version used")
    args = parser.parse_args()
    try:
        samples = load_annotations(args.annotations, args.data_root)
        if not samples:
            raise ValueError("no annotations")
        predictions = {}
        with args.predictions.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not isinstance(record.get("raw_output"), str):
                    raise ValueError(f"line {line_no}: prediction requires string id and raw_output")
                if record["id"] in predictions:
                    raise ValueError(f"duplicate prediction id: {record['id']}")
                predictions[record["id"]] = record["raw_output"]
        unknown = set(predictions) - {s["id"] for s in samples}
        if unknown:
            raise ValueError(f"unknown prediction IDs: {sorted(unknown)}")
        rows = evaluate(samples, predictions)
        groups = {}
        for key in ("source", "question_type"):
            groups[key] = {value: summarize([r for r in rows if r[key] == value]) for value in sorted({r[key] for r in rows})}
        report = {"label_version": args.label_version, "overall": summarize(rows), "groups": groups}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (args.out / "per_sample.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({**row, "raw_output": predictions.get(row["id"])}, ensure_ascii=False) + "\n")
        with (args.out / "per_sample.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[k for k in rows[0] if k != "matches"])
            writer.writeheader()
            writer.writerows({k: v for k, v in row.items() if k != "matches"} for row in rows)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

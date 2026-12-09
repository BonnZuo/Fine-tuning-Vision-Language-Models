#!/usr/bin/env python3
"""Generate deterministic bar charts with label-derived evidence boxes."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chartqa.data import validate_box


def main():
    parser = argparse.ArgumentParser(description="Generate reproducible synthetic bar charts")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--name", default="synthetic_v1")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--val-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 2 or not 0 < args.val_count < args.count or not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("count must be at least 2, val-count between 1 and count-1, and name a single directory name")
    out = args.data_root / args.name
    if out.exists():
        parser.error(f"output already exists: {out}; choose a new --name")
    (out / "images").mkdir(parents=True)
    rng = random.Random(args.seed)
    ids = list(range(args.count))
    rng.shuffle(ids)
    val_ids = set(ids[:args.val_count])
    records = []
    manifest = {"seed": args.seed, "generator": "synthetic_bar_v1", "matplotlib_version": matplotlib.__version__, "splits": {"train": [], "val": []}}
    for index in range(args.count):
        chart_id = f"synthetic-{index:05d}"
        split = "val" if index in val_ids else "train"
        count = rng.randint(3, 6)
        values = rng.sample(range(10, 100), count)
        labels = [f"Group {chr(65 + i)}" for i in range(count)]
        target = rng.randrange(count)
        color = rng.choice(["#2878b5", "#da8b32", "#4e9275", "#92599a"])
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        ax.bar(labels, values, color=color)
        ax.set_ylim(0, max(values) * 1.25)
        ax.set_ylabel("Value")
        ax.set_title("Values by group")
        annotations = [ax.text(i, v + max(values) * 0.012, str(v), ha="center", va="bottom", fontsize=10) for i, v in enumerate(values)]
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        width, height = fig.canvas.get_width_height()
        def text_box(text):
            bbox = text.get_window_extent(renderer)
            return [max(0, math.floor(bbox.x0)), max(0, math.floor(height - bbox.y1)), min(width, math.ceil(bbox.x1)), min(height, math.ceil(height - bbox.y0))]
        category_box = text_box(ax.get_xticklabels()[target])
        value_box = text_box(annotations[target])
        validate_box(category_box, width, height, chart_id)
        validate_box(value_box, width, height, chart_id)
        relative = Path(args.name) / "images" / f"{chart_id}.png"
        fig.savefig(args.data_root / relative, dpi=100)
        plt.close(fig)
        records.append({"id": f"{chart_id}-q1", "chart_id": chart_id, "split": split, "image": relative.as_posix(), "width": width, "height": height, "question": f"What is the value for {labels[target]}?", "answers": [str(values[target])], "question_type": "value_lookup", "evidence": [{"role": "category", "text": labels[target], "bbox_xyxy": category_box}, {"role": "value", "text": str(values[target]), "bbox_xyxy": value_box}], "evidence_source": "synthetic", "generation": {"values": values, "labels": labels, "target_index": target, "color": color, "figsize_inches": [8, 5], "dpi": 100}})
        manifest["splits"][split].append(chart_id)
    for split in ("train", "val"):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for sample in records:
                if sample["split"] == split:
                    stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {args.count} charts in {out}: {args.count - args.val_count} train, {args.val_count} val")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chartqa.data import ImageTransform, load_annotations


def draw_boxes(image, entries):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    colors = {"category": "red", "value": "lime", "legend": "blue"}
    for item in entries:
        x1, y1, x2, y2 = item["box"]
        # Pillow rectangles include the last pixel, whereas our right/bottom edges do not.
        draw.rectangle((math.floor(x1), math.floor(y1), math.ceil(x2) - 1, math.ceil(y2) - 1), outline=colors[item["role"]], width=2)
    return image


def main():
    parser = argparse.ArgumentParser(description="Preview evidence on original and scaled images")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--max-side", type=int, default=320)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        matches = [s for s in load_annotations(args.annotations, args.data_root) if s["id"] == args.id]
        if not matches:
            raise ValueError(f"sample {args.id} not found")
        sample = matches[0]
        if sample.get("evidence") is None:
            raise ValueError(f"{args.id}: evidence is unannotated")
        transform = ImageTransform.fit(sample["width"], sample["height"], args.max_side)
        with Image.open(args.data_root / sample["image"]) as source:
            original = source.convert("RGB")
        small = original.resize((transform.scaled_width, transform.scaled_height), Image.Resampling.LANCZOS)
        entries = []
        for item in sample["evidence"]:
            try:
                normalized = transform.to_1000(item["bbox_xyxy"])
                entries.append({"role": item["role"], "text": item["text"], "original": item["bbox_xyxy"], "scaled": transform.to_canvas(item["bbox_xyxy"]), "bbox_1000": normalized, "roundtrip_original": transform.from_1000(normalized)})
            except ValueError as exc:
                raise ValueError(f"{args.id}: {exc}") from exc
        args.out.mkdir(parents=True, exist_ok=True)
        draw_boxes(original, [{"role": e["role"], "box": e["original"]} for e in entries]).save(args.out / "original.png")
        draw_boxes(small, [{"role": e["role"], "box": e["scaled"]} for e in entries]).save(args.out / "scaled.png")
        (args.out / "coordinates.json").write_text(json.dumps({"id": args.id, "transform": asdict(transform), "evidence": entries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Preview failed: {exc}\n")
    print(f"Saved original.png, scaled.png and coordinates.json to {args.out}")


if __name__ == "__main__":
    main()

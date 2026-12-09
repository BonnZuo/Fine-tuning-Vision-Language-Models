"""Annotation validation and full-image coordinate transforms."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

ROLES = {"category", "value", "legend"}


def validate_box(box, width, height, context="box"):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box
    ):
        raise ValueError(f"{context}: bbox_xyxy must contain four finite numbers")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"{context}: invalid or out-of-bounds box {box} for {width}x{height}")
    return list(box)


def load_annotations(path, data_root):
    root = Path(data_root).resolve()
    samples, ids = [], set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(sample, dict):
                raise ValueError(f"line {line_no}: expected an object")
            ident = sample.get("id", f"line {line_no}")
            try:
                for key in ("id", "chart_id", "split", "image", "question"):
                    if not isinstance(sample.get(key), str) or not sample[key].strip():
                        raise ValueError(f"{key} must be a non-empty string")
                if ident in ids:
                    raise ValueError("duplicate id")
                ids.add(ident)
                for key in ("width", "height"):
                    if type(sample.get(key)) is not int or sample[key] <= 0:
                        raise ValueError(f"{key} must be a positive integer")
                answers = sample.get("answers")
                if not isinstance(answers, list) or not answers or any(not isinstance(a, str) or not a.strip() for a in answers):
                    raise ValueError("answers must be a non-empty list of non-empty strings")
                relative = Path(sample["image"])
                image_path = (root / relative).resolve()
                if relative.is_absolute() or not image_path.is_relative_to(root):
                    raise ValueError("image must be relative to data root")
                try:
                    with Image.open(image_path) as image:
                        if image.size != (sample["width"], sample["height"]):
                            raise ValueError(f"image size {image.size} does not match annotation {(sample['width'], sample['height'])}")
                        image.verify()
                except (OSError, SyntaxError) as exc:
                    raise ValueError(f"cannot read image {image_path}: {exc}") from exc
                evidence = sample.get("evidence")
                if evidence is not None:
                    if not isinstance(evidence, list):
                        raise ValueError("evidence must be an array or null")
                    for index, item in enumerate(evidence):
                        if not isinstance(item, dict) or item.get("role") not in ROLES or not isinstance(item.get("text"), str):
                            raise ValueError(f"evidence[{index}] requires a valid role and text")
                        validate_box(item.get("bbox_xyxy"), sample["width"], sample["height"], f"evidence[{index}]")
                    if evidence and sample.get("evidence_source") not in {"manual", "synthetic"}:
                        raise ValueError("evidence_source must be manual or synthetic for annotated boxes")
            except ValueError as exc:
                raise ValueError(f"{ident}: {exc}") from exc
            samples.append(sample)
    return samples


@dataclass(frozen=True)
class ImageTransform:
    """Original image mapped to a canvas by scaling and optional padding."""
    original_width: int
    original_height: int
    scaled_width: int
    scaled_height: int
    canvas_width: int
    canvas_height: int
    offset_x: int = 0
    offset_y: int = 0

    def __post_init__(self):
        values = (self.original_width, self.original_height, self.scaled_width, self.scaled_height, self.canvas_width, self.canvas_height)
        if any(type(v) is not int or v <= 0 for v in values) or type(self.offset_x) is not int or type(self.offset_y) is not int or self.offset_x < 0 or self.offset_y < 0 or self.offset_x + self.scaled_width > self.canvas_width or self.offset_y + self.scaled_height > self.canvas_height:
            raise ValueError("invalid transform dimensions or offsets")

    @classmethod
    def fit(cls, width, height, max_side):
        if type(max_side) is not int or max_side <= 0 or type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError("image dimensions and max_side must be positive integers")
        scale = min(1.0, max_side / max(width, height))
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        return cls(width, height, w, h, w, h)

    def to_canvas(self, box):
        x1, y1, x2, y2 = validate_box(box, self.original_width, self.original_height)
        return [x1 * self.scaled_width / self.original_width + self.offset_x, y1 * self.scaled_height / self.original_height + self.offset_y, x2 * self.scaled_width / self.original_width + self.offset_x, y2 * self.scaled_height / self.original_height + self.offset_y]

    def from_canvas(self, box):
        x1, y1, x2, y2 = validate_box(box, self.canvas_width, self.canvas_height)
        result = [(x1 - self.offset_x) * self.original_width / self.scaled_width, (y1 - self.offset_y) * self.original_height / self.scaled_height, (x2 - self.offset_x) * self.original_width / self.scaled_width, (y2 - self.offset_y) * self.original_height / self.scaled_height]
        return validate_box(result, self.original_width, self.original_height, "inverse box")

    def to_1000(self, box):
        coords = self.to_canvas(box)
        result = [round(coords[i] * 1000 / (self.canvas_width if i % 2 == 0 else self.canvas_height)) for i in range(4)]
        return validate_box(result, 1000, 1000, "normalized box")

    def from_1000(self, box):
        if not isinstance(box, (list, tuple)) or any(type(v) is not int for v in box):
            raise ValueError("normalized box must contain integers")
        validate_box(box, 1000, 1000, "normalized box")
        return self.from_canvas([v * (self.canvas_width if i % 2 == 0 else self.canvas_height) / 1000 for i, v in enumerate(box)])

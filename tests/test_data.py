import json
import math
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chartqa.data import ImageTransform, load_annotations, validate_box

ROOT = Path(__file__).resolve().parents[1]


def test_example_and_multiple_boxes():
    sample = load_annotations(ROOT / "data/annotations/example.jsonl", ROOT / "data")[0]
    assert sample["split"] == "val"
    assert [e["role"] for e in sample["evidence"]] == ["category", "value"]
    transform = ImageTransform.fit(sample["width"], sample["height"], 320)
    assert (transform.scaled_width, transform.scaled_height) == (320, 223)
    for item in sample["evidence"]:
        box = item["bbox_xyxy"]
        assert transform.from_canvas(transform.to_canvas(box)) == pytest.approx(box)
        restored = transform.from_1000(transform.to_1000(box))
        for i in range(4):
            assert abs(restored[i] - box[i]) <= math.ceil((sample["width"] if i % 2 == 0 else sample["height"]) / 2000 + 1)


@pytest.mark.parametrize("size,expected", [((801, 400), (320, 160)), ((400, 801), (160, 320)), ((20, 10), (20, 10))])
def test_resize_both_orientations(size, expected):
    transform = ImageTransform.fit(*size, 320)
    assert (transform.scaled_width, transform.scaled_height) == expected
    edge = [0, 0, *size]
    assert transform.to_1000(edge) == [0, 0, 1000, 1000]
    assert transform.from_1000([0, 0, 1000, 1000]) == pytest.approx(edge)


def test_padding_roundtrip():
    transform = ImageTransform(100, 50, 200, 100, 240, 140, 20, 20)
    box = [10, 5, 80, 40]
    assert transform.from_canvas(transform.to_canvas(box)) == pytest.approx(box)
    assert transform.from_1000(transform.to_1000(box)) == pytest.approx(box, abs=0.1)
    with pytest.raises(ValueError):
        transform.from_1000([0, 0, 100, 100])


@pytest.mark.parametrize("box", [[0, 0, 0, 1], [1, 1, 0, 2], [-1, 0, 1, 2], [0, 0, 101, 2], [0, 0, float('nan'), 2], [0, 0, True, 2], [0, 0, 1]])
def test_bad_boxes(box):
    with pytest.raises(ValueError):
        validate_box(box, 100, 100)


def test_normalization_rejects_collapsed_box():
    with pytest.raises(ValueError):
        ImageTransform.fit(10000, 10000, 320).to_1000([1, 1, 2, 2])


def test_bad_annotations_identify_sample(tmp_path):
    Image.new("RGB", (10, 10)).save(tmp_path / "image.png")
    sample = {"id": "bad-id", "chart_id": "c", "split": "val", "image": "image.png", "width": 10, "height": 10, "question": "Q?", "answers": ["A"], "evidence": [{"role": "value", "text": "x", "bbox_xyxy": [0, 0, 11, 1]}], "evidence_source": "manual"}
    path = tmp_path / "data.jsonl"
    def write():
        path.write_text(json.dumps(sample), encoding="utf-8")
    write()
    with pytest.raises(ValueError, match="bad-id.*out-of-bounds"):
        load_annotations(path, tmp_path)
    sample["evidence"] = None
    sample["width"] = 11
    write()
    with pytest.raises(ValueError, match="bad-id.*size"):
        load_annotations(path, tmp_path)
    sample["width"] = 10
    sample["image"] = "missing.png"
    write()
    with pytest.raises(ValueError, match="bad-id.*cannot read image"):
        load_annotations(path, tmp_path)
    sample["image"] = "../escape.png"
    write()
    with pytest.raises(ValueError, match="bad-id.*relative"):
        load_annotations(path, tmp_path)

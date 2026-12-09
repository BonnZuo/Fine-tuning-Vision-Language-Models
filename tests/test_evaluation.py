import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chartqa.evaluation import evaluate, match_boxes, parse_prediction, summarize


def sample():
    return {"id": "a", "width": 100, "height": 100, "answers": ["42"], "evidence": [{"role": "category", "bbox_xyxy": [10, 10, 20, 20]}, {"role": "value", "bbox_xyxy": [50, 50, 60, 60]}]}


def output(boxes, answer=" 42 "):
    return json.dumps({"answer": answer, "evidence": boxes})


A = {"role": "category", "bbox_1000": [100, 100, 200, 200]}
B = {"role": "value", "bbox_1000": [500, 500, 600, 600]}


@pytest.mark.parametrize("raw,expected", [
    (output([A, B]), (2, 0, 0, True)),
    (output([A, B, B]), (2, 1, 0, False)),
    (output([A]), (1, 0, 1, False)),
    (output([A, {**B, "role": "legend"}]), (1, 1, 1, False)),
    ("not json", (0, 0, 2, False)),
])
def test_hand_calculated_cases(raw, expected):
    row = evaluate([sample()], {"a": raw})[0]
    assert (row["tp"], row["fp"], row["fn"], row["joint_correct"]) == expected


def test_summary_and_unannotated():
    unlabelled = {**sample(), "id": "b", "evidence": None}
    rows = evaluate([sample(), unlabelled], {"a": output([A, B]), "b": output([], "wrong")})
    result = summarize(rows)
    assert result["answer_accuracy"] == 0.5
    assert result["annotation_coverage"] == 0.5
    assert result["precision"] == result["recall"] == result["f1"] == result["joint_accuracy"] == 1


def test_invalid_and_missing_predictions():
    assert not parse_prediction(output([{**A, "bbox_1000": [-1, 1, 4, 5]}]), 100, 100)["ok"]
    assert not parse_prediction(output([{**A, "bbox_1000": [1.5, 1, 4, 5]}]), 100, 100)["ok"]
    assert not evaluate([sample()], {})[0]["parse_ok"]


def test_matching_prioritizes_cardinality():
    truth = [{"role": "value", "bbox_xyxy": b} for b in ([0, 0, 10, 10], [4, 0, 14, 10])]
    pred = [{"role": "value", "bbox_xyxy": b} for b in ([1, 0, 11, 10], [0, 0, 7, 10])]
    matches = match_boxes(truth, pred)
    assert {(m["truth"], m["prediction"]) for m in matches} == {(0, 1), (1, 0)}


def test_matching_maximizes_iou_after_cardinality():
    truth = [{"role": "value", "bbox_xyxy": b} for b in ([0, 0, 10, 10], [1, 0, 11, 10])]
    pred = [{"role": "value", "bbox_xyxy": b} for b in ([1, 0, 11, 10], [0, 0, 10, 10])]
    assert {(m["truth"], m["prediction"]) for m in match_boxes(truth, pred)} == {(0, 1), (1, 0)}

"""Parsing and evaluation for answer and evidence predictions."""
import json

from chartqa.data import ImageTransform, validate_box
from chartqa.data.core import ROLES


def parse_prediction(text, width, height):
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict) or not isinstance(obj.get("answer"), str):
            raise ValueError("output must be an object with a string answer")
        if "evidence" in obj and not isinstance(obj["evidence"], list):
            raise ValueError("evidence must be an array")
        transform = ImageTransform(width, height, width, height, width, height)
        boxes = []
        for item in obj.get("evidence", []):
            if not isinstance(item, dict) or item.get("role") not in ROLES:
                raise ValueError("invalid evidence role")
            boxes.append({"role": item["role"], "bbox_xyxy": transform.from_1000(item.get("bbox_1000"))})
        return {"ok": True, "answer": obj["answer"], "evidence": boxes, "error": None}
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return {"ok": False, "answer": None, "evidence": [], "error": str(exc)}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def match_boxes(truth, predicted, threshold=0.5):
    """Maximum-cardinality matching, then maximum IoU, via min-cost flow."""
    n, m = len(truth), len(predicted)
    source, sink = n + m, n + m + 1
    graph = [[] for _ in range(n + m + 2)]

    def edge(u, v, capacity, cost):
        graph[u].append([v, len(graph[v]), capacity, cost])
        graph[v].append([u, len(graph[u]) - 1, 0, -cost])

    for i in range(n):
        edge(source, i, 1, 0)
    for j in range(m):
        edge(n + j, sink, 1, 0)
    for i, a in enumerate(truth):
        for j, b in enumerate(predicted):
            score = iou(a["bbox_xyxy"], b["bbox_xyxy"])
            if a["role"] == b["role"] and score >= threshold:
                edge(i, n + j, 1, -score)
    while True:
        dist = [float("inf")] * len(graph)
        parent = [None] * len(graph)
        dist[source] = 0
        for _ in range(len(graph) - 1):
            changed = False
            for u, edges in enumerate(graph):
                if dist[u] == float("inf"):
                    continue
                for index, (v, _, capacity, cost) in enumerate(edges):
                    if capacity and dist[u] + cost < dist[v] - 1e-12:
                        dist[v] = dist[u] + cost
                        parent[v] = (u, index)
                        changed = True
            if not changed:
                break
        if parent[sink] is None:
            break
        v = sink
        while v != source:
            u, index = parent[v]
            e = graph[u][index]
            e[2] -= 1
            graph[v][e[1]][2] += 1
            v = u
    matches = []
    for i in range(n):
        for v, _, capacity, cost in graph[i]:
            if n <= v < n + m and capacity == 0:
                matches.append({"truth": i, "prediction": v - n, "iou": -cost})
    return matches


def evaluate(samples, predictions):
    rows = []
    for sample in samples:
        raw = predictions.get(sample["id"])
        parsed = parse_prediction(raw, sample["width"], sample["height"]) if raw is not None else {"ok": False, "answer": None, "evidence": [], "error": "missing prediction"}
        answer_correct = parsed["ok"] and any(parsed["answer"].strip().casefold() == a.strip().casefold() for a in sample["answers"])
        truth = sample.get("evidence")
        eligible = bool(truth)
        matches = match_boxes(truth, parsed["evidence"]) if eligible else []
        tp = len(matches)
        rows.append({"id": sample["id"], "source": sample.get("evidence_source", "unannotated"), "question_type": sample.get("question_type", "unspecified"), "parse_ok": parsed["ok"], "error": parsed["error"], "answer": parsed["answer"], "answer_correct": bool(answer_correct), "localization_eligible": eligible, "tp": tp, "fp": len(parsed["evidence"]) - tp if eligible else 0, "fn": len(truth) - tp if eligible else 0, "matches": matches, "joint_correct": bool(eligible and parsed["ok"] and answer_correct and tp == len(truth) == len(parsed["evidence"]))})
    return rows


def summarize(rows):
    total = len(rows)
    eligible = [row for row in rows if row["localization_eligible"]]
    tp, fp, fn = (sum(r[key] for r in eligible) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"samples": total, "answer_accuracy": sum(r["answer_correct"] for r in rows) / total if total else None, "parse_failure_rate": sum(not r["parse_ok"] for r in rows) / total if total else None, "localization_samples": len(eligible), "annotation_coverage": len(eligible) / total if total else None, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "joint_accuracy": sum(r["joint_correct"] for r in eligible) / len(eligible) if eligible else None}

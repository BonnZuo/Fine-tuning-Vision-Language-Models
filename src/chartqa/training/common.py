"""Shared prompts, targets and processor handling for Qwen3-VL."""
import hashlib
import json
from pathlib import Path

from PIL import Image
from chartqa.data import ImageTransform

ANSWER_PROMPT = 'Answer the question using the image. Return only JSON with a string field "answer".'
JOINT_PROMPT = ('Answer the question using the image. Return only JSON with a string field "answer" '
                'and an "evidence" array. Each evidence item must have "role" (category, value, or legend) '
                'and "bbox_1000" as [x_min,y_min,x_max,y_max], normalized to integers 0-1000 over the full image.')


def messages(image, question, task, answer=None):
    if task not in {"answer", "joint"}:
        raise ValueError(f"unknown task: {task}")
    prompt = ANSWER_PROMPT if task == "answer" else JOINT_PROMPT
    result = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": f"{question}\n{prompt}"}]}]
    if answer is not None:
        result.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return result


def target_text(sample, task):
    result = {"answer": sample["answers"][0]}
    if task == "joint" and sample.get("evidence") is not None:
        t = ImageTransform(sample["width"], sample["height"], sample["width"], sample["height"], sample["width"], sample["height"])
        result["evidence"] = [{"role": item["role"], "bbox_1000": t.to_1000(item["bbox_xyxy"])} for item in sample["evidence"]]
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def open_image(data_root, sample):
    with Image.open(Path(data_root) / sample["image"]) as img:
        return img.convert("RGB")


def encode_training(processor, image, sample, task):
    import torch
    prompt = messages(image, sample["question"], task)
    prefix = processor.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    full = processor.apply_chat_template(messages(image, sample["question"], task, target_text(sample, task)), tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
    prefix_ids, full_ids = prefix["input_ids"], full["input_ids"]
    n = prefix_ids.shape[1]
    if n >= full_ids.shape[1] or not torch.equal(prefix_ids, full_ids[:, :n]):
        raise ValueError(f"{sample['id']}: chat template prefix differs from full input")
    labels = full_ids.clone()
    labels[:, :n] = -100
    labels[full["attention_mask"] == 0] = -100
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is not None:
        labels[full_ids == image_token_id] = -100
    if not (labels != -100).any():
        raise ValueError(f"{sample['id']}: no supervised tokens")
    full["labels"] = labels
    return full, n


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def version_info(model):
    from importlib.metadata import version
    return {"torch": version("torch"), "transformers": version("transformers"), "peft": version("peft"), "accelerate": version("accelerate"), "model_revision": getattr(model.config, "_commit_hash", None)}

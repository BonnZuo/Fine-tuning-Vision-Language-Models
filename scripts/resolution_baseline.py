import argparse
import csv
import random
import statistics
import time
from pathlib import Path


MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DATASET = "HuggingFaceM4/ChartQA"
SPLIT = "val"
SEED = 42
DOWNSAMPLED_MAX_SIDE = 320
MAX_NEW_TOKENS = 32


def encode(processor, image, question):
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"{question}\nGive only the short answer."},
        ],
    }]
    # 图像预处理和文本分词在这里汇合。检查视觉占位 token 和 patch 网格。
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    return inputs


def predict(torch, model, processor, inputs):
    input_length = inputs["input_ids"].shape[-1]
    inputs = inputs.to(model.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    answer_ids = output[0, input_length:]
    answer = processor.decode(answer_ids, skip_special_tokens=True).strip()
    return answer, len(answer_ids), round(elapsed_ms, 1)


def summarize(rows, preprocess_only):
    for variant in ("original", "small"):
        group = [row for row in rows if row["variant"] == variant]
        tokens = statistics.mean(row["visual_tokens"] for row in group)
        print(f"{variant}: visual tokens mean={tokens:.1f}", end="")
        if not preprocess_only:
            correct = sum(row["exact_match"] for row in group)
            latency = statistics.median(row["generate_ms"] for row in group)
            print(f", exact match={correct}/{len(group)}, median generate={latency:.1f} ms", end="")
        print()


def main():
    parser = argparse.ArgumentParser(description="Compare ChartQA images at two resolutions.")
    parser.add_argument("--limit", type=int, default=20, help="Number of questions, default 20")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--parquet", type=Path, help="Use a downloaded ChartQA validation Parquet file")
    parser.add_argument("--out", type=Path, default=Path("runs/lesson1"))
    parser.add_argument("--preprocess-only", action="store_true", help="Skip model weights and CUDA")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    import torch
    from datasets import load_dataset
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not args.preprocess_only and not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable. Check PyTorch or use --preprocess-only.\n")

    processor = AutoProcessor.from_pretrained(args.model)
    if args.parquet:
        dataset = load_dataset("parquet", data_files={SPLIT: str(args.parquet)}, split=SPLIT)
    else:
        dataset = load_dataset(DATASET, split=SPLIT)
    if args.limit > len(dataset):
        parser.error(f"--limit must be at most {len(dataset)}")
    indices = random.Random(SEED).sample(range(len(dataset)), args.limit)
    model = None
    if not args.preprocess_only:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0},
        ).eval()

    image_dir = args.out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / ("preprocess.csv" if args.preprocess_only else "results.csv")
    rows = []
    for position, index in enumerate(indices, 1):
        sample = dataset[index]
        labels = sample["label"]
        original = sample["image"].convert("RGB")
        small = original.copy()
        small.thumbnail((DOWNSAMPLED_MAX_SIDE, DOWNSAMPLED_MAX_SIDE))
        variants = [("original", original), ("small", small)]
        if position % 2 == 0:
            variants.reverse()

        for variant, image in variants:
            image_path = image_dir / f"{index:04d}_{variant}.png"
            image.save(image_path)
            inputs = encode(processor, image, sample["query"])
            visual_tokens = int((inputs["input_ids"] == processor.image_token_id).sum().item())
            grid = inputs["image_grid_thw"][0].tolist()
            patches = grid[0] * grid[1] * grid[2]
            merge_area = processor.image_processor.merge_size ** 2
            if visual_tokens != patches // merge_area or visual_tokens < 1:
                raise RuntimeError(f"Image tokens disagree with the patch grid on row {index}")

            row = {
                "model": args.model,
                "split": SPLIT,
                "dataset_row": index,
                "variant": variant,
                "question": sample["query"],
                "references": " | ".join(labels),
                "image": image_path.relative_to(args.out).as_posix(),
                "image_width": image.width,
                "image_height": image.height,
                "grid_thw": "x".join(map(str, grid)),
                "vision_patches": patches,
                "visual_tokens": visual_tokens,
                "input_tokens": inputs["input_ids"].shape[-1],
            }
            if model is not None:
                if position == 1:
                    predict(torch, model, processor, inputs)  # 两档分别热身一次
                answer, output_tokens, generate_ms = predict(torch, model, processor, inputs)
                row.update(
                    prediction=answer,
                    exact_match=int(any(answer.casefold() == label.strip().casefold() for label in labels)),
                    output_tokens=output_tokens,
                    generate_ms=generate_ms,
                )
            rows.append(row)
        print(f"[{position}/{args.limit}] row {index}", flush=True)

    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["dataset_row"], row["variant"])))
    summarize(rows, args.preprocess_only)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()

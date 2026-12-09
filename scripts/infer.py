#!/usr/bin/env python3
"""Run base model or a LoRA adapter with common evaluation prompts."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chartqa.data import load_annotations
from chartqa.evaluation import parse_prediction
from chartqa.training.common import file_hash, messages, open_image, version_info


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', default='Qwen/Qwen3-VL-4B-Instruct')
    p.add_argument('--adapter', type=Path)
    p.add_argument('--task', choices=('answer', 'joint'), required=True)
    p.add_argument('--group', choices=('A', 'B', 'C'), required=True)
    p.add_argument('--min-pixels', type=int, default=3136)
    p.add_argument('--max-pixels', type=int, default=100352)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--limit', type=int)
    p.add_argument('--local-files-only', action='store_true')
    args = p.parse_args()
    if args.min_pixels <= 0 or args.max_pixels < args.min_pixels or args.max_new_tokens <= 0 or (args.limit is not None and args.limit <= 0):
        p.error('invalid pixel budget, generation length or limit')
    if (args.group == 'A') != (args.adapter is None):
        p.error('group A uses the base; groups B/C require an adapter')
    if args.out.exists() and any(args.out.iterdir()):
        p.error('output directory must be empty')
    samples = load_annotations(args.annotations, args.data_root)
    if args.limit: samples = samples[:args.limit]
    if not samples: p.error('no samples')
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from peft import PeftModel
    if not torch.cuda.is_available(): p.error('CUDA is required')
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels, local_files_only=args.local_files_only)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=args.local_files_only).to('cuda')
    if args.adapter: model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    info = {'model': args.model, 'adapter': str(args.adapter) if args.adapter else None, 'group': args.group, 'task': args.task, 'min_pixels': args.min_pixels, 'max_pixels': args.max_pixels, 'max_new_tokens': args.max_new_tokens, 'do_sample': False, 'annotation_sha256': file_hash(args.annotations), 'sample_ids': [s['id'] for s in samples], 'versions': version_info(model), 'gpu': torch.cuda.get_device_name()}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for sample_index, sample in enumerate(samples):
        inputs = processor.apply_chat_template(messages(open_image(args.data_root, sample), sample['question'], args.task), tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to('cuda')
        def generate():
            with torch.inference_mode():
                return model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
        if sample_index == 0:
            generate()
            torch.cuda.synchronize()
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = generate()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        tokens = output[0, inputs['input_ids'].shape[-1]:]
        raw = processor.decode(tokens, skip_special_tokens=True).strip()
        eos_ids = model.generation_config.eos_token_id
        eos_ids = [eos_ids] if isinstance(eos_ids, int) else (eos_ids or [])
        truncated = len(tokens) >= args.max_new_tokens and (not len(tokens) or tokens[-1].item() not in eos_ids)
        parsed = parse_prediction(raw, sample['width'], sample['height'])
        row = {'id': sample['id'], 'model': args.model, 'adapter': str(args.adapter) if args.adapter else None, 'group': args.group, 'task': args.task, 'raw_output': raw, 'parse_ok': parsed['ok'], 'parse_error': parsed['error'], 'answer': parsed['answer'], 'evidence': parsed['evidence'], 'visual_tokens': int((inputs['input_ids'] == processor.image_token_id).sum().item()), 'generated_tokens': len(tokens), 'generate_ms': elapsed_ms, 'possibly_truncated': truncated}
        rows.append(row)
        print(f'{sample_index + 1}/{len(samples)} {sample["id"]}: parse={parsed["ok"]}, {elapsed_ms:.0f} ms', flush=True)
    with (args.out / 'predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    info.update({'median_generate_ms': statistics.median(r['generate_ms'] for r in rows), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'truncation_count': sum(r['possibly_truncated'] for r in rows)})
    (args.out / 'run.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

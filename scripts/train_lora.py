#!/usr/bin/env python3
"""Train answer-only (B) or answer-plus-evidence (C) LoRA."""
import argparse
import json
import math
import random
import sys
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chartqa.data import load_annotations
from chartqa.training.common import encode_training, file_hash, open_image, version_info


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/lora_4090.toml'))
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--task', choices=('answer', 'joint'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', help='Override model ID or local directory')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--max-pixels', type=int)
    p.add_argument('--local-files-only', action='store_true')
    args = p.parse_args()
    config = tomllib.loads(args.config.read_text(encoding='utf-8'))
    if args.model: config['model'] = args.model
    if args.max_steps is not None: config['max_steps'] = args.max_steps
    if args.max_pixels is not None: config['max_pixels'] = args.max_pixels
    config['task'] = args.task
    if config['micro_batch_size'] != 1 or config['lora_target'] != 'language_attention_qv' or not config['freeze_vision_encoder']:
        p.error('this entry point requires micro_batch_size=1, language_attention_qv, and frozen vision')
    if config['precision'] != 'bf16' or config['max_steps'] < 1 or config['gradient_accumulation_steps'] < 1 or config['min_pixels'] <= 0 or config['max_pixels'] < config['min_pixels'] or config['learning_rate'] <= 0:
        p.error('invalid precision, step count, learning rate or pixel budget')
    if args.out.exists() and any(args.out.iterdir()):
        p.error('output directory must be empty')
    samples = load_annotations(args.annotations, args.data_root)
    if not samples or any(s['split'] != 'train' for s in samples):
        p.error('training annotations must contain only train samples')
    import torch
    from accelerate import Accelerator
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error('a CUDA device with BF16 support is required')
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    accelerator = Accelerator(mixed_precision='bf16')
    if accelerator.num_processes != 1:
        p.error('only one GPU process is supported')
    model = Qwen3VLForConditionalGeneration.from_pretrained(config['model'], dtype=torch.bfloat16, local_files_only=args.local_files_only, attn_implementation='sdpa')
    processor = AutoProcessor.from_pretrained(config['model'], min_pixels=config['min_pixels'], max_pixels=config['max_pixels'], local_files_only=args.local_files_only)
    targets = [name for name, _ in model.named_modules() if 'language_model.layers.' in name and name.endswith(('.self_attn.q_proj', '.self_attn.v_proj'))]
    if not targets:
        raise RuntimeError('no language attention q/v projection modules found')
    model = get_peft_model(model, LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'], target_modules=targets, lora_dropout=0.0, bias='none'))
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any('lora_' not in name or 'language_model.layers.' not in name for name, _ in trainable):
        raise RuntimeError('unexpected trainable parameters')
    print(f'Targeted {len(targets)} language projections; trainable parameters: {sum(p.numel() for _, p in trainable):,}', flush=True)
    print('\n'.join(targets), flush=True)
    if config['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=config['learning_rate'])
    model, optimizer = accelerator.prepare(model, optimizer)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    args.out.mkdir(parents=True, exist_ok=True)
    info = {'config': config, 'annotation_sha256': file_hash(args.annotations), 'sample_ids': [s['id'] for s in samples], 'target_modules': targets, 'trainable_parameters': sum(p.numel() for _, p in trainable), 'versions': version_info(accelerator.unwrap_model(model)), 'gpu': torch.cuda.get_device_name()}
    (args.out / 'run.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    order = list(range(len(samples)))
    rng = random.Random(config['seed'])
    rng.shuffle(order)
    position = 0
    initial = next(p for name, p in trainable if 'lora_B' in name).detach().float().cpu().clone()
    seen = []
    with (args.out / 'train.jsonl').open('w', encoding='utf-8') as log:
        for step in range(config['max_steps']):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for _ in range(config['gradient_accumulation_steps']):
                if position == len(order):
                    rng.shuffle(order)
                    position = 0
                sample = samples[order[position]]
                position += 1
                batch, prefix_length = encode_training(processor, open_image(args.data_root, sample), sample, args.task)
                batch = batch.to(accelerator.device)
                with accelerator.autocast():
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f'{sample["id"]}: non-finite loss')
                accelerator.backward(loss / config['gradient_accumulation_steps'])
                losses.append(loss.detach().float().item())
                seen.append(sample['id'])
            grads = [p.grad for _, p in trainable if p.grad is not None]
            if any(not torch.isfinite(grad).all() for grad in grads):
                raise RuntimeError('non-finite LoRA gradient')
            nonzero_grad = any(torch.count_nonzero(grad).item() > 0 for grad in grads)
            if not nonzero_grad:
                raise RuntimeError('no nonzero LoRA gradient')
            accelerator.clip_grad_norm_([param for _, param in trainable], 1.0)
            optimizer.step()
            row = {'step': step + 1, 'loss': sum(losses) / len(losses), 'nonzero_gradient': nonzero_grad, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n'); log.flush()
    delta = (next(p for name, p in trainable if 'lora_B' in name).detach().float().cpu() - initial).abs().max().item()
    if delta == 0:
        raise RuntimeError('LoRA parameter did not update')
    accelerator.unwrap_model(model).save_pretrained(args.out / 'adapter')
    processor.save_pretrained(args.out / 'processor')
    info.update({'seen_sample_ids': seen, 'lora_B_max_abs_update': delta, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()})
    (args.out / 'run.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved adapter to {args.out / "adapter"}; max parameter update {delta:g}', flush=True)


if __name__ == '__main__':
    main()

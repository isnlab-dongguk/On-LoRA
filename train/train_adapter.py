"""
Train the per-task LoRA adapters (one adapter per FLAN task) used by the Oracle baseline.

Usage (from the repository root):
    python train/train_adapter.py Qwen2.5-1.5B-Instruct                  # the 8 unseen tasks (all the evaluation needs)
    python train/train_adapter.py Qwen2.5-1.5B-Instruct --tasks all      # all 42 tasks
    python train/train_adapter.py Qwen2.5-1.5B-Instruct --tasks gem_dart,cnn_dailymail
Output: adapters/<model>/<task>/{adapter_model.safetensors, adapter_config.json, ...}  (ADAPTER_DIR overrides)
Tasks that already have an adapter are skipped (rerun = resume).

Recipe (TRL SFTTrainer + PEFT): LoRA r=32, alpha=64, dropout 0.05 on q/k/v/up/down projections; 3 epochs on the
task's full pool_train split, lr 2e-4 linear schedule with 10% warmup, batch 4 x gradient accumulation 4,
max length 1024, bf16, gradient checkpointing, AdamW, seed 42, loss on the full sequence
"Instruction: <inputs>\nResponse: <targets>" (+EOS). Only the final adapter is kept.
Re-trained adapters follow the recipe of the paper's adapters but are not bit-identical to them (GPU
non-determinism), so Oracle numbers can differ slightly from the paper.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from utils.common import ADAPTER_DIR, TRAIN_DIR, UNSEEN, all_tasks, load_split, resolve_model, seen_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="backbone, e.g. Qwen2.5-1.5B-Instruct (HF id Qwen/<name>) or an HF id")
    ap.add_argument("--tasks", default="unseen",
                    help="unseen (default, the 8 evaluation tasks) | seen | all | comma-separated task names")
    ap.add_argument("--max_steps", type=int, default=-1, help="smoke test only")
    a = ap.parse_args()
    short, model_id = resolve_model(a.model)
    tasks = {"unseen": UNSEEN, "seen": seen_tasks(), "all": all_tasks()}.get(a.tasks) or a.tasks.split(",")
    unknown = [t for t in tasks if t not in all_tasks()]
    assert not unknown, f"unknown tasks: {unknown}"
    out_root = os.path.join(ADAPTER_DIR, short)
    print(f"[train_adapter] {short}: {len(tasks)} tasks -> {out_root}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"])

    for i, t in enumerate(tasks):
        dst = os.path.join(out_root, t)
        if os.path.exists(os.path.join(dst, "adapter_model.safetensors")) and a.max_steps < 0:
            print(f"[{i + 1}/{len(tasks)}] {t}: exists, skip", flush=True)
            continue
        ds = load_split(os.path.join(TRAIN_DIR, t))
        ds = ds.map(lambda x: {"text": f"Instruction: {x['inputs']}\nResponse: {x['targets'].strip()}"},
                    remove_columns=ds.column_names)
        tmp = os.path.join(out_root, "_tmp", t)
        cfg = SFTConfig(output_dir=tmp, num_train_epochs=3, max_steps=a.max_steps, learning_rate=2e-4,
                        per_device_train_batch_size=4, gradient_accumulation_steps=4, lr_scheduler_type="linear",
                        warmup_steps=0.1, max_length=1024, packing=False, dataset_text_field="text", bf16=True,
                        gradient_checkpointing=True, optim="adamw_torch", weight_decay=0.0, max_grad_norm=1.0,
                        seed=42, logging_steps=10, save_strategy="no", report_to=[])
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
        tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lcfg)
        print(f"[{i + 1}/{len(tasks)}] {t}: {len(ds)} examples", flush=True)
        tr.train()
        tr.save_model(dst)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[{i + 1}/{len(tasks)}] {t}: saved -> {dst}", flush=True)
        del tr, model
        torch.cuda.empty_cache()
    shutil.rmtree(os.path.join(out_root, "_tmp"), ignore_errors=True)


if __name__ == "__main__":
    main()

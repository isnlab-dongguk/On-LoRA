"""Paths, task lists, the prompt format and timing helpers shared by every script.
(eval/eval.py constructs its memory probe before importing this module, which imports torch.)

All paths are relative to the repository root and can be overridden with environment variables:
  DATA_DIR     FLAN-42 data (pool_train/<task>, pool_test/<task>)         default data/flan42
  TASKS_FILE   task list (one name per line)                              default data/tasks.txt
  ADAPTER_DIR  task LoRA adapters (<model>/<task>/adapter_model.safetensors) default adapters
  CKPT_DIR     trained On-LoRA checkpoints (<model>/onlora_seed<s>.pt)      default checkpoints
  RESULTS_DIR  evaluation results                                            default results
  MODEL_PATH   load the backbone from this local directory instead of the HF Hub
"""
import os
import statistics
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUDA = torch.cuda.is_available()


def _dir(env, default):
    return os.path.abspath(os.environ.get(env) or os.path.join(ROOT, default))


DATA_DIR = _dir("DATA_DIR", os.path.join("data", "flan42"))
TRAIN_DIR = os.path.join(DATA_DIR, "pool_train")
TEST_DIR = os.path.join(DATA_DIR, "pool_test")
TASKS_FILE = os.environ.get("TASKS_FILE") or os.path.join(ROOT, "data", "tasks.txt")
ADAPTER_DIR = _dir("ADAPTER_DIR", "adapters")
CKPT_DIR = _dir("CKPT_DIR", "checkpoints")
RESULTS_DIR = _dir("RESULTS_DIR", "results")

# The 8 unseen tasks: evaluation only (never used to train On-LoRA).
UNSEEN = ["cnn_dailymail", "gem_common_gen", "gem_dart", "gem_e2e_nlg",
          "ag_news_subset", "amazon_polarity_Is_this_product_review_positive",
          "amazon_polarity_Is_this_review_negative", "amazon_polarity_User_recommend_this_product"]
# Generation tasks are scored with ROUGE-L; every other task is classification (exact match).
GENSET = {"cnn_dailymail", "gem_common_gen", "gem_dart", "gem_e2e_nlg",
          "app_reviews_generate_review", "gem_web_nlg_en", "gem_wiki_lingua_english_en", "multi_news",
          "opinion_abstracts_idebate", "opinion_abstracts_rotten_tomatoes", "para_crawl_enes",
          "wmt14_translate_fr-en", "wmt16_translate_cs-en", "wmt16_translate_de-en", "wmt16_translate_fi-en",
          "wmt16_translate_ro-en", "wmt16_translate_ru-en", "wmt16_translate_tr-en"}


def all_tasks():
    """The 42 FLAN tasks (sorted)."""
    return sorted(l.strip() for l in open(TASKS_FILE) if l.strip())


def seen_tasks():
    """The 34 seen tasks: On-LoRA training tasks (all tasks minus the 8 unseen ones)."""
    return [t for t in all_tasks() if t not in UNSEEN]


def resolve_model(arg):
    """'Qwen2.5-1.5B-Instruct' or 'Qwen/Qwen2.5-1.5B-Instruct' -> (short name, HF id or local path)."""
    short = arg.rstrip("/").split("/")[-1]
    hf_id = arg if "/" in arg else f"Qwen/{arg}"
    return short, os.environ.get("MODEL_PATH") or hf_id


def tmpl(x):
    """Prompt format used for adapter training, On-LoRA training and evaluation."""
    return f"Instruction: {x}\nResponse:"


def now():
    """perf_counter after a CUDA synchronize, so timings include the queued GPU work."""
    if CUDA: torch.cuda.synchronize()
    return time.perf_counter()


def stats(v):
    """{mean, std, n} of the non-None values, or None."""
    v = [x for x in v if x is not None]
    if not v: return None
    return {"mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}


def load_split(path):
    from datasets import load_from_disk
    ds = load_from_disk(path)
    return ds[list(ds.keys())[0]] if hasattr(ds, "keys") else ds

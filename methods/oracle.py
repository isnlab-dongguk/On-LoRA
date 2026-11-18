"""Oracle baseline: every request is served with the evaluated task's own LoRA adapter, chosen by the task label
(an upper bound for adapter selection; it needs the label and one adapter per task).

Adapters: ADAPTER_DIR/<model>/<task>/adapter_model.safetensors, trained by train/train_adapter.py (r=32, alpha=64,
q/k/v/up/down). Serving keeps CACHE_K (8) preallocated adapter slots on one PeftModel with LRU replacement: a miss
reads the task's adapter file from disk and copy_()s it into the least recently used slot (no new GPU allocation per
swap). The per-request slot selection (and a miss's file load) is timed as setup.
"""
import json
import os

import torch
import torch.nn as nn
from peft import PeftModel
from safetensors.torch import load_file

from methods import Method
from utils import lowmem as LM
from utils.common import ADAPTER_DIR, now, stats


def lora_modules(pm, slot):
    """[(name, module)] of every LoRA layer that has adapter `slot`, in model order."""
    return [(n, m) for n, m in pm.named_modules()
            if hasattr(m, "lora_A") and isinstance(m.lora_A, nn.ModuleDict) and slot in m.lora_A]


class SlotCache:
    """CACHE_K preallocated adapter slots on one PeftModel, LRU replacement. All adapters share rank / alpha /
    target modules (checked by check_adapters)."""
    def __init__(s, base, k, pool_dir, any_task, kw):
        s.pool, s.k = pool_dir, k
        s.slots = [f"slot{i}" for i in range(k)]
        s.pm = PeftModel.from_pretrained(base, os.path.join(pool_dir, any_task), adapter_name=s.slots[0], **kw).eval()
        for n in s.slots[1:]:
            s.pm.load_adapter(os.path.join(pool_dir, any_task), adapter_name=n, **kw)
        s.mods = {n: lora_modules(s.pm, n) for n in s.slots}
        s.owner, s.used, s.tick = [None] * k, [-1] * k, 0
        s.hits = s.misses = 0; s.load_ms = []

    def tensors(s):
        return [w for n in s.slots for _, m in s.mods[n] for w in (m.lora_A[n].weight, m.lora_B[n].weight)]

    @torch.no_grad()
    def ensure(s, task):
        """Make `task`'s adapter the active one; returns the slot name."""
        s.tick += 1
        if task in s.owner:
            i = s.owner.index(task); s.hits += 1
        else:
            i = min(range(s.k), key=lambda j: s.used[j]); s.misses += 1
            t0 = now()
            sd = load_file(os.path.join(s.pool, task, "adapter_model.safetensors"))
            for name, m in s.mods[s.slots[i]]:
                m.lora_A[s.slots[i]].weight.copy_(sd[name + ".lora_A.weight"])
                m.lora_B[s.slots[i]].weight.copy_(sd[name + ".lora_B.weight"])
            del sd
            s.load_ms.append((now() - t0) * 1000)
            s.owner[i] = task
        s.used[i] = s.tick
        s.pm.set_adapter(s.slots[i])
        return s.slots[i]

    def report(s):
        return {"k": s.k, "hits": s.hits, "misses": s.misses, "load_ms": stats(s.load_ms)}


def check_adapters(pool, tasks, short):
    """Every task must have an adapter, all with the same LoRA geometry (slot copy_ relies on it)."""
    missing = [t for t in tasks if not os.path.exists(os.path.join(pool, t, "adapter_model.safetensors"))]
    assert not missing, (f"no adapter for {missing} under {pool}; train them first: "
                         f"python train/train_adapter.py {short}")
    keys = ("r", "lora_alpha", "target_modules")
    ref = None
    for t in tasks:
        c = json.load(open(os.path.join(pool, t, "adapter_config.json")))
        c = {k: (sorted(c[k]) if isinstance(c[k], list) else c[k]) for k in keys}
        ref = ref or c
        assert c == ref, f"adapter {t} has {c}, the others have {ref}"
    return ref


def adapter_dirs(short, tasks):
    """The adapter directories Oracle reads (eval/eval.py drops them from the OS page cache in switch_cold)."""
    return [os.path.join(ADAPTER_DIR, short, t) for t in tasks]


def build(base, short, tasks, cache_k):
    pool = os.path.join(ADAPTER_DIR, short)
    geo = check_adapters(pool, tasks, short)
    C = SlotCache(base, cache_k, pool, tasks[0], LM.adapter_kw())

    class Oracle(Method):
        def prep_req(self, p, enc, t):
            C.ensure(t)

        def adapter_off(self):
            return C.pm.disable_adapter()

        def info(self):
            return {"cache": C.report(), "adapters": geo}

    M = Oracle()
    M.model, M.cache, M.resident = C.pm, C, C.tensors()
    return M

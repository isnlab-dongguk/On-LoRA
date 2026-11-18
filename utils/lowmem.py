"""
Memory handling for Jetson (unified CPU/GPU memory), active only with LOWMEM=1 (scripts/run_eval.sh sets it on
every device, so the A100 and the Jetson run the same code path). With LOWMEM unset every helper returns the
default behaviour.

Why: on Jetson, running out of memory does not raise "CUDA out of memory"; the board swaps until it freezes.
These helpers turn exhaustion into a catchable error without changing what is computed.

  dm()           device_map for from_pretrained: {"": 0} (GPU only; "auto" would silently put what does not
                 fit on "cpu" = the same unified memory, bypassing the cap)
  adapter_kw()   PEFT loading kwargs: keep adapters bf16 (PEFT upcasts them to fp32 by default)
  start()        refuse to start below EDGE_MIN_AVAIL_MB, set the torch memory cap
  cap()          re-derive the cap from the current headroom (reserved + MemAvailable - EDGE_RESERVE_MB);
                 memory outside torch (CUDA context, cuBLAS workspaces, host side) grows during a run
  is_oom()       Jetson raises an NVML assert instead of OutOfMemoryError when the cap is hit
"""
import os

import torch

ON = os.environ.get("LOWMEM", "0") == "1"


def dm():
    return {"": 0} if ON else "auto"


def adapter_kw():
    return {"autocast_adapter_dtype": False} if ON else {}


def _avail_mb():
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) / 1024 for l in f if l.startswith("MemAvailable"))


_last = {"cap": None}


def cap(stage=""):
    """torch cap = reserved + MemAvailable - EDGE_RESERVE_MB (both directions, at most 95% of the device)."""
    if not ON:
        return None
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory / 2**20
    c = min(0.95 * total, torch.cuda.memory_reserved() / 2**20 + _avail_mb()
            - float(os.environ.get("EDGE_RESERVE_MB", "1000")))
    torch.cuda.set_per_process_memory_fraction(max(0.05, c / total))
    if _last["cap"] is None or abs(c - _last["cap"]) > 64:
        print(f"[lowmem] {stage} torch cap {c:.0f}MB (MemAvailable {_avail_mb():.0f}MB)", flush=True)
    _last["cap"] = c
    return c


def start():
    if not ON:
        return
    need = float(os.environ.get("EDGE_MIN_AVAIL_MB", "3500"))
    if _avail_mb() < need:
        raise SystemExit(f"[lowmem] MemAvailable={_avail_mb():.0f}MB < EDGE_MIN_AVAIL_MB={need:.0f}MB; not starting")
    cap("start")


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "NVML_SUCCESS" in str(e) or "out of memory" in str(e)

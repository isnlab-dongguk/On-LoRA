"""Memory probe for Jetson (unified memory) and CUDA GPUs.

Import and construct BEFORE importing torch, so the device baseline excludes this process:

    from utils.memprobe import MemProbe
    probe = MemProbe()          # samples the idle baseline (0.5 s, median)
    import torch ...
    probe.stage("serve")        # opens a stage: resets torch peaks, starts a fresh device minimum
    ...
    probe.end(extra={...})      # prints one line:  MEMPROBE {json}

Per stage it records
  torch_peak_alloc_mb    torch.cuda.max_memory_allocated  (live tensors; allocator-independent)
  torch_peak_reserved_mb torch.cuda.max_memory_reserved   (what the caching allocator held)
  host_peak_mb           peak RssAnon of this process (Python heap, tokenizer, host side of
                         CUDA/cuBLAS, CPU staging copies), sampled every SAMPLE_MS (20 ms)
  process_peak_mb        peak of (torch reserved + RssAnon), both sampled at the same instant
  sec                    wall time of the stage
System-level counters (MemFree/MemAvailable) are NOT used: on Jetson, CUDA allocations are not
in the process RSS, and the nvmap driver recycles freed pages through its own pool, so a 1 GiB
allocation moved MemFree by only 0.2-0.4 GB in a controlled test. The CUDA context and kernel
images are method-independent and not visible without root; they are excluded.
Static sizes are reported with probe.static(name, tensors_or_modules) as exact byte counts.
"""
import json
import os
import threading
import time


def rss_anon_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon"):
                return int(line.split()[1]) / 1024
    return 0.0


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("MemAvailable not found")


class MemProbe:
    def __init__(self, sample_ms=None, tag=None):
        self.dt = (sample_ms or float(os.environ.get("SAMPLE_MS", "20"))) / 1000
        self.idle_avail = mem_available_mb()   # for the log only
        self.tag = tag or os.environ.get("PROBE_TAG", "")
        self.results, self.statics = [], {}
        self._host = self._proc = 0.0
        self._lock = threading.Lock()
        self._stage = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import sys
        while True:
            h = rss_anon_mb()
            torch = sys.modules.get("torch")
            r = torch.cuda.memory_reserved() / 2**20 if (torch is not None and self._stage is not None
                                                         and torch.cuda.is_initialized()) else 0.0
            with self._lock:
                self._host = max(self._host, h); self._proc = max(self._proc, h + r)
            time.sleep(self.dt)

    def stage(self, name, empty_cache=True):
        import torch
        if self._stage is not None:
            self.end()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            if empty_cache:
                torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with self._lock:
            self._host = rss_anon_mb()
            self._proc = self._host + (torch.cuda.memory_reserved() / 2**20 if torch.cuda.is_available() else 0)
        self._stage, self._t0 = name, time.time()

    def end(self, extra=None):
        import torch
        if self._stage is None:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        time.sleep(2 * self.dt)
        with self._lock:
            host, proc = self._host, self._proc
        r = {"tag": self.tag, "stage": self._stage, "sec": round(time.time() - self._t0, 2),
             "host_peak_mb": round(host, 1), "process_peak_mb": round(proc, 1)}
        if torch.cuda.is_available():
            r.update(torch_peak_alloc_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                     torch_peak_reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                     torch_alloc_end_mb=round(torch.cuda.memory_allocated() / 2**20, 1))
        if extra:
            r.update(extra)
        self.results.append(r); self._stage = None
        print("MEMPROBE " + json.dumps(r, ensure_ascii=False), flush=True)
        return r

    def static(self, name, objs):
        """Exact bytes of parameters/buffers/tensors (deduplicated by storage)."""
        import torch
        seen, n = set(), 0
        def add(t):
            nonlocal n
            if t is None or not torch.is_tensor(t):
                return
            key = (t.untyped_storage().data_ptr(), t.device)
            if key in seen:
                return
            seen.add(key); n += t.untyped_storage().nbytes()
        for o in (objs if isinstance(objs, (list, tuple)) else [objs]):
            if isinstance(o, torch.nn.Module):
                for p in o.parameters(): add(p)
                for b in o.buffers(): add(b)
            elif isinstance(o, dict):
                for t in o.values(): add(t)
            else:
                add(o)
        self.statics[name] = round(n / 2**20, 2)
        print("MEMSTATIC " + json.dumps({"tag": self.tag, "name": name, "mb": self.statics[name]}), flush=True)
        return self.statics[name]

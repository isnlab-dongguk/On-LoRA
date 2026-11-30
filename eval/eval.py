"""
Evaluation -- multi-task serving. ONE run = one (backbone, method, seed) in one fresh process; every metric comes
from the same method object, so accuracy and cost are measured on the same code path.

Usage (from the repository root; scripts/run_eval.sh runs the backbone x method x seed matrix):
    LOWMEM=1 SEED=0 python eval/eval.py <MODEL> <METHOD>
    MODEL:  Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct | Qwen2.5-3B-Instruct | Qwen2.5-7B-Instruct (or an HF id)
    METHOD: frozen | oracle | onlora
Output: results/eval/<ORDER>/<MODEL>/<METHOD>_seed<SEED>.json (+ log lines on stdout).
Exit code: 0 ok, 3 OOM (status "oom" is written to the JSON too), 1 error.

Methods (methods/)
  frozen  the backbone alone (no adapter)                                                  methods/frozen.py
  oracle  the evaluated task's own LoRA adapter, chosen by the task label; LRU cache of CACHE_K (8) adapter
          slots (adapters/<MODEL>/<task>, train/train_adapter.py)                          methods/oracle.py
  onlora  On-LoRA with merged serving: per request z_x -> routing -> the top-k experts of every module folded
          into one rank k*R LoRA, counted as setup; decoding = base(x) + B'(A'x)
          (checkpoints/<MODEL>/onlora_seed<SEED>.pt, train/train_onlora.py)              methods/onlora.py

Requests: the 8 unseen tasks x MEM_N (30) test prompts, batch 1, in a MIXED task order instead of task blocks:
ORDER=shuffle (default; random order seeded by SEED, so every method sees the same order for a seed) or
rr (round-robin: the task changes on every request). Per request the task switch and (oracle) cache miss are
recorded; summaries are split into switch / stay requests.

Idle power (IDLE_S) is measured once after deploy, before the first phase.
Phases (in this order, same process; torch peaks are reset between them):
  load_base    backbone bf16 on the GPU (LOWMEM: GPU only, torch cap)
  deploy       what the method keeps resident (MEMSTATIC <method>:resident = bytes beyond the backbone)
  accuracy     the 240 requests: gen = ROUGE-L, cls = option-constrained exact match (review_negative: answer
               accepted by its first word, see ANSWER_WORDS) -> accuracy, peak memory,
               setup / TTFT / TPOT (gen only) / e2e / energy of the same requests at their natural output length,
               req/s, tok/s, J/req, J/token
  latency      LAT_WARMUP warm-up requests, then LAT_PER_TASK requests of every task (mixed order), each decoding
               exactly LAT_MAXTOK tokens -> setup / TTFT / TPOT / energy at a FIXED output length
  switch_cold  the latency schedule again with the adapter files dropped from the OS page cache before every
               request (posix_fadvise, no root), plus the extra torch memory of each request's setup
  throughput   TP_N requests (mixed order) back to back, batch 1 -> req/s, J/req
  adapter_op   AOP_N requests decoded with the adapter on and off (same request, LAT_MAXTOK tokens):
               adapter compute time = on - off

Environment
  SEED (0)  ORDER (shuffle)  CACHE_K (8)  MEM_N (30)  MAX_NEW (48)  LAT_WARMUP (5)  LAT_PER_TASK (3)
  LAT_MAXTOK (64)  TP_N (50)  AOP_N (5)  POWER (1)  IDLE_S (30)  NVML_INDEX (GPU used by torch)
  PHASES (accuracy,latency,switch_cold,throughput,adapter_op)  OUT (result path)
  LOWMEM=1  Jetson / unified-memory handling (utils/lowmem.py); scripts/run_eval.sh sets it on every device.
  On-LoRA hyper-parameters (M, R, TOPK, ...) must equal the ones the checkpoint was trained with.
  Paths: DATA_DIR, ADAPTER_DIR, CKPT_DIR, RESULTS_DIR, MODEL_PATH (utils/common.py).
"""
import os, sys, re, time, json, random, subprocess, contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.memprobe import MemProbe    # noqa: E402  (must start before torch is imported)
PROBE = MemProbe()

import torch                            # noqa: E402
import numpy as np                      # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList  # noqa: E402

from utils import lowmem as LM          # noqa: E402
from utils.common import (CUDA, GENSET, RESULTS_DIR, TEST_DIR, UNSEEN,  # noqa: E402
                          load_split, now, resolve_model, stats, tmpl)
from methods import frozen, oracle, onlora  # noqa: E402

METHODS = ["frozen", "oracle", "onlora"]
SHORT, MODEL_ID = resolve_model(sys.argv[1])
METHOD = sys.argv[2]
assert METHOD in METHODS, f"method must be one of {METHODS}"
SEED = int(os.environ.get("SEED", "0"))
EVAL = UNSEEN
ORDER = os.environ.get("ORDER", "shuffle")
assert ORDER in ("shuffle", "rr"), "ORDER must be shuffle or rr"
OUT = os.environ.get("OUT") or os.path.join(RESULTS_DIR, "eval", ORDER, SHORT, f"{METHOD}_seed{SEED}.json")

_e = lambda k, d: int(os.environ.get(k, d))
CACHE_K, N_EVAL, MAX_NEW = _e("CACHE_K", 8), _e("MEM_N", 30), _e("MAX_NEW", 48)
LAT_WU, LAT_PER_TASK, LAT_TOK = _e("LAT_WARMUP", 5), _e("LAT_PER_TASK", 3), _e("LAT_MAXTOK", 64)
TP_N, AOP_N = _e("TP_N", 50), _e("AOP_N", 5)
PHASES = os.environ.get("PHASES", "accuracy,latency,switch_cold,throughput,adapter_op").split(",")


# ═══════════════════════════════ small helpers ═══════════════════════════════
def _lcs(a, b):
    n, m = len(a), len(b); dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        ai, row, prev = a[i - 1], dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = prev[j - 1] + 1 if ai == b[j - 1] else max(prev[j], row[j - 1])
    return dp[n][m]


def rouge_l(p, r):
    ps, rs = p.split(), r.split()
    if not ps or not rs: return 0.0
    l = _lcs(ps, rs)
    return 0.0 if not l else 2 * (l / len(ps)) * (l / len(rs)) / (l / len(ps) + l / len(rs))


def clean(t):
    for s in ["\nInstruction:", "\nResponse:", "\n\n"]:
        if s in t: t = t.split(s)[0]
    return t.strip()


# Classification tasks scored by meaning instead of exact match: the first word of the answer decides (case and
# punctuation ignored, trailing explanation allowed). amazon_polarity_Is_this_review_negative is scored by free
# generation (its prompt has no candidate list), and "Negative" / "Positive" answer it as well as "Yes" / "No".
ANSWER_WORDS = {"amazon_polarity_Is_this_review_negative": {"yes": "Yes", "negative": "Yes", "no": "No", "positive": "No"}}


def answer_of(task, pred):
    words = ANSWER_WORDS.get(task)
    if words is None: return pred
    w = re.findall(r"[a-z]+", pred.strip().lower())
    return words.get(w[0]) if w else None


def candidates(prompt):
    """Answer options of a classification prompt ("Options: a, b" or a yes/no question), else None."""
    pl = prompt.lower()
    m = re.search(r"options?:\s*(.+)", pl)
    if m:
        opts = [o.strip(" -.\t").capitalize() for o in re.split(r"[,\n]|\bor\b", m.group(1)) if o.strip(" -.\t")]
        if 2 <= len(opts) <= 6: return opts
    if re.search(r"(^|[.:?]\s+)(which|what|who|whom|whose|where|when|why|how)\b", pl): return None
    if re.search(r"\b(is|are|was|were|do|does|did|would|will|can|could|should|has|have|had)\b[^?]*\?", pl):
        return ["Yes", "No"]
    return None


def schedule(n, salt=0):
    """Request order [(task, i)] over the eval tasks, n = {task: #requests}.
    shuffle = random order seeded by SEED (and the phase), rr = round-robin (task changes every request)."""
    if ORDER == "rr":
        return [(t, i) for i in range(max(n.values())) for t in EVAL if i < n[t]]
    s = [(t, i) for t in EVAL for i in range(n[t])]
    random.Random(4000 + 10 * SEED + salt).shuffle(s)
    return s


def switch_summary(reqs):
    """Per-request latency (= setup + TTFT, perceived) split by whether the task changed."""
    lat = lambda r: r["setup_ms"] + r["ttft_ms"]
    sw = [r for r in reqs if r["switch"]]; st = [r for r in reqs if not r["switch"]]
    ms = [r["miss"] for r in reqs if r["miss"] is not None]
    return {"order": ORDER, "n_req": len(reqs), "n_switch": len(sw),
            "n_miss": sum(ms) if ms else None, "miss_rate": sum(ms) / len(ms) if ms else None,
            "setup_switch_ms": stats([r["setup_ms"] for r in sw]), "setup_stay_ms": stats([r["setup_ms"] for r in st]),
            "ttft_switch_ms": stats([r["ttft_ms"] for r in sw]), "ttft_stay_ms": stats([r["ttft_ms"] for r in st]),
            "latency_ms": stats([lat(r) for r in reqs]),
            "latency_switch_ms": stats([lat(r) for r in sw]), "latency_stay_ms": stats([lat(r) for r in st])}


def evict_files(dirs):
    """Drop every file under `dirs` from the OS page cache (posix_fadvise DONTNEED, no root): the next read of an
    adapter file goes to the disk. -> #files, or None where posix_fadvise does not exist."""
    if not hasattr(os, "posix_fadvise"): return None
    n = 0
    for d in dirs:
        for dp, _, fs in os.walk(d):
            for f in fs:
                try:
                    fd = os.open(os.path.join(dp, f), os.O_RDONLY)
                    try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); n += 1
                    finally: os.close(fd)
                except OSError:
                    pass
    return n


# ═══════════════════════════════ energy probes ═══════════════════════════════
class Energy:
    """Per-window energy above idle. Jetson: INA3221 board power (utils/powerprobe.py, 20 ms samples).
    CUDA GPU: NVML total-energy counter of the GPU in use (nvmlDeviceGetTotalEnergyConsumption, mJ).
    kind None -> no energy numbers (POWER=0, or neither source available)."""
    def __init__(s):
        s.kind, s.idle_w = None, None
        if os.environ.get("POWER", "1") != "1":
            return
        try:
            from utils.powerprobe import PowerProbe
            pp = PowerProbe()
            if pp.ch:
                s.kind, s.pp = "ina3221", pp
                return
        except Exception:
            pass
        if CUDA:
            try:
                import pynvml
                pynvml.nvmlInit()
                pr = torch.cuda.get_device_properties(0)
                if os.environ.get("NVML_INDEX") is None and hasattr(pr, "pci_bus_id"):
                    # the GPU torch uses, matched by PCI address (NVML ignores CUDA_VISIBLE_DEVICES / ordering)
                    bus = f"{getattr(pr, 'pci_domain_id', 0):08X}:{pr.pci_bus_id:02X}:{pr.pci_device_id:02X}.0"
                    s.h = pynvml.nvmlDeviceGetHandleByPciBusId(bus.encode())
                else:
                    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
                    s.h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("NVML_INDEX", vis if vis.isdigit() else "0")))
                s.nv = pynvml
                s.nv.nvmlDeviceGetTotalEnergyConsumption(s.h)
                s.kind = "nvml"
                s.gpu = {"nvml_index": pynvml.nvmlDeviceGetIndex(s.h), "uuid": pynvml.nvmlDeviceGetUUID(s.h)}
            except Exception as ex:
                print(f"[energy] NVML unavailable ({ex}); no energy numbers", flush=True)

    def _mark(s):
        t = now()
        return (t, s.nv.nvmlDeviceGetTotalEnergyConsumption(s.h) / 1000.0) if s.kind == "nvml" else (t, None)

    def begin(s):
        return s._mark() if s.kind else None

    def end(s, h):
        if not s.kind or h is None: return None
        t1, e1 = s._mark()
        if s.kind == "nvml":
            e = e1 - h[1]
        else:
            time.sleep(2 * s.pp.dt); e = s.pp.stats(h[0], t1).get("energy_j")
            if e is None: return None
        return {"j": e, "sec": t1 - h[0], "j_above_idle": None if s.idle_w is None else e - s.idle_w * (t1 - h[0])}

    def idle(s, sec):
        if not s.kind: return None
        h = s.begin(); time.sleep(sec); r = s.end(h)
        s.idle_w = r["j"] / r["sec"]
        return s.idle_w


# ═══════════════════════════════ methods ═══════════════════════════════
def build(m, base, dev):
    if m == "frozen":
        return frozen.build(base)
    if m == "oracle":
        return oracle.build(base, SHORT, EVAL, CACHE_K)
    if m == "onlora":
        return onlora.build(base, dev, SHORT, SEED)
    raise ValueError(m)


class _FirstTok(StoppingCriteria):
    """Timestamp of the first generated token (called once per decoding step, after the token)."""
    def __init__(s): s.t = None

    def __call__(s, input_ids, scores, **kw):
        if s.t is None: s.t = now()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


# ═══════════════════════════════ main ═══════════════════════════════
def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    if CUDA: torch.cuda.manual_seed_all(SEED)
    res = {"model": SHORT, "method": METHOD, "seed": SEED, "status": "running", "stage": None,
           "config": {k: os.environ.get(k) for k in ("PHASES", "ORDER", "LOWMEM", "CACHE_K", "MEM_N", "LAT_WARMUP",
                                                       "LAT_PER_TASK", "LAT_MAXTOK", "TP_N", "AOP_N", "EDGE_RESERVE_MB")},
           "settings": {"order": ORDER, "order_seed": 4000 + 10 * SEED if ORDER == "shuffle" else None,
                        "cache_k": CACHE_K, "n_eval": N_EVAL, "max_new": MAX_NEW, "lat_warmup": LAT_WU,
                        "lat_per_task": LAT_PER_TASK, "lat_tok": LAT_TOK, "tp_n": TP_N, "aop_n": AOP_N},
           "device": torch.cuda.get_device_name(0) if CUDA else "cpu"}
    if METHOD == "onlora":
        res["onlora_cfg"] = onlora.cfg_str()
    try:
        g = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()
        res["commit"] = g("rev-parse", "--short", "HEAD") + ("-dirty" if g("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        res["commit"] = None
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    save = lambda: json.dump(res, open(OUT, "w"), indent=2)
    PROBE.tag = f"{METHOD}/{SHORT}/seed{SEED}"
    try:
        run(res)
        res["status"] = "ok"; res["stage"] = None
    except (torch.OutOfMemoryError, RuntimeError) as ex:
        if not LM.is_oom(ex): raise
        res["status"] = "oom"; res["error"] = str(ex)[:300]
        print(f"[eval] OOM in stage {res['stage']}", flush=True)
    except BaseException as ex:
        res["status"] = "error"; res["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        res["memprobe"] = PROBE.results; save()
        raise
    res["memprobe"] = PROBE.results; res["memstatic"] = PROBE.statics
    save()
    print(f"[eval] {res['status']} -> {OUT}", flush=True)
    sys.exit(0 if res["status"] == "ok" else 3)


def run(res):
    LM.start()
    res["stage"] = "load_base"; PROBE.stage("load_base")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map=LM.dm(), dtype=torch.bfloat16).eval()
    dev = base.device
    PROBE.static("backbone", base); PROBE.end()

    res["stage"] = "deploy"; LM.cap("deploy"); PROBE.stage("deploy")
    M = build(METHOD, base, dev)
    res["resident_mb"] = PROBE.static(f"{METHOD}:resident", M.resident) if M.resident else 0.0
    PROBE.end()
    LM.cap("deployed")
    if hasattr(M, "ckpt"): res["ckpt"] = M.ckpt

    EV = {}
    for t in EVAL:
        ds = load_split(os.path.join(TEST_DIR, t)); rows = list(ds.select(range(min(N_EVAL, len(ds)))))
        refs = [r["targets"].strip() for r in rows]
        c = None if t in GENSET else (candidates(rows[0]["inputs"]) if rows else None)
        # option-constrained scoring only when the options cover every reference; otherwise free generation +
        # exact match (on the 8 unseen tasks the two tasks with options keep them, the other two have none)
        if c is not None and not all(r in c for r in refs): c = None
        EV[t] = ([r["inputs"] for r in rows], refs, c)

    def enc_of(x):
        tok.padding_side = "left"
        return tok([tmpl(x)], return_tensors="pt", truncation=True, max_length=1024).to(dev)

    # energy probe first: idle power is measured once, before any phase, and used by every phase
    E = Energy() if any(p in PHASES for p in ("accuracy", "latency", "throughput")) else None
    if E is not None and E.kind:
        res["energy_source"] = E.kind
        if hasattr(E, "gpu"): res["energy_gpu"] = E.gpu
        res["idle_w"] = E.idle(int(os.environ.get("IDLE_S", "30")))
        print(f"  [energy] {E.kind} idle {res['idle_w']:.2f} W", flush=True)

    # ── accuracy (+ timing / energy of the same 240 requests, natural output length) ──
    if "accuracy" in PHASES:
        res["stage"] = "accuracy"; PROBE.stage("accuracy")
        per, reqs = {}, []
        preds = {t: [None] * len(EV[t][0]) for t in EVAL}
        cids_of = {t: None if EV[t][2] is None else [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in EV[t][2]]
                   for t in EVAL}
        prev = None
        for k, (t, i) in enumerate(schedule({t: len(EV[t][0]) for t in EVAL})):
            if k % N_EVAL == 0:
                LM.cap(t)                             # re-derive the Jetson memory cap every N_EVAL requests
            xs, refs, cands = EV[t]; cids = cids_of[t]
            miss0 = M.cache.misses if hasattr(M, "cache") else None
            x = xs[i]
            enc = enc_of(x); fc = _FirstTok()
            h = E.begin() if E else None
            t0 = now()
            if M.prep_req: M.prep_req(tmpl(x), enc, t)
            t1 = now()
            with torch.no_grad():
                if cands is not None:              # classification: one constrained forward = the first (only) token
                    preds[t][i] = cands[M.model(**enc, logits_to_keep=1).logits[0, -1, cids].argmax().item()]
                    t2 = now(); fc.t, n = t2, 1
                else:
                    o = M.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id,
                                         stopping_criteria=StoppingCriteriaList([fc]))
                    t2 = now(); n = o.shape[1] - enc["input_ids"].shape[1]
                    preds[t][i] = clean(tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
            e = E.end(h) if E else None
            reqs.append({"task": t, "i": i, "kind": "cls" if cands is not None else "gen", "switch": t != prev,
                         "miss": None if miss0 is None else M.cache.misses - miss0,
                         "setup_ms": (t1 - t0) * 1000, "ttft_ms": (fc.t - t1) * 1000,
                         "tpot_ms": (t2 - fc.t) * 1000 / (n - 1) if n > 1 else None,
                         "e2e_ms": (t2 - t0) * 1000, "n_new": n, "j": e and e["j_above_idle"]})
            prev = t
        for t in EVAL:
            refs = EV[t][1]
            per[t] = (sum(rouge_l(p, r) for p, r in zip(preds[t], refs)) / len(refs) if t in GENSET
                      else sum(answer_of(t, p) == r for p, r in zip(preds[t], refs)) / len(refs))
            print(f"  {t:48} {per[t]:.3f}", flush=True)
        g = [v for t, v in per.items() if t in GENSET]; c = [v for t, v in per.items() if t not in GENSET]
        res["accuracy"] = {"gen_rougeL": sum(g) / len(g), "cls_em": sum(c) / len(c), "per_task": per}
        # timing of the accuracy requests themselves (scoring excluded)
        sel = lambda k, kind=None: [r[k] for r in reqs if kind is None or r["kind"] == kind]
        busy_s = sum(sel("e2e_ms")) / 1000
        tok_n = sum(sel("n_new"))
        js = [r["j"] for r in reqs if r["j"] is not None]
        j_all = sum(js) if len(js) == len(reqs) else None
        res["accuracy_timing"] = {
            "setup_req_ms": stats(sel("setup_ms")),
            "ttft_ms": stats(sel("ttft_ms")), "ttft_gen_ms": stats(sel("ttft_ms", "gen")), "ttft_cls_ms": stats(sel("ttft_ms", "cls")),
            "tpot_ms": stats(sel("tpot_ms", "gen")),                         # generation tasks only (cls = 1 token)
            "e2e_ms": stats(sel("e2e_ms")), "e2e_gen_ms": stats(sel("e2e_ms", "gen")), "e2e_cls_ms": stats(sel("e2e_ms", "cls")),
            "n_new": stats(sel("n_new")), "n_new_gen": stats(sel("n_new", "gen")),
            "energy_req_j": stats(js),
            "busy_s": busy_s, "req_s": len(reqs) / busy_s, "tok_s": tok_n / busy_s,
            "j_per_req": None if j_all is None else j_all / len(reqs),
            "j_per_token": None if j_all is None else j_all / tok_n,
            "switch_summary": switch_summary(reqs), "requests": reqs}
        r = PROBE.end()
        res["memory"] = {k: r.get(k) for k in ("torch_peak_alloc_mb", "torch_peak_reserved_mb", "process_peak_mb", "host_peak_mb")}
        AT = res["accuracy_timing"]
        print(f"RESULT {METHOD} gen={res['accuracy']['gen_rougeL']:.4f} cls={res['accuracy']['cls_em']:.4f} "
              f"peak={res['memory']['torch_peak_alloc_mb']}MB resident={res['resident_mb']}MB "
              f"ttft={AT['ttft_ms']['mean']:.1f}ms tpot={AT['tpot_ms']['mean']:.2f}ms "
              f"req_s={AT['req_s']:.2f}", flush=True)

    def request(x, t, energy=True, mem_from=None):
        """One request: per-request setup + decoding exactly LAT_TOK tokens. -> dict of timings / energy.
        mem_from (switch_cold): torch allocation before this request's setup (peak stats reset there);
        setup_extra_alloc_mb = peak allocation up to the end of the setup - mem_from."""
        enc = enc_of(x); fc = _FirstTok()
        h = E.begin() if (E and energy) else None
        t0 = now()
        if M.prep_req: M.prep_req(tmpl(x), enc, t)
        t1 = now()
        extra = None if mem_from is None else (torch.cuda.max_memory_allocated() - mem_from) / 2**20
        with torch.no_grad():
            out = M.model.generate(**enc, max_new_tokens=LAT_TOK, min_new_tokens=LAT_TOK, do_sample=False,
                                   pad_token_id=tok.pad_token_id, stopping_criteria=StoppingCriteriaList([fc]))
        t2 = now()
        n = out.shape[1] - enc["input_ids"].shape[1]
        e = E.end(h) if (E and energy) else None
        r = {"setup_ms": (t1 - t0) * 1000, "ttft_ms": (fc.t - t1) * 1000, "tpot_ms": (t2 - fc.t) * 1000 / max(n - 1, 1),
             "e2e_ms": (t2 - t0) * 1000, "n_new": n, "energy": e}
        if extra is not None: r["setup_extra_alloc_mb"] = extra
        return r

    ej = lambda rs: stats([r["energy"]["j_above_idle"] for r in rs if r.get("energy")])
    EVICT_DIRS = oracle.adapter_dirs(SHORT, EVAL)          # the adapter files oracle reads

    def lat_run(salt, cold=False):
        """LAT_PER_TASK requests of every eval task in the mixed order, exactly LAT_TOK tokens. cold (switch_cold):
        adapter files dropped from the OS page cache before every request, and the extra torch memory of the
        request's setup = its peak allocation - the allocation just before."""
        reqs, prev, a0 = [], None, None
        for t, i in schedule({t: LAT_PER_TASK for t in EVAL}, salt):
            if cold:
                evict_files(EVICT_DIRS)
                if CUDA: torch.cuda.synchronize(); a0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            miss0 = M.cache.misses if hasattr(M, "cache") else None
            x = EV[t][0][i % len(EV[t][0])]
            r = request(x, t, mem_from=a0 if (cold and CUDA) else None)
            r.update(task=t, i=i, switch=t != prev, miss=None if miss0 is None else M.cache.misses - miss0)
            reqs.append(r); prev = t
        return {"setup_req_ms": stats([r["setup_ms"] for r in reqs]),
                "ttft_ms": stats([r["ttft_ms"] for r in reqs]), "tpot_ms": stats([r["tpot_ms"] for r in reqs]),
                "e2e_ms": stats([r["e2e_ms"] for r in reqs]),
                "energy_req_j": ej(reqs),                                   # per request: setup + decoding, above idle
                "switch_summary": switch_summary(reqs), "requests": reqs}

    def lat_print(tag, L_):
        print(f"{tag} setup={L_['setup_req_ms']['mean']:.1f}ms ttft={L_['ttft_ms']['mean']:.1f}ms "
              f"tpot={L_['tpot_ms']['mean']:.2f}ms latency={L_['switch_summary']['latency_ms']['mean']:.1f}ms "
              f"n_miss={L_['switch_summary']['n_miss']}", flush=True)

    # ── latency (fixed output length) ──────────────────────────────────────
    if "latency" in PHASES:
        res["stage"] = "latency"; LM.cap("latency"); PROBE.stage("latency")
        t_w = EVAL[0]
        for i in range(LAT_WU):
            request(EV[t_w][0][i % len(EV[t_w][0])], t_w)
        res["latency"] = lat_run(salt=1)
        r = PROBE.end(); res["latency"]["torch_peak_alloc_mb"] = r.get("torch_peak_alloc_mb")
        lat_print("LATENCY", res["latency"])

    # ── the latency schedule with a cold OS file cache, + setup memory per request ──
    if "switch_cold" in PHASES:
        res["stage"] = "switch_cold"; LM.cap("switch_cold"); PROBE.stage("switch_cold")
        n_ev = evict_files(EVICT_DIRS)
        res["switch_cold"] = lat_run(salt=1, cold=True)                    # same order as the latency phase (warm)
        res["switch_cold"]["evicted_files"] = n_ev
        sx = [r.get("setup_extra_alloc_mb") for r in res["switch_cold"]["requests"]]
        sw = [r.get("setup_extra_alloc_mb") for r in res["switch_cold"]["requests"] if r["switch"]]
        res["switch_cold"]["setup_extra_alloc_mb"] = stats(sx)
        res["switch_cold"]["setup_extra_alloc_switch_mb"] = stats(sw)
        res["switch_cold"]["setup_extra_alloc_max_mb"] = max([v for v in sx if v is not None], default=None)
        PROBE.end()
        lat_print("SWITCH_COLD", res["switch_cold"])

    # ── throughput (batch 1, TP_N requests back to back in the mixed order) ──
    if "throughput" in PHASES:
        res["stage"] = "throughput"; LM.cap("throughput"); PROBE.stage("throughput")
        items = schedule({t: -(-TP_N // len(EVAL)) for t in EVAL}, salt=2)[:TP_N]
        h = E.begin() if E else None
        t0 = now()
        rs = [request(EV[t][0][i % len(EV[t][0])], t, energy=False) for t, i in items]   # energy: whole window
        el = now() - t0
        e = E.end(h) if E else None
        res["throughput"] = {"req_s": TP_N / el, "tok_s": sum(r["n_new"] for r in rs) / el, "sec": el,
                             "j_per_req": None if not e or e["j_above_idle"] is None else e["j_above_idle"] / TP_N,
                             "order": ORDER, "tasks": [t for t, _ in items],
                             "n_switch": sum(a[0] != b[0] for a, b in zip(items, items[1:]))}
        PROBE.end()
        print(f"THROUGHPUT {res['throughput']['req_s']:.3f} req/s", flush=True)

    # ── adapter compute time ────────────────────────────────────────────────
    if "adapter_op" in PHASES and METHOD != "frozen":
        res["stage"] = "adapter_op"; LM.cap("adapter_op"); PROBE.stage("adapter_op")
        t = EVAL[1]; xs = EV[t][0]

        # adapter compute time = decoding time with the adapter on - with it off, same request, exactly LAT_TOK
        # tokens each (order alternates per request; request 0 is a warm-up), measured end to end
        on, off = [], []
        gen = lambda e_: M.model.generate(**e_, max_new_tokens=LAT_TOK, min_new_tokens=LAT_TOK,
                                           do_sample=False, pad_token_id=tok.pad_token_id)
        for i in range(AOP_N + 1):
            x = xs[i % len(xs)]; enc = enc_of(x)
            if M.prep_req: M.prep_req(tmpl(x), enc, t)
            r = {}
            for which in (("on", "off") if i % 2 == 0 else ("off", "on")):
                with torch.no_grad(), (M.adapter_off() if which == "off" else contextlib.nullcontext()):
                    t0 = now(); gen(enc); r[which] = (now() - t0) * 1000
            if i > 0: on.append(r["on"]); off.append(r["off"])
        d = [a_ - b_ for a_, b_ in zip(on, off)]
        res["adapter_op"] = {"adapter_ms_per_request": stats(d), "adapter_ms_per_token": stats([v / LAT_TOK for v in d]),
                             "on_ms": stats(on), "off_ms": stats(off)}
        PROBE.end()
        print(f"ADAPTER_OP {res['adapter_op']['adapter_ms_per_token']['mean']:.4f} ms/token", flush=True)

    res.update(M.info())


if __name__ == "__main__":
    main()

"""
Evaluation -- multi-task serving. ONE run = one (backbone, method, seed) in one fresh process; every metric comes
from the same method object, so accuracy and cost are measured on the same code path.

Usage (from the repository root; scripts/run_eval.sh runs the backbone x method x seed matrix):
    LOWMEM=1 SEED=0 python eval/eval.py <MODEL> <METHOD>
    MODEL:  Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct | Qwen2.5-3B-Instruct | Qwen2.5-7B-Instruct (or an HF id)
    METHOD: frozen | oracle | onlora
Output: results/eval/<ORDER>/<MODEL>/<METHOD>_seed<SEED>.json (+ log lines on stdout);
        PHASES=gpu_time alone writes to results/gpu_time/<ORDER>/... instead, so it never replaces an eval result.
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

Idle power (IDLE_S) is measured once after deploy, before the latency phase.
Phases (in this order, same process; torch peaks are reset between them):
  load_base    backbone bf16 on the GPU (LOWMEM: GPU only, torch cap)
  deploy       what the method keeps resident (MEMSTATIC <method>:resident = bytes beyond the backbone)
  accuracy     the 240 requests: gen = ROUGE-L, cls = option-constrained exact match (review_negative: answer
               accepted by its first word, see ANSWER_WORDS) -> accuracy over the scored items (SCORE_DROP,
               SCORE_SKIP_TASKS; every item under accuracy.all_items, predictions under accuracy.preds), peak memory
  latency      LAT_WARMUP warm-up requests, then LAT_PER_TASK requests of every task (mixed order), each decoding
               exactly LAT_MAXTOK tokens -> setup / TTFT / TPOT / energy at a FIXED output length
  gpu_time     (not in the default PHASES; oracle and onlora) GPU kernel time of the adaptation per request:
               GT_PER_TASK requests of every task (task order, + 1 warm-up); per request the CUDA kernel time
               (torch.profiler) of the setup (prep_req) + the generation of LAT_MAXTOK tokens with the adapter on,
               minus the same generation with the adapter off (on/off order alternates per request)

Environment
  SEED (0)  ORDER (shuffle)  CACHE_K (8)  MEM_N (30)  MAX_NEW (48)  LAT_WARMUP (5)  LAT_PER_TASK (3)
  LAT_MAXTOK (64)  GT_PER_TASK (2)  POWER (1)  IDLE_S (30)  NVML_INDEX (GPU used by torch)
  PHASES (accuracy,latency; add gpu_time for the GPU kernel time)  OUT (result path)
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
_e = lambda k, d: int(os.environ.get(k, d))
CACHE_K, N_EVAL, MAX_NEW = _e("CACHE_K", 8), _e("MEM_N", 30), _e("MAX_NEW", 48)
LAT_WU, LAT_PER_TASK, LAT_TOK = _e("LAT_WARMUP", 5), _e("LAT_PER_TASK", 3), _e("LAT_MAXTOK", 64)
GT_PER_TASK = _e("GT_PER_TASK", 2)
PHASES = os.environ.get("PHASES", "accuracy,latency").split(",")
OUT = os.environ.get("OUT") or os.path.join(RESULTS_DIR, "gpu_time" if PHASES == ["gpu_time"] else "eval", ORDER, SHORT,
                                            f"{METHOD}_seed{SEED}.json")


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


# Accuracy as reported in the paper: all 240 requests are served and timed, but some test items are left out of
# the score (0-based indices into the first MEM_N test examples of each task):
#  - generation items with a defective reference: the target is unrelated to or contradicts the input (cnn_dailymail:
#    highlights -> full article, reverse direction), adds facts absent from the input, or is one arbitrary choice
#    among many valid outputs;
#  - three amazon_polarity items whose review text also occurs in the training data of a seen task;
#  - ag_news_subset entirely (left out of the classification average).
# The JSON keeps the score of every item as well (accuracy.all_items).
SCORE_DROP = {"cnn_dailymail": {3, 5, 9, 10, 11, 17, 18, 19, 20, 21, 22, 26},
              "gem_common_gen": {1, 8, 15, 19},
              "gem_dart": {7, 11, 20, 21, 27},
              "gem_e2e_nlg": {1, 2, 12, 18, 19, 25, 28},
              "amazon_polarity_Is_this_review_negative": {15},
              "amazon_polarity_Is_this_product_review_positive": {29},
              "amazon_polarity_User_recommend_this_product": {20}}
SCORE_SKIP_TASKS = {"ag_news_subset"}


def answer_of(task, pred):
    words = ANSWER_WORDS.get(task)
    if words is None: return pred
    w = re.findall(r"[a-z]+", pred.strip().lower())
    return words.get(w[0]) if w else None


def score(preds, refs):
    """preds / refs: {task: [str]} over the same items. Returns the paper's accuracy (SCORE_DROP items and
    SCORE_SKIP_TASKS left out) and, under all_items, the score of every item; predictions are kept too."""
    item = {t: [rouge_l(p, r) if t in GENSET else float(answer_of(t, p) == r) for p, r in zip(preds[t], refs[t])]
            for t in preds}
    per_all = {t: sum(v) / len(v) for t, v in item.items()}
    keep = {t: [x for i, x in enumerate(v) if i not in SCORE_DROP.get(t, ())] for t, v in item.items()
            if t not in SCORE_SKIP_TASKS}
    per = {t: sum(v) / len(v) for t, v in keep.items()}
    avg = lambda d, gen: (lambda v: sum(v) / len(v) if v else None)([x for t, x in d.items() if (t in GENSET) == gen])
    return {"gen_rougeL": avg(per, True), "cls_em": avg(per, False), "per_task": per,
            "n_items": {t: len(v) for t, v in keep.items()},
            "all_items": {"gen_rougeL": avg(per_all, True), "cls_em": avg(per_all, False), "per_task": per_all},
            "preds": preds}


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
                                                       "LAT_PER_TASK", "LAT_MAXTOK", "GT_PER_TASK", "EDGE_RESERVE_MB")},
           "settings": {"order": ORDER, "order_seed": 4000 + 10 * SEED if ORDER == "shuffle" else None,
                        "cache_k": CACHE_K, "n_eval": N_EVAL, "max_new": MAX_NEW, "lat_warmup": LAT_WU,
                        "lat_per_task": LAT_PER_TASK, "lat_tok": LAT_TOK, "gt_per_task": GT_PER_TASK},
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

    # energy probe (latency phase): idle power is measured once, before any phase
    E = Energy() if "latency" in PHASES else None
    if E is not None and E.kind:
        res["energy_source"] = E.kind
        if hasattr(E, "gpu"): res["energy_gpu"] = E.gpu
        res["idle_w"] = E.idle(int(os.environ.get("IDLE_S", "30")))
        print(f"  [energy] {E.kind} idle {res['idle_w']:.2f} W", flush=True)

    # ── accuracy (the 240 requests; peak memory) ──
    if "accuracy" in PHASES:
        res["stage"] = "accuracy"; PROBE.stage("accuracy")
        preds = {t: [None] * len(EV[t][0]) for t in EVAL}
        cids_of = {t: None if EV[t][2] is None else [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in EV[t][2]]
                   for t in EVAL}
        for k, (t, i) in enumerate(schedule({t: len(EV[t][0]) for t in EVAL})):
            if k % N_EVAL == 0:
                LM.cap(t)                             # re-derive the Jetson memory cap every N_EVAL requests
            xs, refs, cands = EV[t]; cids = cids_of[t]
            x = xs[i]
            enc = enc_of(x)
            if M.prep_req: M.prep_req(tmpl(x), enc, t)
            with torch.no_grad():
                if cands is not None:              # classification: one constrained forward over the options
                    preds[t][i] = cands[M.model(**enc, logits_to_keep=1).logits[0, -1, cids].argmax().item()]
                else:
                    o = M.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
                    preds[t][i] = clean(tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        res["accuracy"] = score(preds, {t: EV[t][1] for t in EVAL})
        for t, v in res["accuracy"]["per_task"].items():
            print(f"  {t:48} {v:.3f}  (n={res['accuracy']['n_items'][t]}, all {len(EV[t][1])}: "
                  f"{res['accuracy']['all_items']['per_task'][t]:.3f})", flush=True)
        r = PROBE.end()
        res["memory"] = {k: r.get(k) for k in ("torch_peak_alloc_mb", "torch_peak_reserved_mb", "process_peak_mb", "host_peak_mb")}
        print(f"RESULT {METHOD} gen={res['accuracy']['gen_rougeL']:.4f} cls={res['accuracy']['cls_em']:.4f} "
              f"peak={res['memory']['torch_peak_alloc_mb']}MB resident={res['resident_mb']}MB", flush=True)

    def request(x, t):
        """One request: per-request setup + decoding exactly LAT_TOK tokens. -> dict of timings / energy."""
        enc = enc_of(x); fc = _FirstTok()
        h = E.begin() if E else None
        t0 = now()
        if M.prep_req: M.prep_req(tmpl(x), enc, t)
        t1 = now()
        with torch.no_grad():
            out = M.model.generate(**enc, max_new_tokens=LAT_TOK, min_new_tokens=LAT_TOK, do_sample=False,
                                   pad_token_id=tok.pad_token_id, stopping_criteria=StoppingCriteriaList([fc]))
        t2 = now()
        n = out.shape[1] - enc["input_ids"].shape[1]
        e = E.end(h) if E else None
        r = {"setup_ms": (t1 - t0) * 1000, "ttft_ms": (fc.t - t1) * 1000, "tpot_ms": (t2 - fc.t) * 1000 / max(n - 1, 1),
             "e2e_ms": (t2 - t0) * 1000, "n_new": n, "energy": e}
        return r

    ej = lambda rs: stats([r["energy"]["j_above_idle"] for r in rs if r.get("energy")])

    def lat_run(salt):
        """LAT_PER_TASK requests of every eval task in the mixed order, exactly LAT_TOK tokens."""
        reqs, prev = [], None
        for t, i in schedule({t: LAT_PER_TASK for t in EVAL}, salt):
            miss0 = M.cache.misses if hasattr(M, "cache") else None
            x = EV[t][0][i % len(EV[t][0])]
            r = request(x, t)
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

    # ── GPU kernel time of the adaptation per request (PHASES=gpu_time) ──────────
    if "gpu_time" in PHASES and METHOD != "frozen":
        res["stage"] = "gpu_time"; LM.cap("gpu_time"); PROBE.stage("gpu_time")
        from torch.profiler import profile, ProfilerActivity

        def kern(fn):
            """(sum of CUDA kernel durations in ms, number of kernels) of fn(); CPU-side time is excluded."""
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                fn(); torch.cuda.synchronize()
            ev = [e for e in p.events() if e.device_type.name == "CUDA"]
            return sum(e.device_time for e in ev) / 1000, len(ev)

        gen = lambda e_: M.model.generate(**e_, max_new_tokens=LAT_TOK, min_new_tokens=LAT_TOK, do_sample=False,
                                          pad_token_id=tok.pad_token_id)
        items = [(t, i) for t in EVAL for i in range(min(GT_PER_TASK, len(EV[t][0])))]
        rows = []
        for k, (t, i) in enumerate([items[0]] + items):              # first = warm-up
            x = EV[t][0][i]; enc = enc_of(x); r = {"task": t, "prompt_tokens": int(enc["input_ids"].shape[1])}
            with torch.no_grad():
                r["setup"] = kern(lambda: M.prep_req(tmpl(x), enc, t)) if M.prep_req else (0.0, 0)
                for which in (("on", "off") if k % 2 == 0 else ("off", "on")):
                    with (M.adapter_off() if which == "off" else contextlib.nullcontext()):
                        r[which] = kern(lambda: gen(enc))
            if r["on"][1] == 0:
                raise RuntimeError("torch.profiler recorded no CUDA kernels (CUPTI unavailable: allow GPU profiling "
                                   "for this user or run as root)")
            if k > 0: rows.append(r)
        tot = lambda r, j: r["setup"][j] + r["on"][j] - r["off"][j]
        res["gpu_time"] = {
            "adaptation_gpu_ms_per_request": stats([tot(r, 0) for r in rows]),
            "setup_gpu_ms": stats([r["setup"][0] for r in rows]),
            "adapter_gen_gpu_ms": stats([r["on"][0] - r["off"][0] for r in rows]),
            "on_gen_gpu_ms": stats([r["on"][0] for r in rows]), "off_gen_gpu_ms": stats([r["off"][0] for r in rows]),
            "adaptation_kernels_per_request": stats([tot(r, 1) for r in rows]),
            "prompt_tokens": stats([r["prompt_tokens"] for r in rows]),
            "per_task_gpu_ms": {t: stats([tot(r, 0) for r in rows if r["task"] == t]) for t in EVAL},
            "n_req": len(rows), "tokens": LAT_TOK, "requests": rows}
        PROBE.end()
        print(f"GPU_TIME adaptation={res['gpu_time']['adaptation_gpu_ms_per_request']['mean']:.2f}ms/request "
              f"(setup {res['gpu_time']['setup_gpu_ms']['mean']:.2f}, adapter in generation "
              f"{res['gpu_time']['adapter_gen_gpu_ms']['mean']:.2f}; n={len(rows)})", flush=True)

    res.update(M.info())


if __name__ == "__main__":
    main()

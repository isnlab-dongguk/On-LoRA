"""
Train On-LoRA (shared expert basis + routers) on the 34 seen FLAN tasks and save the trained state.

Usage (from the repository root):
    SEED=0 python train/train_onlora.py Qwen2.5-1.5B-Instruct            # -> checkpoints/Qwen2.5-1.5B-Instruct/onlora_seed0.pt
    python train/train_onlora.py Qwen2.5-0.5B-Instruct --max_steps 30    # smoke test (nothing is saved)

Data: the first N_PER_TASK (120) examples of data/flan42/pool_train/<task> for each of the 34 seen tasks
(data/tasks.txt minus the 8 unseen evaluation tasks), prompt "Instruction: <inputs>\nResponse:", target
" <targets>" + EOS, loss on the target tokens only.
Optimisation: AdamW lr 2e-4 (constant), micro-batch 4 x gradient accumulation 4, 3 epochs, max length 768,
backbone bf16 and frozen, On-LoRA parameters fp32. SEED fixes the initialisation and the data order.
Loss = LM loss + LAM_BAL * load-balance + LAM_DIV * expert diversity (methods/onlora.py).
Method hyper-parameters (M, R, TOPK, RHO, LAM_BAL, LAM_DIV, SCALING, ZX_DEPTH) come from the environment, see
methods/onlora.py; the same values must be set when the checkpoint is evaluated.
The checkpoint stores the configuration string, the training tasks and train_s (training-loop wall time).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from methods import onlora as OL  # noqa: E402
from utils.common import TRAIN_DIR, load_split, resolve_model, seen_tasks, tmpl

N_PER_TASK = 120
MICRO, ACCUM = 4, 4
LR = 2e-4
EPOCHS = 3
MAX_LEN = 768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="backbone, e.g. Qwen2.5-1.5B-Instruct (HF id Qwen/<name>) or an HF id")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many micro-batches, no save")
    a = ap.parse_args()
    short, model_id = resolve_model(a.model)
    seed = int(os.environ.get("SEED", "0"))
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cfg = OL.cfg_str()

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", dtype=torch.bfloat16)
    model.config.use_cache = False
    dev = model.device
    ctrl = OL.Ctrl(model.config.hidden_size)
    mods = OL.build_modules(model, ctrl)
    for mm in mods:
        mm.to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for mm in mods:
        for n, p in mm.named_parameters():
            if not n.startswith("base."):
                p.requires_grad_(True); p.data = p.data.float(); params.append(p)
    print(f"{short} seed {seed} | {cfg} | {len(params)} trainable tensors | {len(mods)} adapted modules", flush=True)

    tasks = seen_tasks()
    rows = []
    for t in tasks:
        ds = load_split(os.path.join(TRAIN_DIR, t)).select(range(N_PER_TASK))
        for x, y in zip(ds["inputs"], ds["targets"]):
            rows.append((tmpl(x), " " + y.strip() + tok.eos_token))
    print(f"  {len(tasks)} training tasks, {len(rows)} examples", flush=True)

    zx = OL.ZxEncoder(model, ctrl)
    opt = torch.optim.AdamW(params, lr=LR)
    t_train = time.time()
    model.train()
    g = torch.Generator().manual_seed(seed)          # data order follows SEED
    step, stopped = 0, False
    for ep in range(EPOCHS):
        perm = torch.randperm(len(rows), generator=g).tolist()
        opt.zero_grad()
        for bi in range(0, len(rows), MICRO):
            ids, labs, pmasks = [], [], []
            for j in perm[bi:bi + MICRO]:
                p, y = rows[j]
                pid = tok(p, add_special_tokens=False)["input_ids"]
                fid = tok(p + y, add_special_tokens=False)["input_ids"][:MAX_LEN]
                plen = min(len(pid), len(fid))
                ids.append(fid); labs.append([-100] * plen + fid[plen:])
                pmasks.append([1] * plen + [0] * (len(fid) - plen))
            mx = max(len(x) for x in ids); pad = tok.pad_token_id
            ii = torch.tensor([x + [pad] * (mx - len(x)) for x in ids], device=dev)
            am = torch.tensor([[1] * len(x) + [0] * (mx - len(x)) for x in ids], device=dev)
            ll = torch.tensor([x + [-100] * (mx - len(x)) for x in labs], device=dev)
            pm = torch.tensor([x + [0] * (mx - len(x)) for x in pmasks], device=dev)
            ctrl.z_x = zx(ii, am, pm)                   # z_x pooled over the prompt tokens only
            ctrl.collect = True; ctrl.balance = []
            lm = model(input_ids=ii, attention_mask=am, labels=ll).loss
            bal = sum(((b - OL.TOPK / OL.M) ** 2).sum() for b in ctrl.balance)
            div = sum(mm.div_loss() for mm in mods)
            loss = (lm + OL.LAM_BAL * bal + OL.LAM_DIV * div) / ACCUM
            loss.backward()
            if (bi // MICRO + 1) % ACCUM == 0:
                opt.step(); opt.zero_grad()
            step += 1
            if step % 100 == 0:
                print(f"  ep{ep} step{step} lm={lm.item():.3f}", flush=True)
            if a.max_steps and step >= a.max_steps:
                stopped = True; break
        if stopped:
            break
    train_s = round(time.time() - t_train, 1)
    print(f"  trained {step} micro-batches in {train_s} s", flush=True)
    if stopped:
        print("  --max_steps given: smoke test, checkpoint not saved", flush=True)
        return
    path = OL.ckpt_path(short, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"cfg": cfg, "model": short, "seed": seed, "steps": step, "train_tasks": tasks,
                "train_s": train_s, "state": OL.ckpt_state(mods)}, path)
    print(f"  saved -> {path}", flush=True)


if __name__ == "__main__":
    main()

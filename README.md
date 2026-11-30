# On-LoRA

Artifact for the paper **"On-LoRA: Composing Shared LoRA Bases from the Prompt for
Efficient Multi-Task LLM Serving on Edge Devices"** (under submission).

## Overview

**Problem.** An edge device that serves many tasks from one frozen backbone with LoRA needs

- a small memory footprint beside the backbone,
- low serving latency
- accuracy on unseen tasks from the prompt alone.

Methods built on a pool of per-task adapters keep a pool that grows with the task count,
or a generator whose size is fixed by its architecture.

**Idea.** On-LoRA replaces the per-task adapter pool with a **fixed pool of small shared LoRA
bases** and a **basis router** per adapted projection, trained once, jointly on the deployed tasks.

**Serving one request.**

1. A prepass of the prompt through the frozen backbone yields a task vector.
2. Every basis router selects the top-k bases and their weights from that vector.
3. The selected bases are merged into one low-rank update, which stays fixed while the response is decoded.

**Result.**

- No adapter is loaded per request.
- Resident memory is set by the size of the basis pool, not by the task count.
- An unseen task needs no labeled examples and no test-time optimization.

**What this repository contains.**

| Part | Contents |
|---|---|
| Data | The 42 FLAN tasks and the script that trains per-task LoRA adapters |
| Methods | On-LoRA and two reference methods, Frozen LLM and Oracle |
| Evaluation | Accuracy, memory, latency, throughput, and energy in one run, on a GPU server or an NVIDIA Jetson |

## Repository layout

```
data/
  tasks.txt                 The 42 FLAN tasks (8 unseen, 34 seen)
  flan42/                   Task data: pool_train/<task>, pool_test/<task>
methods/
  onlora.py                 On-LoRA: basis pool, basis routers, training forward, merged serving
  oracle.py                 Oracle: the task's own adapter through an LRU adapter cache
  frozen.py                 Frozen LLM: the backbone alone
train/
  train_onlora.py           On-LoRA training
  train_adapter.py          Per-task LoRA adapters (used by Oracle)
eval/
  eval.py                   Evaluation, one backbone x method x seed per process
utils/                      Paths and task lists, Jetson memory handling, memory and power probes
scripts/                    Training and evaluation drivers, Jetson memory guard
```

## Quick start

```bash
# 1. Install
pip install torch                      # the build for your CUDA or JetPack version
pip install -r requirements.txt

# 2. Train (Oracle adapters + On-LoRA, seeds 0, 1, 2)
bash scripts/train.sh Qwen2.5-1.5B-Instruct

# 3. Evaluate (all methods and seeds)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval.sh Qwen2.5-1.5B-Instruct
```

## Data

`data/flan42/` holds the 42 FLAN v2 tasks of the paper (18 generation, 24 classification),
saved with HuggingFace `datasets`.

- **Fields:** each example has `inputs` and `targets`.
- **Prompt format:** every script uses `Instruction: <inputs>\nResponse:`.

| Split | Examples per task |
|---|---|
| `pool_train/<task>` | 1,000 |
| `pool_test/<task>` | 200 |

| Task group | Tasks | Used for |
|---|---|---|
| Unseen (8) | `cnn_dailymail`, `gem_common_gen`, `gem_dart`, `gem_e2e_nlg`, `ag_news_subset`, three `amazon_polarity` formats | Evaluation only |
| Seen (34) | All other tasks | On-LoRA training |

| Consumer | Examples used |
|---|---|
| Task adapters | Full `pool_train` split of their task |
| On-LoRA | First 120 examples of each seen task |
| Evaluation | First 30 test examples of each unseen task |

**Notes.** The data is released as used in the paper, with one label correction.

- **Label correction:** in `pool_test/amazon_polarity_Is_this_review_negative`, examples 6 and 28
  are positive reviews that were labeled `Yes` (negative). Both errors come from the original
  `amazon_polarity` labels. Their targets are corrected to `No`.
- The `dataset_info.json` files report each split's example count *before* sub-sampling.
  `datasets.load_from_disk` returns the actual rows.
- FLAN often pairs one input with several targets, so 539 of the 8,400 test inputs also
  occur in the training split of their task. Among the evaluation requests this affects
  four `gem_common_gen` prompts, which only that task's Oracle adapter has seen.

## Setup

```bash
pip install torch            # the build for your CUDA or JetPack version
pip install -r requirements.txt
```

- `peft==0.19.1` is pinned because the adapter files are written and read in its format.
- **Backbones:** Qwen2.5-0.5B, 1.5B, 3B, and 7B-Instruct.
  - Scripts take the short name (e.g. `Qwen2.5-1.5B-Instruct`) and load `Qwen/<short name>`
    from the HuggingFace Hub. The weights are not part of this repository.
  - **Offline use:** download a backbone once with
    `huggingface_hub.snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")`, then set `HF_HUB_OFFLINE=1`.

## Training

```bash
python train/train_adapter.py Qwen2.5-1.5B-Instruct          # Oracle adapters of the 8 unseen tasks
SEED=0 python train/train_onlora.py Qwen2.5-1.5B-Instruct    # one On-LoRA basis pool
bash scripts/train.sh Qwen2.5-1.5B-Instruct                  # both, for seeds 0, 1, 2
```

### Per-task adapters (`train_adapter.py`)

One LoRA adapter per task, trained with TRL `SFTTrainer`.

| Setting | Value |
|---|---|
| Rank | 32 |
| Scaling | 2 (`lora_alpha` 64) |
| Dropout | 0.05 |
| Target projections | query, key, value, up, down |
| Epochs / learning rate | 3 / 2e-4 |

- The evaluation needs only the adapters of the 8 unseen tasks. `--tasks all` trains all 42.
- Retrained adapters follow the paper's recipe but are not bit-identical to the paper's
  adapters, so Oracle results can differ slightly.

### On-LoRA (`train_onlora.py`)

Trains the basis pool and the basis routers jointly on the 34 seen tasks, with the paper's settings:

| Setting | Value | Env variable |
|---|---|---|
| Number of bases M | 8 | `M` |
| Basis rank r | 8 | `R` |
| Bases selected per projection k | 2 | `TOPK` |
| Basis-mask rate ρ | 0.1 | `RHO` |
| Load-balance weight | 0.01 | `LAM_BAL` |
| Diversity weight | 0.01 | `LAM_DIV` |
| Task-vector layer ℓz | ≈ 0.85L | `ZX_DEPTH` |
| Optimizer | AdamW, lr 2e-4, 3 epochs, effective batch 16 | |

- Each checkpoint records its configuration, so it is always evaluated with the settings it was trained with.
- Checkpoints are written to `checkpoints/<model>/onlora_seed<seed>.pt`.

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval.sh "Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct"
bash scripts/run_eval.sh Qwen2.5-1.5B-Instruct onlora 0       # one method and seed
bash scripts/run_jetson_eval.sh Qwen2.5-0.5B-Instruct         # on a Jetson
```

Optional 2nd and 3rd arguments: methods (default `frozen oracle onlora`) and seeds (default `0 1 2`).

### How a run works

- Each run evaluates one backbone × method × seed in a fresh process.
- Output: `results/eval/<order>/<model>/<method>_seed<seed>.json`.
- Finished runs are skipped when a script is restarted.
- A run that exceeds the device memory is recorded as OOM.
- **Requests:** 240 requests of the unseen tasks (30 per task, batch size 1).
  - Default: random task order seeded by the seed, so every method sees the same order.
  - `ORDER=rr`: round-robin order, where the task changes on every request.

### Measurement phases

| Phase | Measures |
|---|---|
| `accuracy` | ROUGE-L on generation tasks, exact match on classification tasks (see below); GPU memory usage; setup time, TTFT, decoding time, and energy per request |
| `latency` | Setup time, TTFT, and time per token with exactly 64 generated tokens |
| `switch_cold` | The latency schedule with adapter files evicted from the OS page cache before every request |
| `throughput` | Requests per second over 50 consecutive requests |
| `adapter_op` | Decoding time with the adapter on minus off, the compute the adapter adds |

### Metric definitions

- **Classification accuracy:**
  - A task whose prompt fixes the answer options is scored by choosing among them in one forward pass.
    Among the unseen tasks these are `amazon_polarity_Is_this_product_review_positive` and
    `amazon_polarity_User_recommend_this_product` (`Yes`/`No`).
  - The other tasks are scored by exact match on the generated answer.
  - `amazon_polarity_Is_this_review_negative` accepts the answer by meaning: its first word decides
    (`yes`/`negative` → Yes, `no`/`positive` → No; case and punctuation ignored, trailing explanation allowed).
    See `ANSWER_WORDS` in `eval/eval.py`.
- **Resident memory:** the memory a method keeps beside the backbone, reported as the exact size of its tensors.
- **Setup time:**
  - Oracle: cache lookup and adapter load.
  - On-LoRA: routing prepass and merge.
- **Energy:** NVML on a GPU; the INA3221 board sensor on a Jetson.

### Running on a Jetson

`run_eval.sh` sets `LOWMEM=1` on every device. On a Jetson, where CPU and GPU share one memory:

- The model is loaded on the GPU only.
- The PyTorch allocator is capped below the free memory, so running out of memory raises an
  error that is recorded instead of freezing the board.
- `run_jetson_eval.sh` adds `guard_py.sh`, which stops a run when free memory falls below 500 MB.
- Adapters and On-LoRA checkpoints are trained on a GPU server and copied to the Jetson.

### Paths

Override with `DATA_DIR`, `ADAPTER_DIR`, `CKPT_DIR`, `RESULTS_DIR`, and `MODEL_PATH`
(see `utils/common.py`).

Trained adapters, On-LoRA checkpoints, and result files are not tracked in this repository;
the steps above regenerate them.

## License

- **Code:** MIT License (see `LICENSE`).
- **Task data** in `data/`: derived from FLAN v2 and still subject to the licenses of the original datasets.

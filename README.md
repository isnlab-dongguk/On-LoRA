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
| Data | The 42 FLAN task datasets, links to the paper's trained per-task LoRA adapters, and the script that trains them |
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

## Task datasets

`data/flan42/` holds the 42 FLAN v2 tasks of the paper (18 generation, 24 classification),
saved with HuggingFace `datasets`.

**How to get them.** The datasets are part of this repository, so cloning it is enough; no
separate download is needed. Load one split of one task with

```python
from datasets import load_from_disk
ds = load_from_disk("data/flan42/pool_test/gem_dart")   # or pool_train/<task>
```

**What is included.**

- `data/tasks.txt`: the names of the 42 tasks.
- `data/flan42/pool_train/<task>/` and `data/flan42/pool_test/<task>/` for every task
  (about 42 MB in total).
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

## Trained adapters

The per-task LoRA adapters used in the paper are shared on Google Drive, one folder per backbone:

| Backbone | Adapters |
|---|---|
| Qwen2.5-0.5B-Instruct | [Google Drive](https://drive.google.com/drive/folders/1HUvmSXYkrZrFgb3A7FDpL-ImuEnbmG4E?usp=drive_link) |
| Qwen2.5-1.5B-Instruct | [Google Drive](https://drive.google.com/drive/folders/1utLPQWuboA0L1tY-TREpuEBGm52Ox5UX?usp=sharing) |
| Qwen2.5-3B-Instruct | [Google Drive](https://drive.google.com/drive/folders/1-MxXnGZNWmGK37b5NMQieXaQn7gleYAc?usp=drive_link) |
| Qwen2.5-7B-Instruct | [Google Drive](https://drive.google.com/drive/folders/1HAKCn1-3WseE9H8pKIBqiosHIqpyiuUv?usp=drive_link) |

**What is included.** Each backbone folder has one subfolder per FLAN task, named as in
`data/tasks.txt`. The 0.5B, 1.5B, and 3B folders hold exactly these 42 tasks. The 7B folder
also holds 58 other FLAN tasks that the paper does not use; only the 42 tasks in `data/tasks.txt` are used.
Each task subfolder is a PEFT LoRA adapter saved by `train/train_adapter.py`:

| File | Contents |
|---|---|
| `adapter_model.safetensors` | LoRA weights (rank 32, `lora_alpha` 64, on q/k/v/up/down projections of every layer) |
| `adapter_config.json` | PEFT configuration (`peft` 0.19.1, base model `Qwen/<backbone>`) |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | The backbone's tokenizer, saved with the adapter |
| `training_args.bin`, `README.md` | Training arguments and the model card written by TRL |

**How to download.** The evaluation reads adapters from `adapters/<backbone>/<task>/`
(override with `ADAPTER_DIR`). Download a backbone folder from the link above in a browser
(Google Drive zips it) and unzip it so the task subfolders land in that path, or use `gdown`:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1utLPQWuboA0L1tY-TREpuEBGm52Ox5UX" \
      -O adapters/Qwen2.5-1.5B-Instruct
```

- Oracle needs only the adapters of the 8 unseen tasks, so downloading those 8 task subfolders is enough.
- `gdown --folder` lists at most 50 files per folder. If it stops at that limit,
  download the task subfolders one at a time or use the browser.
- With these adapters the Oracle results match the paper. Adapters retrained with
  `train_adapter.py` can differ slightly (see [Training](#training)).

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
- To use the paper's adapters instead of training, download them (see [Trained adapters](#trained-adapters)).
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

Trained adapters, On-LoRA checkpoints, and result files are not tracked in this repository.
The paper's adapters can be downloaded (see [Trained adapters](#trained-adapters));
the steps above regenerate the rest.

## License

- **Code:** MIT License (see `LICENSE`).
- **Task data** in `data/`: derived from FLAN v2 and still subject to the licenses of the original datasets.

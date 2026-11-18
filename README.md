# On-LoRA

Artifact for the paper **"On-LoRA: Composing Shared LoRA Bases from the Prompt for
Efficient Multi-Task LLM Serving on Edge Devices"** (under submission).

An edge device that serves several language-model tasks from one frozen backbone
with LoRA needs a small memory footprint beside the backbone, low serving
latency, and accuracy on unseen tasks from the prompt alone. Methods that start
from a pool of per-task adapters keep a pool that grows with the task count, or a
generator whose size is set by its architecture. On-LoRA replaces the per-task
adapter pool with a fixed pool of small shared LoRA bases and a basis router per
adapted projection, trained once and jointly on the deployed tasks. For each
request, a prepass of the prompt through the frozen backbone yields a task
vector, every basis router selects the top-k bases and their weights from it, and
the selected bases are merged into one low-rank update that stays fixed while
the response is decoded. No adapter is loaded per request, the resident memory
is set by the size of the basis pool rather than by the task count, and an unseen
task needs no labeled examples or test-time optimization.

The repository holds the three parts of the artifact: the task data together with
the script that trains the per-task LoRA adapters, the code of On-LoRA and of the
two reference methods (Frozen LLM and Oracle), and the evaluation that measures
accuracy, memory, latency, throughput, and energy in one run on a GPU server or
an NVIDIA Jetson.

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

## Data

`data/flan42/` holds the 42 FLAN v2 tasks of the paper, 18 generation and 24
classification, saved with HuggingFace `datasets`. Each example has two fields,
`inputs` and `targets`; `pool_train/<task>` has 1,000 examples per task and
`pool_test/<task>` 200. The eight unseen tasks (`cnn_dailymail`,
`gem_common_gen`, `gem_dart`, `gem_e2e_nlg`, `ag_news_subset`, and three
`amazon_polarity` formats) are used only for evaluation; the other 34 are the
seen tasks. Task adapters train on the full `pool_train` split of their task,
On-LoRA on the first 120 examples of each seen task, and the evaluation uses the
first 30 test examples of each unseen task. Every script formats a prompt as
`Instruction: <inputs>\nResponse:`.

The data is released as used in the paper. The `dataset_info.json` files report
the example count of each split before sub-sampling; `datasets.load_from_disk`
returns the actual rows. FLAN often pairs one input with several targets, so 539
of the 8,400 test inputs also occur in the training split of their task; among
the evaluation requests this concerns four `gem_common_gen` prompts, which only
the Oracle adapter of that task has seen.

## Setup

```bash
pip install torch            # the build for your CUDA or JetPack version
pip install -r requirements.txt
```

`peft==0.19.1` is pinned because the adapter files are written and read in its
format. The backbones are Qwen2.5-0.5B, 1.5B, 3B, and 7B-Instruct. Scripts take
the short name (`Qwen2.5-1.5B-Instruct`) and load `Qwen/<short name>` from the
HuggingFace Hub; the weights are not part of this repository. To run offline, download a backbone once with
`huggingface_hub.snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")` and set
`HF_HUB_OFFLINE=1`.

## Training

```bash
python train/train_adapter.py Qwen2.5-1.5B-Instruct          # Oracle adapters of the 8 unseen tasks
SEED=0 python train/train_onlora.py Qwen2.5-1.5B-Instruct    # one On-LoRA basis pool
bash scripts/train.sh Qwen2.5-1.5B-Instruct                  # both, for seeds 0, 1, 2
```

`train_adapter.py` trains one LoRA adapter per task with TRL `SFTTrainer`:
rank 32, scaling 2 (`lora_alpha` 64), dropout 0.05 on the query, key, value, up,
and down projections, three epochs at a learning rate of 2e-4. The evaluation
needs only the adapters of the eight unseen tasks; `--tasks all` trains all 42.
Retrained adapters follow the paper's recipe but are not bit-identical to the
paper's adapters, so Oracle results can differ slightly.

`train_onlora.py` trains the basis pool and the basis routers jointly on the 34
seen tasks with the settings of the paper: M = 8 bases of rank r = 8, k = 2,
basis-mask rate ρ = 0.1, load-balance and diversity weights of 0.01, task vector
from layer ℓz ≈ 0.85L, AdamW at 2e-4 for three epochs with an effective batch of
16. These values are read from environment variables (`M`, `R`, `TOPK`, `RHO`,
`LAM_BAL`, `LAM_DIV`, `ZX_DEPTH`), and a checkpoint records them so that it is
evaluated with the configuration it was trained with. Checkpoints are written to
`checkpoints/<model>/onlora_seed<seed>.pt`.

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_eval.sh "Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct"
bash scripts/run_eval.sh Qwen2.5-1.5B-Instruct onlora 0       # one method and seed
bash scripts/run_jetson_eval.sh Qwen2.5-0.5B-Instruct         # on a Jetson
```

Each run evaluates one backbone, method, and seed in a fresh process and writes
`results/eval/<order>/<model>/<method>_seed<seed>.json`; finished runs are
skipped when a script is restarted, and a run that exceeds the device memory is
recorded as OOM. The 240 requests of the unseen tasks (30 per task, batch size
one) are issued in a random task order seeded by the seed, so every method sees
the same order. `ORDER=rr` switches to a round-robin order in which the task
changes on every request.

| Phase | Measures |
|---|---|
| `accuracy` | ROUGE-L on generation tasks, option-constrained exact match on classification tasks; GPU memory usage; setup time, TTFT, decoding time, and energy per request |
| `latency` | Setup time, TTFT, and time per token with exactly 64 generated tokens |
| `switch_cold` | The latency schedule with adapter files evicted from the OS page cache before every request |
| `throughput` | Requests per second over 50 consecutive requests |
| `adapter_op` | Decoding time with the adapter on minus off, the compute the adapter adds |

Resident memory, the memory a method keeps beside the backbone, is reported as
the exact size of its tensors. Setup time covers the Oracle's cache lookup and
adapter load, and On-LoRA's routing prepass and merge. Energy comes from NVML on
a GPU and from the INA3221 board sensor on a Jetson.

`run_eval.sh` sets `LOWMEM=1` on every device. On a Jetson, whose CPU and GPU
share one memory, it loads the model on the GPU only and caps the PyTorch
allocator below the free memory, so running out of memory raises an error that
is recorded instead of freezing the board; `run_jetson_eval.sh` adds
`guard_py.sh`, which stops a run when free memory falls below 500 MB. The
adapters and On-LoRA checkpoints are trained on a GPU server and copied to the
Jetson. Paths can be overridden with `DATA_DIR`, `ADAPTER_DIR`, `CKPT_DIR`,
`RESULTS_DIR`, and `MODEL_PATH` (see `utils/common.py`).

Trained adapters, On-LoRA checkpoints, and result files are not tracked here;
the steps above regenerate them.

## License

Code is released under the MIT License (see `LICENSE`). The task data in
`data/` is derived from FLAN v2 and remains subject to the licenses of the
original datasets.

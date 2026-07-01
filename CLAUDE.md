# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Project

Diffusion-based world model for CS:GO built on the [DIAMOND](https://github.com/eloialonso/diamond) framework. Denoiser (low-res) + optional upsampler (5× for curated) → frame prediction via EDM-style diffusion.

| Env config | Data | Notes |
|------------|------|-------|
| `env=csgo` | uncurated, pre-split `low_res/`/`full_res/` numpy on disk | `Dataset` class |
| `env=csgo_curated` | HDF5 files (one per episode) at 150×280 | `ASGDataset` reads on-the-fly, downsamples to `denoiser_size` |

---

## Development Workflow

**Code changes are made locally, then pushed to GCP and pulled/run on the remote instance.**

- Dependencies can be tested and compiled locally
- All training and evaluation runs on the GCP compute instance
- After making changes locally, push to GitHub, then SSH into the instance and pull
- **Always sync via git push/pull — never use `scp` to transfer files.** Exceptions: files excluded from git via `.gitignore`, or rescuing checkpoints off a VM that lacks GCS write access (see [Known Issues](#known-issues))

---

## GCP Instance Management

Per-VM configs live in `.claude/gcp-config-vm-<N>.yaml`. Base defaults in `.claude/gcp-config.yaml`. Zone and snapshot state are discovered dynamically from GCP — no manual tracking required.

- **Start a session:** `/gcp-start <N>` (e.g. `/gcp-start 1`)
- **End a session:** `/gcp-stop <N>`

Repo path on all VMs: `/workspace/Physical-AI` (also referred to as `/workspace/physical-ai` on some VMs — check case on first login).

### Killing training processes
Do **not** use `pkill -f 'python.*src/main.py'` — it kills the SSH session chain. `pgrep -f` also produces false positives (the SSH shell itself matches the pattern).

Use the PGID file instead:
```bash
kill $(cat /tmp/worldmodels_train.pgid)
```
Or if that file is missing: `pgrep -fa 'python.*src/main.py'` — inspect PIDs manually and kill only the training process.

---

## Monitoring

Training metrics are tracked in MLflow on a dedicated VM. The UI is accessible at:
`http://35.184.184.40:5000`

Note: the MLflow VM has a static-ish external IP, but it may change if the VM is recreated. Re-run `/gcp-mlflow-start` to get the current URI.

The MLflow tracking URI in `config/trainer.yaml` uses the **internal VPC IP** (`10.128.15.204:5000`), which stays within GCP and avoids firewall rules. The external IP above is for browser access only. Metrics are logged at two granularities:
- **Per-epoch**: all training/test losses logged after every epoch (always on)
- **Per-optimizer-step**: batch-level metrics logged every `mlflow_log_every_n_steps` optimizer steps (default: 20)

Watch the training log:
```bash
tail -f outputs/<run_name>/train.log
```

Quick memory diagnosis (run on VM):
```bash
# Real-time memory trend
tail -f memory.log

# Check for orphaned workers accumulating between runs
grep -a 'workers=' memory.log | tail -50

# Check available memory trend (steady decline = intra-run leak)
grep -a 'avail=' memory.log | awk '{print $1, $2, $4}' | tail -50
```

---

## Local Setup

```bash
uv sync
source .venv/bin/activate
```

Training data path is configured in `config/env/csgo.yaml` / `config/env/csgo_curated.yaml`. Canonical uncurated data: `gs://kurious-ml-dev/datasets/diamond/processed`.

---

## Commands

```bash
uv sync && source .venv/bin/activate

# Training
python src/main.py                                            # default config (csgo)
python src/main.py env=csgo_curated agent=csgo_curated run_name=<name>
python src/main.py run_name=smoke_test_<desc> training.num_final_epochs=1

# Resume a crashed run from its output directory
cd outputs/<run_name> && bash ../../scripts/resume.sh

# Evaluation
python src/evaluate.py --run_dir outputs/<run_name> --epoch <N>
python src/evaluate.py --run_dir outputs/<run_name> --epoch <N> --skip_fvd            # LPIPS only (faster)
python src/evaluate.py --run_dir outputs/<run_name> --epoch <N> --eval_batch_size 8   # more GPU parallelism
python src/evaluate.py --run_dir outputs/<run_name> --epoch 0  --random_init          # epoch-0 baseline (random weights)
bash scripts/eval_all_checkpoints.sh <run_name>

# Interactive play (loads DIAMOND reference model from HuggingFace by default)
python src/play.py
python src/play.py --run_dir outputs/<run_name> --epoch <N>   # supports --record, --fps, --compile
python src/play.py --save-hdf5 <dir>                          # record episode for notebook comparison

# Check checkpoint epoch
source .venv/bin/activate && python -c "import torch; s=torch.load('outputs/<run_name>/checkpoints/state.pt', map_location='cpu', weights_only=False); print(s['epoch'])"

# Monitor system memory / GPU
bash scripts/memory_logger.sh &
python scripts/gpu_monitor.py
```

There is no test suite or linter. Correctness is validated via smoke tests and comparing against DIAMOND reference outputs.

GCP VM lifecycle: `/gcp-start <N>` / `/gcp-stop <N>`. Kill training via PGID file (see above).

---

## GCS Data Access

The datasets and checkpoints live in GCS. Use `gsutil` for all access.

```bash
# List files in a bucket path
gsutil ls gs://kurious-ml-dev/datasets/diamond/processed/low_res/train/000/00/0

# Read/inspect a single file (e.g. a numpy array)
gsutil cp gs://kurious-ml-dev/datasets/diamond/processed/low_res/train/000/00/0/chunk_0.npy /tmp/
python -c "import numpy as np; a = np.load('/tmp/chunk_0.npy'); print(a.shape, a.dtype)"

# Open an HDF5 file from GCS directly (requires gcsfs)
python -c "
import gcsfs, h5py
fs = gcsfs.GCSFileSystem()
with fs.open('gs://kurious-ml-dev/.../<file>.hdf5', 'rb') as f:
    with h5py.File(f, 'r') as hf:
        print(list(hf.keys()))
"

# Download an entire directory
gsutil -m rsync -r gs://kurious-ml-dev/datasets/diamond/processed/low_res/train/ /workspace/low_res/train/

# Download a specific checkpoint from GCS
gsutil cp gs://aintropy-partner-data-prod/training/diamond/<run_name>/agent_versions/agent_epoch_NNNNN.pt /tmp/

# Check what checkpoints exist for a run
gsutil ls gs://aintropy-partner-data-prod/training/diamond/<run_name>/agent_versions/
```

The HDF5 files in the curated dataset follow the format used by `ASGDataset`/`CSGOHdf5Dataset`: keys `frame_i_x` (BGR uint8) and `frame_i_y` (float32 action vector) for each frame index `i`.

---

## Architecture

### Training pipeline

```
main.py
  → DDP spawn (src/main.py: _reap_previous_workers guards against worker leaks)
  → Trainer.__init__()  agent setup · dataset · DataLoaderMonitor
  → Trainer.run()
        train_component("denoiser")  → denoiser loss · checkpoint
        train_component("upsampler") → upsampler loss · checkpoint
        test_agent()  [every evaluation.every epochs] → FVD + LPIPS via autoregressive_rollout
        checkpoint()  → state.pt (every epoch) + GCS upload (every save_agent_every epochs)
```

All trainable components implement `StateDictMixin` for unified `state_dict()` / `load_state_dict()`, which powers the resume system.

`DataLoaderMonitor` wraps each `DataLoader` in a background thread with a prefetch queue. It **must** be closed via `close()` in a `finally` block in `train_component()` (`src/trainer.py`) — otherwise the fill thread blocks forever, leaking worker subprocesses (~1.1–1.5 GB RAM each).

### Diffusion models (`src/models/diffusion/`)

- `Denoiser` — EDM-style wrapper; same class for denoiser and upsampler
- `InnerModel` — U-Net with FourierFeatures noise embedding + action cross-attention. Actions can be passed as long indices (embedding lookup, ndim=2) **or** float32 one-hot vectors (matmul path, ndim=3); both paths produce identical results only if one-hot values are exactly {0, 1}.
- `DiffusionSampler` — Euler/Heun ODE solver; `fast.yaml` = 1 denoiser step + 1 upsampler step; `higher_quality.yaml` = 3 + 10 steps.

### WorldModelEnv (`src/envs/world_model_env.py`)

Maintains `obs_buffer (B, SL, C, H_low, W_low)`, `act_buffer (B, SL, ...)`, and `obs_full_res_buffer (B, SL, C, H_full, W_full)`.

`step(act)` flow:
1. `predict_next_obs()` → denoiser samples low-res next frame from `obs_buffer`
2. `upsample_next_obs(next_obs)` → bicubically upscales denoiser output, concatenates with `obs_full_res_buffer[-1]`, runs upsampler
3. Rolls both buffers left, inserts new frames at `[:, -1]`
4. Returns `obs_full_res_buffer[:, -1]` when upsampler is present

### Data (`src/data/`)

- **`Dataset`** — hierarchical `.pt`/HDF5 episode files (uncurated `csgo`), optional RAM caching, DDP-safe via `mp.Manager`. Carries a companion `dataset_full_res` for the upsampler: every `Segment` returned includes `info["full_res"]` fetched from the full-res backend at the same `SegmentId`.
- **`CSGOHdf5Dataset`** — reads `frame_i_x` (BGR uint8) / `frame_i_y` (float32 action) from HDF5, flips BGR→RGB, **bilinearly downsamples** (`F.interpolate`, on already-normalized floats) to `denoiser_size`. Sorts episodes by filename stem. Used by the `csgo` env branch, and was used historically for `csgo_curated` before `ASGDataset` replaced it (see [Known Issues](#known-issues)).
- **`ASGDataset`** — current `csgo_curated` backend. Reads the same HDF5 schema but resizes with **`cv2.resize(..., interpolation=cv2.INTER_AREA)`** on raw uint8 *before* normalizing, at a fixed `fx=0.2, fy=0.2` ratio. Sorts episodes by full path string (different episode-index ordering than `CSGOHdf5Dataset`). Indexed on first run via `Trainer._index_asg_dataset` (manual HDF5 length scan).

Spawn directories (`spawn_dir/{0..4}/`) contain pre-computed initial conditions for autoregressive rollout seeding: `act.npy` (long indices, shape `(SL,)`), `low_res.npy`, `full_res.npy` (float32). Generated by `scripts/hdf5_to_spawn.py`.

### Config composition (Hydra)

```
config/trainer.yaml          ← root (defaults: env=csgo, agent=csgo, world_model_env=fast)
  config/env/csgo.yaml             ← uncurated data paths, num_actions
  config/env/csgo_curated.yaml     ← denoiser_size: [30,56]; path_data_full_res: /workspace
  config/agent/csgo.yaml           ← model sizes, channel dims, conditioning frames
  config/agent/csgo_curated.yaml   ← upsampler upsampling_factor=5 → 150×280 output
  config/world_model_env/fast.yaml            ← 1-step (training / play.py default)
  config/world_model_env/higher_quality.yaml  ← 3+10 steps (notebook comparison)
```

Launch curated training with: `python src/main.py env=csgo_curated agent=csgo_curated run_name=<name>`

Override any parameter on the CLI with dot-notation: `python src/main.py denoiser.training.batch_size=64`

### Key files

| File | Purpose |
|------|---------|
| `src/main.py` | Entry point; Hydra config, DDP spawning, `_reap_previous_workers()` |
| `src/trainer.py` | `Trainer` class, epoch loop, dataset selection, `DataLoaderMonitor` |
| `src/agent.py` | `Agent` container: `denoiser`, `upsampler`, optional `rew_end_model` + `actor_critic` |
| `src/models/diffusion/denoiser.py` | EDM-style diffusion model; same class used for denoiser and upsampler |
| `src/models/diffusion/inner_model.py` | U-Net backbone with FourierFeatures noise embedding and action cross-attention |
| `src/models/diffusion/diffusion_sampler.py` | Inference-time Euler/Heun ODE solver |
| `src/data/dataset.py` | `Dataset`, `CSGOHdf5Dataset`, `ASGDataset` — episode management, HDF5 backends |
| `src/data/batch_sampler.py` | DDP-aware sequence sampler, weighted by episode length |
| `src/envs/world_model_env.py` | Imagination rollouts via denoiser + upsampler (used for RL; disabled in current runs) |
| `src/coroutines/collector.py` | Data collection as a Python generator (`send()`-based coroutine) |
| `src/evaluate.py` | Standalone FVD + LPIPS evaluation; loads agent from run dir, runs autoregressive rollout |

### Utility Scripts

| Script | Purpose |
|--------|---------|
| `scripts/resume.sh` | Resume training from `outputs/<run_name>/` with `common.resume=True` |
| `scripts/eval_all_checkpoints.sh <run_name>` | Download all agent checkpoints from GCS, evaluate each, log to MLflow |
| `scripts/memory_logger.sh` | Log memory/worker counts to `memory.log` every 15s; run in background |
| `scripts/gpu_monitor.py` | Real-time GPU utilization monitor |
| `scripts/hdf5_to_spawn.py` | Convert HDF5 episodes to spawn dir format (`act.npy`, `low_res.npy`, `full_res.npy`) |
| `scripts/extract_checkpoint.py` | Download a `state.pt` or agent `.pt` from GCS to a local path |
| `scripts/import_run.py` | Import an MLflow run from a remote tracking server |
| `scripts/benchmark_batch_sizes.sh` | Throughput benchmark across batch sizes |
| `scripts/train_parity.sh` | Compare loss curves against DIAMOND reference implementation |

---

## play.py vs compare_checkpoints.ipynb — quality gap

**Primary cause — different models, not code bugs.** `play.py` hardcodes the DIAMOND pretrained checkpoint from HuggingFace (`eloialonso/diamond`). The notebook uses the user's training checkpoints. If those checkpoints haven't converged to DIAMOND quality, rollouts will look noticeably worse regardless of sampling settings.

**Sampling settings favour the notebook** — `play.py` uses `fast.yaml` (1 denoiser step, 1 upsampler step) while the notebook uses `higher_quality.yaml` (3 + 10 steps). The notebook's per-frame quality ceiling is higher; the gap is model quality alone.

**Secondary seeding issue** — `play.py --save-hdf5` saves frames from the DIAMOND model's upsampled output (at DIAMOND's native resolution). The notebook resizes those frames to `(H_low, W_low)` = `(30, 56)` and `(H_full, W_full)` = `(150, 280)`. If DIAMOND's output resolution has a different aspect ratio (e.g., square 64×64), bilinear resize distorts the seed frames and the `obs_full_res_buffer` initial conditioning. This affects the first `SL` predicted frames until the buffers fill with the model's own predictions.

For a valid comparison, record the HDF5 from the same model under evaluation, not from DIAMOND's interactive play.

---

## Checkpointing

- `state.pt` saved locally every epoch (full training state, needed for resume); uploaded to GCS every `save_agent_every` (default 30) epochs
- GCS upload is silently skipped when `mlflow_run_id is None` (MLflow unreachable at startup) — **or fails outright if the VM's service account lacks GCS write scope**, see [Known Issues](#known-issues)
- Agent checkpoints (`.pt` files) are deleted locally after successful GCS upload; `num_to_keep: 3` — only the 3 most recent are kept on disk
- **Never delete `state.pt`** — it is the only local source of truth for resuming

Current GCS layout (as of 2026-07-01 reorg — all runs' `agent_versions/` now live under the shared partner-data-prod `diamond/` prefix, `state.pt` stays in kurious-ml-dev):
```
gs://kurious-ml-dev/diamond_weights/<run_name>/state.pt
gs://aintropy-partner-data-prod/training/diamond/<run_name>/agent_versions/agent_epoch_NNNNN.pt
```

---

## Active runs

| Run name | VM | Zone | Data bucket | Weights bucket | Status |
|----------|----|------|--------------|-----------------|--------|
| `train_tea_pearce_denoiser` | worldmodels-vm-1 | us-central1-f | local HDF5 (Tea Pearce) at `/workspace/train`; `gs://kurious-ml-dev/datasets/diamond/processed/low_res` is empty, do not resync | `state.pt` → `gs://kurious-ml-dev/diamond_weights/train_tea_pearce_denoiser/`; `agent_versions/*` → `gs://aintropy-partner-data-prod/training/diamond/train_tea_pearce_denoiser/agent_versions/` | 30/30 epochs done |
| `train_v6_curated_denoiser` | worldmodels-vm-4 | us-central1-f | `gs://aintropy-partner-data-prod/curation/v6/prioritize-v2/baseline-rescale-pt` synced to `/workspace/v6` | same layout, `.../diamond/train_v6_curated_denoiser/agent_versions/` | 60/60 epochs done (finished, `.run_is_over`) |
| `train_baseline_rescaled` | worldmodels-vm-6 | northamerica-northeast1-c | local HDF5 (`ASGDataset`) at `/workspace/train` | same layout, `.../diamond/train_baseline_rescaled/agent_versions/` | **Stuck at epoch 29/100** — training process hung (alive, holding GPU memory, but not progressing) after an unhandled crash during epoch-30 evaluation. See [Known Issues](#known-issues). |

`gs://aintropy-partner-data-prod/training/diamond/baseline_rescaled_100/` is a separate, earlier checkpoint set (not tied to a currently-running VM) — reorganized so its `state_epoch26.pt` full-state snapshot lives in `agent_versions/state_epoch_00026.pt` alongside `agent_epoch_00020.pt`.

---

## Known Issues

### `test_agent()` crashes when `test_dataset is None` (csgo_curated path)
`Trainer.__init__` unconditionally sets `self.test_dataset = None` for `cfg.env.train.id == "csgo_curated"` (the `ASGDataset` path has no separate test split). But `test_agent()`/`test_component()` doesn't guard against this — if `evaluation.should` is left `True` (default) and `evaluation.every` epochs is hit, it tries to iterate a `DataLoader` built on `None` → `TypeError: 'NoneType' object is not iterable`, which propagates up and kills the run. This is what took down `train_baseline_rescaled` on vm-6 at epoch 30.
**Workaround:** always pass `evaluation.should=False` for `csgo_curated` runs until `test_component` is patched to skip cleanly when `test_dataset is None`.

### vm-6 has no GCS write access
`worldmodels-vm-6`'s compute service account scopes are `devstorage.read_only`, `logging.write`, `monitoring.write`, `service.management.readonly`, `servicecontrol`, `trace.append` — **no storage write scope**. Any `gsutil cp`/upload (including the trainer's own automatic checkpoint upload) fails with `403 Provided scope(s) are not authorized`, which surfaces misleadingly as a `RefreshError: Reauthentication is needed` in logs (it is not a token-expiry issue). Fixing this requires `gcloud compute instances set-service-account` with updated scopes, which requires **stopping the instance** — do this deliberately, not as a side effect of another task. Until fixed, rescue checkpoints off vm-6 via `gcloud compute scp` to a machine with proper `gsutil` auth, then upload from there.

### Dataset resize discrepancy: `ASGDataset` vs `CSGOHdf5Dataset`
The `csgo_curated` pipeline switched from `CSGOHdf5Dataset` to `ASGDataset` in commit `aa0bb55` (2026-06-30). The two classes' obs preprocessing differs:
- `CSGOHdf5Dataset`: normalize to `[-1,1]` first, then bilinear `F.interpolate` to `denoiser_size` (no anti-aliasing — aliases on 5× downsample, but this is what the reference 600-epoch run (`train_baseline_v1_600e_d32x4_u8x4`, started 2026-06-16) was trained with)
- `ASGDataset`: `cv2.resize(..., interpolation=cv2.INTER_AREA)` on raw uint8 *before* normalizing (proper anti-aliased box-average downsample)

Measured on the same VM-1 Tea Pearce frame: mean abs diff ~0.045, max abs diff up to ~1.14 (on a `[-1,1]` scale) between the two resize outputs — concentrated on high-frequency features (crosshair, muzzle flash, thin UI elements) that likely carry action-correlated signal. Action tensors, mask_padding, and everything else read from HDF5 are byte-identical between the two classes. This is the leading suspect for `train_tea_pearce_denoiser` (trained with `ASGDataset`) rendering actions noticeably worse than the reference run (trained with `CSGOHdf5Dataset`) despite using the same underlying data and model architecture. Package versions (torch/numpy/h5py/opencv), CUDA/cuDNN/driver versions, and SDPA/TF32 precision settings were all confirmed identical between the two runs — ruled out as the cause.
**Not yet fixed** — pending decision to patch `ASGDataset.__getitem__` to match `CSGOHdf5Dataset`'s normalize-then-bilinear-interpolate order, and re-run a controlled comparison.

---

## Precision Settings (must match DIAMOND csgo branch)

```python
torch.backends.cuda.matmul.allow_tf32 = True   # matches DIAMOND — ~4x speedup on A100
torch.backends.cuda.enable_flash_sdp(False)     # disabled — not in DIAMOND
# enable_mem_efficient_sdp intentionally NOT disabled (see history below)
# cuDNN TF32 defaults to True — do not explicitly set
```

These are set in `src/trainer.py` `__init__`. Do not change them without verifying against the DIAMOND csgo branch (`eloialonso/diamond`, `src/trainer.py:42`).

**History:** mem-efficient SDPA was disabled May 17–27 (forcing pure "math" attention), then re-enabled on May 27 (`00f7cb1`) because math-only attention OOMs on 150×280 curated frames (54GB attention matrix at U-Net level 2). Both the reference 600-epoch run (started 2026-06-16) and current runs post-date this fix, so precision settings are not a source of divergence between them.

---

## Training Config (current production values)

```yaml
training:
  num_workers_data_loaders: 4   # 8 showed no throughput improvement
  num_final_epochs: 600
  mlflow_log_every_n_steps: 20  # batch-level metrics (0 = disable intra-epoch logging)

evaluation:
  should: True
  every: 30                     # FVD + LPIPS eval runs every 30 epochs — MUST be False for csgo_curated, see Known Issues

denoiser.training:
  batch_size: 32
  grad_acc_steps: 4             # effective batch = 128

upsampler.training:
  batch_size: 8
  grad_acc_steps: 4             # effective batch = 32

checkpointing:
  save_agent_every: 30          # GCS uploads at multiples of 30; set to 30 for long 600-epoch run
  num_to_keep: 3
```

**Effective batch size parity with DIAMOND** — as long as `batch_size × grad_acc_steps` is the same, Adam self-corrects for gradient magnitude changes from different split configurations.

---

## Known OOM Issues

Two OOM bugs were fixed on 2026-05-18:
- **Bug 1** (`src/main.py`): Orphaned DataLoader workers accumulating across restarts — fixed via `_reap_previous_workers()`
- **Bug 2** (`src/trainer.py`): `DataLoaderMonitor` fill thread leak (~18–27 GB/hour) — fixed via `close()` in `finally`

A **third, slower memory leak** was observed on 2026-05-21 and remains unresolved:

**Bug 3 — Slow intra-run RAM drain (~1.5 GB/hour)**
Training on VM-1 (a2-highgpu-1g, 85 GB RAM) OOM-killed at ~07:44 UTC on 2026-05-21 after ~7 hours of running. Memory drained from ~17 GB available at training start (00:39 UTC) to ~2 GB at crash. Rate: ~1.5 GB/hour. Source not yet identified; Bugs 1 & 2 root causes have been ruled out.

Diagnosis signals (from `memory.log`):
- `avail` declining at ~1–2 GB/hour with `workers=4` (training active) → slow leak active
- After OOM: `avail` jumps to ~80 GB, `workers=2` (2 orphaned workers survive)

**Diagnostic caveat:** `train_rss=2MB` in `memory.log` is unreliable — the logger does not correctly capture the main process RSS. Do not use it for process-level memory tracking.

---

## Finetuning from a Pretrained Checkpoint

To start a finetune run from an existing agent checkpoint (e.g. epoch 300 of a baseline):

### 1. Sync new data
```bash
gsutil -m rsync -r gs://<bucket>/path/to/train/ /workspace/train/
```
`CSGOHdf5Dataset`/`ASGDataset` append `/train` to `path_data_full_res`, so if data is at `/workspace/train/`, pass `env.path_data_full_res=/workspace`.

### 2. Zero-epoch init (creates output dir and initial state.pt)
```bash
cd /workspace/Physical-AI
.venv/bin/python src/main.py \
  run_name=<run_name> \
  env=csgo_curated agent=csgo_curated \
  env.path_data_full_res=/workspace \
  training.num_final_epochs=0
```
This creates `outputs/<run_name>/checkpoints/state.pt` with epoch=0.

### 3. Patch state.pt with the pretrained agent weights
```python
# /tmp/patch_checkpoint.py
import torch, sys, shutil
from pathlib import Path
state_pt = Path(sys.argv[1])
agent_ckpt = sys.argv[2]
sd = torch.load(state_pt, map_location='cpu', weights_only=False)
agent_sd = torch.load(agent_ckpt, map_location='cpu', weights_only=False)
sd['agent'] = agent_sd
sd['epoch'] = 300               # epoch to resume from
sd['num_epochs_collect'] = 0    # static dataset — must not be None
shutil.copy(state_pt, state_pt.with_suffix('.pt.bak'))
torch.save(sd, state_pt)
```
Run: `.venv/bin/python /tmp/patch_checkpoint.py outputs/<run_name>/checkpoints/state.pt <path_to_agent_ckpt.pt>`

**`num_epochs_collect` must be set to 0** — it is `None` after zero-epoch init, which causes a `TypeError` when `run()` skips the `if self.epoch == 0` block on resume.

### 4. Resume training
```bash
rm -f outputs/<run_name>/.run_is_over   # zero-epoch init creates this; always remove before resuming
nohup setsid .venv/bin/python src/main.py \
  run_name=<run_name> \
  env=csgo_curated agent=csgo_curated \
  env.path_data_full_res=/workspace \
  common.resume=True \
  hydra.output_subdir=null \
  hydra.run.dir=outputs/<run_name> \
  training.num_final_epochs=<target_epoch> \
  checkpointing.save_agent_every=<N> \
  </dev/null >outputs/<run_name>/train.log 2>&1 &
```

**Never pre-write `/tmp/worldmodels_train.pgid` from shell** — `main.py` writes its own PGID at startup. Writing it from the shell before Python starts causes the process to kill itself.

Use `setsid` (not `nohup ... &` alone) to properly detach the process group.

---

## Indexing Skip on Resume

`CSGOHdf5Dataset` accepts a `lengths` parameter to skip per-file HDF5 re-indexing on resume. This is wired up in `src/trainer.py`: before constructing the dataset, it peeks at `state.pt` to load saved lengths:

```python
_saved_train_lengths, _saved_test_lengths = None, None
if cfg.common.resume and self._path_state_ckpt.exists():
    _sd = torch.load(self._path_state_ckpt, map_location='cpu', weights_only=False)
    _saved_train_lengths = _sd.get('train_dataset', {}).get('lengths', None)
    if cfg.evaluation.should:
        _td = _sd.get('test_dataset') or {}
        _saved_test_lengths = _td.get('lengths', None)
```

**`or {}`** is required — `test_dataset` is stored as `None` in state.pt when there is no test set, not as a missing key. `ASGDataset` has its own equivalent one-off indexer, `Trainer._index_asg_dataset`.

---

## tqdm in Log Files

Hydra replaces `sys.stderr` with a `_Tee` object that lacks `isatty()`. tqdm detects this and falls back to `\n` per update, flooding the log.

**Fix:** wrap `sys.stderr` with a thin class that claims `isatty() = True`:

```python
class _TtyStderr:
    def __init__(self, f): self._f = f
    def write(self, s): return self._f.write(s)
    def flush(self): return self._f.flush()
    def isatty(self): return True

_TQDM_FILE = _TtyStderr(sys.stderr)
```

Pass `file=_TQDM_FILE` to all `tqdm`/`trange` calls. This forces `\r`-based overwriting, so `tail -f train.log` shows a live bar rather than thousands of lines.

This wrapper is defined at module level in both `src/trainer.py` and `src/data/dataset.py`.

---

## StateDictMixin: None values on resume

`StateDictMixin._set_field` calls `obj.load_state_dict(v)` for fields that have a `state_dict` method. If `v` is `None` (field was `None` when the checkpoint was saved), this raises `AttributeError: 'NoneType' object has no attribute 'keys'`.

**Fix** (in `src/utils.py`): skip `load_state_dict` when the stored value is `None` — the freshly-initialized object is already correct:

```python
def _set_field(self, k, v):
    if k in self._fields_sd and v is not None:
        getattr(self, k).load_state_dict(v)
    elif k not in self._fields_sd:
        setattr(self, k, v)
```

---

## Disk Management

`/workspace` fills up quickly (hundreds of GB consumed by full-res HDF5 datasets). Monitor before runs:
```bash
df -h /workspace
```

Safe to delete:
- `outputs/smoke_test_*` after smoke tests confirm behavior
- Old dated `outputs/YYYY-MM-DD/` runs
- A crashed run's output dir **only after** confirming no resumable checkpoint inside

Never delete:
- `/workspace/train`, `/workspace/low_res`, `/workspace/full_res`, `/workspace/v6` (training data)
- The active run's `outputs/<run_name>/checkpoints/state.pt`

---

## Run Naming

`run_name` in `config/trainer.yaml` drives three things consistently:
- Hydra output directory: `outputs/<run_name>/`
- GCS checkpoint prefix (see [Checkpointing](#checkpointing))
- MLflow display name

Override on the CLI: `python src/main.py run_name=my_run_name`. Use `--name <value>` as a shorthand for `mlflow.run_name=<value>`.

**Smoke tests** must be prefixed with `smoke_test`:
```bash
python src/main.py run_name=smoke_test_<description> training.num_final_epochs=1
```

**All long-running processes on GCP must be launched with `nohup setsid ... &`** — SSH sessions drop; without it the process dies when the connection closes.

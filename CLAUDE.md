# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

---

## Project

This is a **clean fork** of [eloialonso/diamond](https://github.com/eloialonso/diamond), `csgo` branch (remote: `aintropy-ai/diamond-aintropy-fork`, branch `main`). Diffusion-based world model for CS:GO — denoiser (low-res) + upsampler (5×) → frame prediction via EDM-style diffusion. Vanilla upstream code; only `.gitignore` and this file have been touched so far.

**Do not confuse this with the `Physical-AI` repo** (`/Users/mayanksengupta/Desktop/Physical-AI`) — that is a heavily modified downstream fork with `ASGDataset`, curated HDF5 pipelines, MLflow, GCP automation skills, etc. None of that exists here. This repo has:
- No `csgo_curated` env, no `ASGDataset`, no `evaluate.py`, no `browse.py`
- **wandb** for tracking (not MLflow) — disabled by default (`wandb.mode: disabled` in `config/trainer.yaml`)
- No `.claude/` GCP config directory — VM lifecycle skills (`/gcp-start` etc.) from `Physical-AI` do not apply; SSH/manage GCP VMs directly via `gcloud`

---

## Data

Only one dataset path in this repo: **`csgo`** env, using the original Tea Pearce CS:GO dataset (`dataset_dm_scraped_dust2` from [Counter-Strike_Behavioural_Cloning](https://github.com/TeaPearce/Counter-Strike_Behavioural_Cloning)).

- `path_data_low_res` / `path_data_full_res` are set in `config/env/csgo.yaml` (both `null` by default — must be set).
- Prepare raw `.tar` downloads with `python src/process_csgo_tar_files.py <tar_folder> <output_folder>`, which produces `low_res/` and `full_res/` subfolders.
- `CSGOHdf5Dataset` (`src/data/dataset.py`) reads `frame_i_x` (BGR uint8, flipped to RGB) / `frame_i_y` (float32 action) from HDF5 — this is the **full-res** companion dataset. The **low-res** training dataset is the hierarchical `.pt`-episode `Dataset` class, built from `static_dataset.path = ${env.path_data_low_res}`.
- `num_actions: 51`, keymap: `csgo` (`src/csgo/keymap.py`).
- 51 actions, `test_split.txt` lists the held-out 500-episode test split by episode id.

---

## Commands

```bash
pip install -r requirements.txt   # conda env recommended, python 3.10
# (no uv/pyproject in this repo — plain pip + requirements.txt)

# Training (edit config/env/csgo.yaml first: path_data_low_res / path_data_full_res)
python src/main.py

# Resume a crashed/stopped run from its output directory
cd outputs/<date>/<time> && bash ../../../scripts/resume.sh
# equivalent to: python src/main.py common.resume=True hydra.output_subdir=null hydra.run.dir=.

# Interactive play (downloads the official DIAMOND CSGO checkpoint from HuggingFace by default)
python src/play.py
python src/play.py --compile   # faster inference after warmup
```

Override any config value on the CLI with dot-notation, e.g. `python src/main.py denoiser.training.batch_size=64`.

There is no test suite or linter in this repo.

---

## Config composition (Hydra)

```
config/trainer.yaml                         ← root (defaults: env=csgo, agent=csgo, world_model_env=fast)
  config/env/csgo.yaml                            ← path_data_low_res / path_data_full_res / num_actions=51
  config/agent/csgo.yaml                          ← denoiser + upsampler InnerModelConfig (channels/depths/attn), rew_end_model=null, actor_critic=null
  config/world_model_env/fast.yaml                ← 1 denoiser step + 1 upsampler step (training / play.py default)
  config/world_model_env/higher_quality.yaml      ← more steps, higher quality / slower
```

Key `trainer.yaml` defaults:
```yaml
checkpointing: { save_agent_every: 5, num_to_keep: 11 }
training: { should: True, num_final_epochs: 600, num_workers_data_loaders: 4 }
evaluation: { should: True, every: 20 }
denoiser.training: { batch_size: 16, grad_acc_steps: 8, steps_per_epoch: 400 }
upsampler.training: { batch_size: 4, grad_acc_steps: 8, steps_per_epoch: 400 }
static_dataset: { path: ${env.path_data_low_res}, ignore_sample_weights: True }
```

Since `env.path_data_low_res` is non-null for `csgo`, `static_dataset.path` is set → `Trainer._is_static_dataset = True` → no online collection, purely offline training on the pre-downloaded dataset.

---

## Architecture

### Training pipeline (`src/trainer.py`)
```
main.py → (DDP spawn if multi-GPU) → Trainer.__init__() → Trainer.run()
  run():
    train_agent()  → train_component("denoiser"), train_component("upsampler")  [per epoch]
    test_agent()   → test_component(...)   [every evaluation.every epochs, evaluation.should=True]
    save_checkpoint()  → state.pt + agent copies every checkpointing.save_agent_every epochs
```
- `self.train_dataset` = `Dataset` (low-res `.pt` episodes) with a `dataset_full_res` companion (`CSGOHdf5Dataset`) — every `Segment.info["full_res"]` is fetched from the full-res backend at the same `SegmentId`, used for upsampler training.
- `self.test_dataset` = separate `Dataset` instance pointed at the test split.
- All trainable components implement `StateDictMixin` (`src/utils.py`) for unified `state_dict()`/`load_state_dict()`, powering resume.
- `torch.backends.cuda.matmul.allow_tf32 = True` is set at `Trainer.__init__` — do not change without checking upstream.

### Diffusion models (`src/models/diffusion/`)
- `Denoiser` — EDM-style wrapper; same class used for both denoiser and upsampler (`upsampling_factor: null` vs `5` in `config/agent/csgo.yaml` distinguishes them).
- `InnerModel` — U-Net with FourierFeatures noise embedding + action cross-attention.
- `DiffusionSampler` — Euler/Heun ODE solver; `fast.yaml` vs `higher_quality.yaml` trade sampling steps for quality.

### WorldModelEnv (`src/envs/world_model_env.py`)
Autoregressive rollout via denoiser + upsampler; used for actor-critic RL in imagination (disabled here — `actor_critic: null`, `rew_end_model: null` in `config/agent/csgo.yaml`) and for `play.py`'s interactive mode.

### Data (`src/data/`)
- **`Dataset`** (`src/data/dataset.py`) — hierarchical `.pt` episode files, optional RAM caching (`training.cache_in_ram`), DDP-safe via `mp.Manager`.
- **`CSGOHdf5Dataset`** — reads `frame_i_x`/`frame_i_y` from `.hdf5` files, used as the full-res companion dataset only (see Data section above). Indexed once at construction (`_length_one_episode = 1000` assumed fixed).

### Key files
| File | Purpose |
|------|---------|
| `src/main.py` | Hydra entry point, DDP spawn |
| `src/trainer.py` | `Trainer` — epoch loop, dataset/dataloader setup, checkpointing |
| `src/agent.py` | `Agent` container: `denoiser`, `upsampler`, optional `rew_end_model` + `actor_critic` |
| `src/models/diffusion/denoiser.py` | EDM-style diffusion model |
| `src/models/diffusion/inner_model.py` | U-Net backbone |
| `src/models/diffusion/diffusion_sampler.py` | Euler/Heun ODE sampler |
| `src/data/dataset.py` | `Dataset`, `CSGOHdf5Dataset` |
| `src/data/batch_sampler.py` | DDP-aware weighted sequence sampler |
| `src/envs/world_model_env.py` | Autoregressive imagination rollouts |
| `src/process_csgo_tar_files.py` | Convert raw Tea Pearce `.tar` downloads → `low_res/`/`full_res/` |
| `src/play.py` | Interactive play (loads official DIAMOND HF checkpoint by default) |
| `scripts/resume.sh` | Resume training in-place with `common.resume=True` |
| `scripts/import_run.py` | Import a wandb run |

---

## GCP VM Access

No `.claude/gcp-config*.yaml` exists in this repo, so the `/gcp-start`/`/gcp-stop` skills (which read those files, defined in `Physical-AI`) are not usable here as-is. Manage the following VMs directly via `gcloud compute ssh <name> --zone=<zone>`:

| VM | Zone |
|----|------|
| `worldmodels-vm-1` | `us-central1-f` |
| `worldmodels-vm-4` | `us-central1-f` |

(Zone info carried over from prior `Physical-AI` session context — verify with `gcloud compute instances list` if SSH fails.)

### Killing training processes
Do **not** use `pkill -f 'python.*src/main.py'` — it can kill the SSH session chain, and `pgrep -f` produces false positives (matches the SSH shell itself). Identify the actual training PID with `ps aux | grep main.py` and inspect before killing, or track it explicitly when launching (e.g. write `$!` to a file right after `setsid ... &`).

**All long-running processes on GCP must be launched with `nohup setsid ... &`** — SSH sessions drop; without it the process dies when the connection closes.

---

## Known Issues / Notes

None yet — this is a fresh checkout. Update this section as issues are discovered in this repo specifically (do not carry over `Physical-AI`'s issue log; that codebase has diverged significantly).

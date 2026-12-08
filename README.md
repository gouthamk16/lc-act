# LC-ACT

LC-ACT is an 8.0M-parameter language-conditioned action-chunking transformer for the Franka Panda arm in MuJoCo LIBERO. It trains on all 40 tasks across Spatial, Object, Goal, and Long on a single 8 GB GPU (1.7 GB peak VRAM) and runs in 7 ms per control step.

https://github.com/user-attachments/assets/625e6b4f-1673-4be4-ab51-8bfe6b167ec2

*Closed-loop rollout of the 40-task policy in the web console (`python -m lc_act.sim.live`).*

![Panda arm picking an object and placing it in the basket, frames left to right](assets/image.png)

*LIBERO-Object rollout: reach, grasp, carry, and release into the basket.*

## Architecture

![LC-ACT architecture: (a) forward pass from two cameras, instruction and state to a 16-step action chunk, with training-only heads; (b) FiLM language conditioning; (c) closed-loop temporal ensembling](assets/architecture.png)

*(a) One forward pass at control step t; dashed parts are training-only. (b) FiLM from the instruction, zero-initialized. (c) Closed-loop inference with the ACT temporal ensemble. Editable source: [assets/architecture.svg](assets/architecture.svg).*

At each step, the policy takes two 128x128 RGB views (workspace and wrist, two adjacent frames each), the 8-D robot state, and a text instruction.

A trainable ResNet-18 cut after `layer3` encodes each camera view into an 8x8 token grid with 2-D sinusoidal positions and a camera ID. Frozen CLIP text turns the instruction into one cached token that modulates each ResNet stage and the visual tokens via FiLM. From those 130 tokens (visual, language, and state), a 256-wide pre-norm transformer (3 encoder layers, 2 decoder layers) predicts a 16-step chunk of 7-D relative pose and gripper actions.

Training adds two auxiliary heads that predict frozen DINOv2-small features for the current frame and the frame 15 steps ahead, and inference drops them. In closed loop, the policy replans at each environment step and executes the ACT temporal ensemble (decay 0.01) over all chunks covering that step.

See [docs/design.md](docs/design.md) for architecture details and the Kaggle runner.

## Results

All numbers come from `lc_act.sim.bench` across all 40 tasks at LeRobot step caps (280 for Spatial and Object, 300 for Goal, 520 for Long). The 20/task runs test init states 0 to 19 (800 rollouts). The 50/task runs test init states 0 to 49 (2,000 rollouts), which is MINERVA's evaluation protocol.

| Suite | Single model (20/task) | 4-model ensemble (20/task) | **4-model ensemble (50/task)** | MINERVA-9.66M (50/task) | π₀.₅ (LeRobot) |
| --- | --- | --- | --- | --- | --- |
| Spatial | 98.5% | 98.0% | **97.6%** | 98.4% | 97.0% |
| Object | 100.0% | 99.5% | **99.6%** | 99.0% | 99.0% |
| Goal | 99.0% | 100.0% | **98.8%** | 98.4% | 98.0% |
| Long | 91.0% | 95.0% | **92.6%** | 94.0% | 96.0% |
| **Average** | 97.12% | 98.12% | **97.15%** | 97.45% | 97.5% |
| Inference params | 8.0M | 31.8M | 31.8M | 9.66M | ~3B |

Averaging action chunks across four seeds of the same 24,656-step configuration (40 minutes on an RTX 4060 Laptop GPU, 90% per-task split) reaches 97.15% over 2,000 rollouts, 0.30 points behind MINERVA-9.66M. Single-model runs of the same setup scored 94.25%, 95.00%, 95.75%, and 97.12% on 20/task (mean 95.5%), a seed spread of ±1.5 points.

The 0.30-point gap comes from two Long tasks: mug on plate plus pudding (`libero_10/6`, 74% over 50 inits) and both moka pots on the stove (`libero_10/8`, 86%, 29 demos). On the moka pots, the arm stalls with an open gripper over the second pot. Longer runs, lower learning rates, a training-time progress head, uncertainty-weighted ensembling, and 4-to-1 distillation all failed to beat the baseline. Full experiment logs are in [artifacts/autoresearch_log.tsv](artifacts/autoresearch_log.tsv).

## Install

Install CUDA PyTorch wheels first, then the remaining dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

## Usage

Build the 128 px q95 JPEG frame cache (~25 min, 3.6 GB kept) and the frozen DINOv2-small teacher targets (~15 min, 420 MB) before your first training run:

```bash
python -m lc_act.training.cache
python -m lc_act.training.teacher
```

Train the 24,656-step baseline configuration (90% per-task holdout split, ~40 min on an 8 GB GPU at batch 64):

```bash
python -u -m lc_act.training.train --out outputs/lc_act_film40 --budget-steps 24656 --seed 0
```

Omit `--budget-steps` to train on all episodes with `--max-hours` and `--epochs`. Pass `--resume <checkpoint>` to continue an interrupted run, or `--object-only` to train on the 10 Object tasks.

Benchmark all 40 tasks (pass multiple paths after `--ckpt` to average chunks across seeds from the same training split):

```bash
python -m lc_act.sim.bench --ckpt outputs/lc_act_film40/last.pt --episodes 50 --out outputs/lc_act_film40/bench.json
```

Each LIBERO environment holds ~2.9 GB of RAM, so `--envs 2` is the default. Use `--first-init K` to split a 50/task benchmark across machines.

Launch the live web console and open `http://127.0.0.1:8765` to pick a task or type an instruction:

```bash
python -m lc_act.sim.live --ckpt outputs/lc_act_film40/last.pt
```

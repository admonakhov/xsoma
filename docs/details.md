# Details of XSoma

The [README](../README.md) has the short version, and [holosoma_task.md](holosoma_task.md) describes the task.

## Requirements

Linux with `g++` and `curl`, an NVIDIA GPU with driver 580 or newer, and 17 GB of disk space. CUDA 12 is installed together with the Python packages. For driver 570, install `warp_lang-1.19.0+cu12` from the [Warp releases](https://github.com/NVIDIA/warp/releases). We trained on H100s with 80 GB of memory.

`pip install -r requirements.txt` installs the evaluation, and `source tools/fast_env.sh` installs the training in its own environment and sets `PY_TRAIN`. In a new terminal, activate `.venv` and source `tools/fast_env.sh` again.

## Presets

| Preset | GPUs | Goal |
|---|---:|---|
| `v5` | 1 | Used for the results on one GPU. 58 seconds, final return 301.3 |
| `v5x4` | 4 | Used for the results on four GPUs, with twice as many imagined rollouts per policy update. 31 seconds, final return 301.2 and 0.21 % falls |
| `r1`, `r1_14dof` | 1 | Unitree R1 velocity tracking in MuJoCo Warp, with 24 or 14 actuated joints. Add `--terrain plane` for flat ground. |
| `best1`, `best2`, `best3`, `best4` | 1 to 4 | From version 4, with older settings. The legs of these policies cross, so do not use them on a robot |
| `best4r` | 4 | From version 4: like `best4`, but without the 20 iterations that `best4` runs before the training to warm up the GPUs |
| `fullret1`, `fullret4` | 1, 4 | From version 4: the feet stay apart, but the policy passes the test later |
| `sim2real1`, `sim2real4` | 1, 4 | Full terrain height, delays, motor limits, sensor noise and more randomization |

On four GPUs, one GPU runs the simulator, one trains the world model, and two train the policy.

## Results

| One H100 | Training time until the target |
|---|---:|
| **XSoma** | **4.2 s** |
| ∇PO | 54 s |
| FastSAC | 756 s |
| PPO | not within 15 minutes |

A policy reaches the target when its reward for tracking the linear velocity is at least 0.95 and the one for the yaw angular velocity at least 0.8.

After one minute of training, the policies of XSoma already have a higher return than the policies of all baselines after 15 minutes:

| One H100 | Training time | Return | Falls | Linear velocity error | Yaw velocity error |
|---|---:|---:|---:|---:|---:|
| **XSoma** | **58 s** | **301.3** | 0.30 % | 0.41 m/s | 0.10 rad/s |
| **XSoma** | 15 min | **304.5** | 0.30 % | 0.42 m/s | 0.10 rad/s |
| ∇PO | 15 min | 299.6 | 0.20 % | 0.46 m/s | 0.08 rad/s |
| FastSAC | 15 min | 297.4 | 0.51 % | 0.50 m/s | 0.16 rad/s |
| PPO | 15 min | 196.4 | 50.8 % | 0.71 m/s | 0.33 rad/s |

With four H100s, XSoma reaches a return of 300.5 after 24 instead of 37 seconds. To reach the target, one H100 is faster (4.2 instead of 6.2 seconds), because the program starts faster on one GPU.

## How we measured

- **Time.** We measure from the start of the program until the policy is saved. The compiled programs are already on the disk, because only the first run has to compile them, which takes a few minutes. The second run still starts about 1.5 seconds slower than all runs after it, so measure from the third run on. Versions 1 to 4 (the tags `v1` to `v4`) did not count the start of the program, so their times cannot be compared with these.
- **Evaluation.** We evaluate each policy in 2048 episodes of 20 seconds in MuJoCo Warp, with random pushes and without action noise. We train in NablaEngine, so every policy is tested in a simulator that it was not trained in. All results are from simulation.
- **Test.** A run reaches the target when three consecutive checkpoints reach it, and we report the time at which the first of them is saved. In all runs of XSoma, ∇PO and FastSAC, every later checkpoint that we evaluated also reaches the target.
- **Runs.** All results are means over five seeds. We save a policy of XSoma every 10 iterations, which is about every 0.1 seconds. We evaluate all of these policies around the target and fewer of them later in the training. We save and evaluate a policy of ∇PO about every 6 seconds around the target, and a policy of FastSAC and PPO about every 15 seconds. "After 15 minutes" means the last policy that we evaluated before 15 minutes. For the time until a return of 300.5, we take the first time in each run, interpolated between two evaluated policies.
- **Baselines.** We train FastSAC and PPO with the code and the hyperparameters of Holosoma, in the version of 23 December 2026 (commit `efd7676`). Both train in MuJoCo Warp with 4096 parallel environments and at half of the terrain height, like in our evaluation. With the version of November 2026, FastSAC needed 634 seconds (eight seeds). We train [∇PO](https://github.com/sailab-ai/NablaPO) (version 0.1.1) with its official code on our implementation of the task and tuned its hyperparameters for this task (row E16 in [TRIED.md](../TRIED.md)). ∇PO trains in NablaEngine, like XSoma.
- **GPUs.** All results in the tables and in the figure were measured on the same type of GPU, the H100 with 80 GB.
- **Legs.** Holosoma's task does not simulate contacts between the two legs. We therefore also evaluate the policies in MuJoCo with these contacts, in 200 episodes of 10 seconds per seed. With the final policies of both presets, `v5` on one GPU and `v5x4` on four, none of 1,000 episodes ends with a fall. The first policies that reach the target on one GPU still fall in 15 % of the episodes, so we recommend the last policy of the training.

## Evaluation

With `v5` and `v5x4`, `run_best.sh` saves a policy every 3 seconds and at the end of the training. It then evaluates all saved policies and writes the results to `eval.jsonl` in the folder of the run, which takes about 5 minutes on an H100. With `--ckpt_minutes 0` at the end of the command, it saves a policy every 10 iterations instead. These are about 600 policies for `v5`, which need 1 GB, and their evaluation takes almost two hours. You need this option to measure the 4.2 seconds until the target, because `run_best.sh` otherwise saves its first policy after about 5 seconds.

For other tests:

```bash
LAST=$(ls runs/walk/ckpt/*.npz | tail -1)                # the last policy of a run
python -m xsoma.evaluate runs/walk                       # evaluate all policies of a run again
python -m xsoma.evaluate runs/walk --scale 1.0           # full terrain height, writes eval_scale1.jsonl
python tools/eval_legs.py $LAST                          # falls with contacts between the legs
python tools/make_figures.py                             # the figure and the numbers above, from results/
python tools/rollout.py ckpt=$LAST                       # records a rollout, tools/render_gif.py renders it as a GIF
for t in tests/test_*.py; do "$PY_TRAIN" $t || break; done     # all tests, about 3 minutes, without a GPU
```

The times in `eval.jsonl` count from the start of the program. To measure them from outside as we did, until each policy is on the disk, start the training with:

```bash
"$PY_TRAIN" tools/time_xsoma.py runs/timed --form v5 --seed 0 --minutes 0.93 --ckpt_minutes 0 --eval_n 0
python -m xsoma.evaluate runs/timed
```

## Changes to other packages

XSoma changes other libraries in two places while the program runs. The files of these libraries stay as they are:

- On H100, H200 and RTX Blackwell GPUs, `train.py` preloads a small library (`native/xmdev.cpp`) that tells XLA the memory clock and the bus width of an L40S, so that XLA picks other GPU kernels. `XSOMA_XLA_DESC=none` turns this off.
- XSoma replaces the JAX function that puts the hardware into the name of a stored program, so that machines with the same GPU can share compiled programs. `XSOMA_CROSS_NODE_CACHE=0` turns this off.

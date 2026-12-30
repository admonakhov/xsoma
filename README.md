# XSoma: Learning Humanoid Locomotion in Seconds

This repository provides the implementation of XSoma for the paper:

[XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf)\
Nico Bohlinger, Jan Peters

[Paper](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf) / [XMimic](https://github.com/nico-bohlinger/xmimic) / [Everything we tried](TRIED.md)

<img src="figures/xsoma.gif" width="100%" alt="XSoma walking over rough terrain with the Unitree G1">

## Overview

XSoma trains a locomotion policy for the Unitree G1 on the rough-terrain task of [Holosoma](https://github.com/amazon-far/holosoma). It reaches the target performance in 4.2 seconds on one H100, compared to 54 seconds for ∇PO and 12.6 minutes for FastSAC, and the complete training takes 58 seconds. The policy is optimized with analytic gradients through imagined rollouts in a learned world model, and the complete training loop is compiled with JAX and custom GPU kernels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/learning_curves_dark.png">
  <img alt="Velocity tracking, episodes without a fall and return over the training time" src="figures/learning_curves.png">
</picture>

[TRIED.md](TRIED.md) lists every experiment since the first version, including the ones that did not work. You can also give it to your coding agent.

## Getting Started

You need Linux with `g++` and `curl`, an NVIDIA GPU with driver 580 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nico-bohlinger/xsoma.git
cd xsoma
uv venv --seed --python 3.11 .venv
source .venv/bin/activate
pip install -r requirements.txt
source tools/fast_env.sh
```

Train with one or four GPUs:

```bash
bash run_best.sh v5 runs/walk 0 0.93
bash run_best.sh v5x4 runs/walk4 0 0.45
```

Here, the arguments are the preset, a new folder for the run, the seed, and the training time in minutes. The policies are evaluated automatically after the training. The first run compiles for a few minutes, every run after it starts fast.

Policies are saved to `runs/walk/ckpt/`, and we recommend the one from the end of the training. To evaluate them again, for example on the full terrain height, run:

```bash
python -m xsoma.evaluate runs/walk --scale 1.0
```

All presets, the evaluation and further options are in [docs/details.md](docs/details.md).

## Unitree R1

XSoma also supports velocity tracking for the 24-joint R1 and the 14-joint R1 with locked arms. With the Python environment above active:

```bash
bash run_best.sh r1 runs/r1_walk 0 15
bash run_best.sh r1_14dof runs/r1_14dof_flat 0 15 --terrain plane
```

Both presets use MuJoCo Warp for training and evaluation. They start with 512 parallel environments (adjust with `--num_envs`), and default to XSoma's mixed terrain. R1 training does not require `tools/fast_env.sh`. Each run records the robot and terrain in `config.json`, which `python -m xsoma.evaluate <run>` reads automatically. For a checkpoint copied out of its run directory, pass `--robot r1` or `--robot r1_14dof` and `--terrain plane` if applicable.

[The R1 configuration](xsoma/r1.py) uses the poses, PD gains, per-joint action scales, foot collision geometry, and 70° fall criterion from `unitree_rl_mjlab`. It uses XSoma's gait observations, mixed terrain, reward and world-model training. This means the observations and rewards differ from those of mjlab's PPO task. The [R1 MJCF files](assets) include the geometry needed for training.

To discourage sideways torso rocking in both standing and walking, start a new R1 run with:

```bash
bash run_best.sh r1 runs/r1_torso_stable 0 15 \
  --torso_roll_cost 6.0 --torso_roll_rate_cost 0.4
```

These optional costs penalize squared lateral tilt and roll rate of the torso, including the motion of the waist-roll joint. They work with both R1 variants and appear as `rew_torso_roll` and `rew_torso_roll_rate` in the training and evaluation logs. Evaluation uses the saved weights unless explicitly overridden.

## Export for ROS 2 deployment

With the XSoma Python environment active:

```bash
pip install onnx pyyaml
python tools/export_onnx.py runs/walk runs/walk_ros2
```

The exporter takes the latest numbered checkpoint in `runs/walk/ckpt/`. You can also pass a specific
`.npz` file. It exports the averaged policy (`avg`) by default. Pass `--which live` to export the live weights.
Export does not need a GPU.

The output contains `exported/policy.onnx` and `params/deploy.yaml`. Set `policy_dir` in the
`RLBase` state of `policy_deployment_ros2` to the absolute path of `runs/walk_ros2`.
The ONNX input `obs` takes the 98 values produced by the ROS observation terms in `deploy.yaml`.
The graph turns them into the 100 XSoma observations, using a one-second gait period from the YAML
and holding both feet at the standing phase when the velocity command is near zero.
The output is the 29 raw actions. The ROS node applies the joint position scale, offset and clip from the YAML.

For the 24-joint R1 deploy, use `python tools/export_onnx.py runs/r1_walk runs/r1_walk_ros2 --robot r1`.
The R1 bundle has an 83-value ROS input and 24 actions, and records the sparse R1 motor IDs and effort limits.
Pass the output directory as `velocity_policy_dir` to `policy_deployment_ros2-r1`.

## Citation

```bibtex
@article{bohlinger2026xmimic,
  title={XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author={Bohlinger, Nico and Peters, Jan},
  journal={arXiv preprint arXiv:2611.20452},
  year={2026}
}
```

## License

This code is released under the MIT license and builds on several other projects, see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

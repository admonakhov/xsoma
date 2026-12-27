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

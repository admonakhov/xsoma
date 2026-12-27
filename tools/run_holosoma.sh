#!/bin/bash
# Train a baseline with Holosoma, in Holosoma's own environment (https://github.com/amazon-far/holosoma, commit efd7676, set up for MuJoCo Warp):
#   HOLOSOMA=path/to/holosoma bash tools/run_holosoma.sh RUN_DIR MINUTES g1-29dof-fast-sac|g1-29dof [Holosoma's options, e.g. --training.seed=1]
# The policies go to RUN_DIR/hs, the time of the start to RUN_DIR/t_start. Then convert them, still in Holosoma's environment:
#   python tools/holosoma_ckpt.py RUN_DIR/hs/*/*/model_*.pt
# and evaluate them in XSoma's:
#   python -m xsoma.evaluate RUN_DIR
set -uo pipefail
RUN=$1; MIN=$2; PRESET=$3; shift 3
: "${HOLOSOMA:?set HOLOSOMA to the path of the Holosoma checkout}"
mkdir -p "$RUN"
date +%s.%N > "$RUN/t_start"
WANDB_MODE=disabled timeout -k 60 "${MIN}m" python -u "$HOLOSOMA/src/holosoma/holosoma/train_agent.py" "exp:$PRESET" simulator:mjwarp \
  logger:disabled --logger.base-dir="$RUN/hs" --training.num-envs=4096 --terrain.terrain-term.scale-factor=0.5 "$@" > "$RUN/stdout.log" 2>&1
echo $? > "$RUN/exit"

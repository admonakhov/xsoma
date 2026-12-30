#!/bin/bash
# Train a preset and evaluate all saved policies:
#   bash run_best.sh PRESET FOLDER [SEED] [MINUTES] [options of train.py]
#
#   PRESET   v5 | v5x4 | r1 | r1_14dof | best1 | best2 | best3 | best4 | best4r | fullret1 | fullret4 | sim2real1 | sim2real4 (see FORMS in train.py)
#   MINUTES  length of the training. Default: .93 for v5, .45 for v5x4 and 15 for all others
# A training of less than two minutes with v5 or v5x4 saves a policy every 3 seconds and at the end, so that the evaluation takes about 5
# minutes. `--ckpt_minutes 0` after MINUTES saves a policy every 10 iterations. A longer training saves a policy every 15 seconds.
# NablaEngine training needs `. tools/fast_env.sh`. The evaluation runs in the environment of `python`. A preset for N GPUs takes the first N of
# CUDA_VISIBLE_DEVICES (default 0,1,2,3).
set -u
PRESET=${1:?preset}; LOG=${2:?folder}; SEED=${3:-0}; PY=${PY_TRAIN:-python}
case "$PRESET" in
  v5|r1|r1_14dof|best1|fullret1|sim2real1) N=1 ;;
  best2) N=2 ;;
  best3) N=3 ;;
  v5x4|best4|best4r|fullret4|sim2real4) N=4 ;;
  *) echo "run_best.sh: unknown preset $PRESET (v5, v5x4, r1, r1_14dof, best1, best2, best3, best4, best4r, fullret1, fullret4, sim2real1, sim2real4)"; exit 2 ;;
esac
case "$PRESET" in v5) MIN=${4:-0.93} ;; v5x4) MIN=${4:-0.45} ;; *) MIN=${4:-15} ;; esac
for a in "${@:5}"; do case "$a" in --form|--form=*|--log_dir|--log_dir=*|--seed|--seed=*|--minutes|--minutes=*|--eval_n|--eval_n=*)
  echo "run_best.sh: $a comes from PRESET FOLDER SEED MINUTES, and the evaluation runs once at the end"; exit 2 ;; esac; done
GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
[ "$(echo "$GPUS" | awk -F, '{ print NF }')" -ge "$N" ] || { echo "run_best.sh: $PRESET needs $N GPUs, CUDA_VISIBLE_DEVICES is $GPUS"; exit 2; }
case "$LOG" in /*) ;; *) LOG="$PWD/$LOG" ;; esac
[ -e "$LOG" ] && { echo "run_best.sh: $LOG exists already, please give a new folder"; exit 2; }
cd "$(dirname "$0")" || exit 9
[ -f native/bin/libxtk.so ] && [ -f native/bin/libxsdev.so ] || bash native/build_xtk.sh "$("$PY" -c 'import sys; print(sys.prefix)')" || { echo "run_best.sh: native/build_xtk.sh failed"; exit 3; }
export CUDA_VISIBLE_DEVICES=$(echo "$GPUS" | cut -d, -f1-"$N")
SAVE="--ckpt_minutes 0.25"
if [ "$(awk -v m="$MIN" 'BEGIN { print (m < 2) }')" = 1 ]; then
  case "$PRESET" in
    v5|v5x4|r1|r1_14dof) SAVE="--ckpt_minutes 0.05" ;;
    best1|fullret1|sim2real1) SAVE="--ckpt_minutes 0 --log_every 25" ;;
    *) SAVE="--ckpt_minutes 0" ;;
  esac
fi
"$PY" train.py --form "$PRESET" --seed "$SEED" --minutes "$MIN" $SAVE --eval_n 0 --log_dir "$LOG" "${@:5}" || exit $?
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
python -m xsoma.evaluate "$LOG"

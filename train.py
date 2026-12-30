"""Train XSoma on a Unitree velocity-tracking task.

    python train.py --log_dir runs/walk                # preset v5 on one GPU, about one minute, then all saved policies are evaluated
    python train.py --form v5x4 --log_dir runs/walk4   # the same recipe on four GPUs, about half a minute

FORMS below are the presets. Every option of Config in xsoma/train.py is a flag (--name value) and overrides the preset. The policies,
log.jsonl, config.json and eval.jsonl go to --log_dir.
"""

import gc
import os
import sys

from xsoma import ahead, early  # neither of them imports JAX, which must start with the settings below

# The options of v5 are the defaults of Config. All other presets list what is different.
_OLD = ("--minutes 15 --critic 0 --bellman_gamma 0 --pi_white 0 --pi_muon_in 0 --late= --start_push 0 --pi_lr 0.0115 --lib_start 1")
_ONE = _OLD + " --horizon 38 --imag_unroll 38 --pi_batch 768 --track_dense 0.5 --log_every 50 --prime 20"
_MULTI = (_OLD + " --horizon 40 --imag_unroll 40 --pi_sym_until 0 --pi_decay_at 350 --pi_decay_len 700 --pi_ema 0.88 --pi_ema_warm 6 --pi_ema_ramp 1200"
          " --wm_only_iters 7 --wm_batches 3 --wm_batch 2048 --wm_lr_end 0.2 --wm_decay_at 100 --wm_decay_len 240 --wm_gate 4 --wm_huber 3"
          " --log_every 25 --warm_learn 1")  # fmt: skip
_AWL = _MULTI + " --layout AWL --pi_updates 2 --pi_ahead 1 --pi_mom 0.7 --pi_gam 1.02 --wm_lr 0.008 --track_dense 0.6 --prime 20"
_FOUR = _AWL + " --learners 2 --pi_mean 1 --awl_rounds 2 --pi_batch 256 --warmup_steps 20"
_BEST = " --push_stagger 0 --pi_term_credit 0 --close_feet_bw 0.02"
_FEET = " --close_feet_st 1 --close_feet_st_start 0.025"
_REAL = " --sim2real 1 --close_feet_st 0.25 --s0_pert_imu 1 --cot_clip 3 --term_pen 2"
FORMS = {
    "v5": "",
    "v5x4": "--minutes 0.45 --layout AWL --learners 2 --pi_mean 1 --one_update 1 --first_calls parc",  # two learners with 912 rollouts each
    "r1": "--robot r1 --physics mjwarp --num_envs 512 --eval_n 512 --minutes 15",
    "r1_14dof": "--robot r1_14dof --physics mjwarp --num_envs 512 --eval_n 512 --minutes 15",
    # from version 4
    "best1": _ONE + _BEST,
    "best2": _MULTI + " --layout AL --pi_batch 512 --track_dense 0.5" + _BEST,
    "best3": _AWL + " --learners 1 --pi_batch 512" + _BEST,
    "best4": _FOUR + _BEST,
    "best4r": _FOUR + _BEST + " --warmup_steps 32 --lib_start 0 --prime 0 --warm_learn 0 --first_calls parc",
    "fullret1": _ONE + _FEET,
    "fullret4": _FOUR + _FEET,
    "sim2real1": _ONE + _REAL,
    "sim2real4": _FOUR + _REAL,
}


def form(argv):
    """(name, arguments): the flags of the preset --form NAME (v5 without it) in front of the other arguments."""
    name, rest, given = "v5", [], iter(argv)
    for a in given:
        if a == "--form" or a.startswith("--form="):
            name = a.partition("=")[2] or next(given)
        else:
            rest.append(a)
    if name not in FORMS:
        sys.exit(f"train.py: unknown preset {name} ({', '.join(FORMS)})")
    if os.environ.get("XSOMA_CUATTR_ON") != "1":  # gpu_description() starts Python a second time
        print(f"preset {name} {FORMS[name]}", flush=True)
    return name, FORMS[name].split() + rest


def option(argv, name, default):
    """The value of --name in argv. The last one counts, as in argparse."""
    values = [a.partition("=")[2] if "=" in a else b for a, b in zip(argv, [*argv[1:], ""]) if a.split("=")[0] == f"--{name}"]
    return (values or [default])[-1]


def gpu_description():
    """Start Python again with native/xmdev.cpp preloaded, which tells XLA another memory clock and bus width than the GPU's. XLA then builds
    other kernels, which are faster on Hopper and Blackwell. XSOMA_XLA_DESC: auto, none, or CUDA's numbers of the attributes with their values."""
    choice = os.environ.setdefault("XSOMA_XLA_DESC", "auto")
    if choice == "auto":
        cc = early.gpu()[0]
        choice = "36=9001000,37=384" if cc == (9, 0) or cc[0] >= 12 else "none"  # those of an L40S
    if choice in ("", "none", "0") or os.environ.get("XSOMA_CUATTR_ON") == "1":
        return
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "bin", "libxsdev.so")
    if not os.path.exists(lib):
        print(f"{lib} is missing (bash native/build_xtk.sh), XLA sees the GPU as it is", flush=True)
        return
    attrs = dict(kv.split("=") for kv in choice.split(","))
    env = {**os.environ, "LD_PRELOAD": f"{lib} {os.environ.get('LD_PRELOAD', '')}".strip(), "XSOMA_CUATTR_ON": "1", **{f"XSOMA_CUATTR_{k}": v for k, v in attrs.items()}}
    env["XSOMA_XLA_DESC_TAG"] = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    sys.stdout.flush()
    os.execve(sys.executable, list(sys.orig_argv), env)


def settings(name):
    """The environment variables of JAX and XLA, unless they are set already."""
    gpu_description()

    def xla(flag, value):
        if flag not in os.environ.get("XLA_FLAGS", ""):
            os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} --{flag}={value}".strip()

    if name.startswith("v5"):
        if os.environ.setdefault("XSOMA_CONCURRENT", "1") == "1":  # kernels that don't need each other's results run side by side
            xla("xla_gpu_command_buffer_scheduling_mode", "CONCURRENT")
        xla("xla_disable_hlo_passes", "triton-softmax-rewriter")  # the programs load about half a second faster without these kernels
    if os.environ.setdefault("XSOMA_LLVM_PAR", "0") != "1":  # two programs compile side by side, each on one thread
        xla("xla_gpu_enable_llvm_module_compilation_parallelism", "false")
    # stored programs, in one folder per type of GPU
    cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "xsoma")
    tag = "_".join(filter(None, [os.environ.setdefault("XSOMA_GPU_ARCH_TAG", early.gpu()[1]), os.environ.get("XSOMA_XLA_DESC_TAG")]))
    os.environ.setdefault("XSOMA_AOT_CACHE", "1")
    os.environ.setdefault("XSOMA_AOT_CACHE_DIR", os.path.join(cache, f"aot_{tag}"))
    os.environ.setdefault("XLA_AUTOTUNE_CACHE_DIR", os.path.join(cache, f"autotune_{tag}"))
    os.makedirs(os.environ["XLA_AUTOTUNE_CACHE_DIR"], exist_ok=True)
    xla("xla_gpu_per_fusion_autotune_cache_dir", os.environ["XLA_AUTOTUNE_CACHE_DIR"])
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")  # as JAX does it, but before the quick start loads jaxlib


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # NumPy's threads and XLA's block each other during the start
    name, sys.argv[1:] = form(sys.argv[1:])
    settings(name)
    layout = option(sys.argv, "layout", "1GPU")
    if layout == "1GPU":
        early.xla_flags(option(sys.argv, "xla_flags", "auto"))
        if ahead.find(sys.argv[1:]):  # an earlier run with the same code and options has stored everything
            early.modules()  # threads read the files of the imports,
            early.start_gpus(1)  # start CUDA
            early.memory()
            ahead.start()  # and load the stored programs
    elif layout == "AWL":
        early.modules()
        early.start_gpus(2 + int(option(sys.argv, "learners", "0")))
        early.memory()
    gc.disable()  # until the training starts
    from xsoma.train import main

    main()

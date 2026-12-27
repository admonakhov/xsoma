"""Seconds from the launch of train.py until each policy is on disk.

    python tools/time_xsoma.py LOG_DIR --form v5 --seed 0 --ckpt_minutes 0 --eval_n 0

The first argument is a new or empty folder, the rest goes to train.py. LOG_DIR/clock.jsonl gets one line for the start, one per saved policy
(file, iteration, elapsed_s, sha256) and one for the end. The time includes everything: the start of Python, the imports, loading the compiled
programs and the training. Evaluate the policies afterwards (python -m xsoma.evaluate LOG_DIR).
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def record(path, t0):
    """train.py renames a policy to its final name once it is complete. The clock is read after the file and the folder are on the disk."""
    with path.open("rb") as f:
        os.fsync(f.fileno())
        folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
        seconds = (time.monotonic_ns() - t0) * 1e-9
        digest = hashlib.sha256(f.read()).hexdigest()
    return {"file": path.name, "elapsed_s": seconds, "sha256": digest}


def measure(command, out, poll_s=0.02):
    """Looks for new policies every poll_s seconds. This and the checksums can only make the times longer."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Expected an empty folder: {out}")
    rows, seen = [], set()
    with (out / "clock.jsonl").open("x") as log:

        def append(**row):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)

        t0 = time.monotonic_ns()
        with subprocess.Popen(command, cwd=ROOT) as proc:
            append(event="launch", command=command, poll_s=poll_s)
            while True:
                status = proc.poll()  # before listing, so that a last rename just before the exit is not missed
                for p in sorted(x for x in (out / "ckpt").glob("[0-9]*.npz") if x.name not in seen and ".tmp" not in x.name):
                    seen.add(p.name)
                    rows.append(record(p, t0))
                if status is not None:
                    break
                time.sleep(poll_s)
        end = (time.monotonic_ns() - t0) * 1e-9
        for row in rows:  # the iteration stands in the policy's .json, which is written after the policy
            append(event="checkpoint", iteration=json.loads((out / "ckpt" / row["file"]).with_suffix(".json").read_text())["it"], **row)
        append(event="exit", elapsed_s=end, returncode=status, checkpoints=len(rows))
    if not status and not rows:
        raise RuntimeError("The training ended without a saved policy")
    return status


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0].startswith("-") or any(a.partition("=")[0] == "--log_dir" for a in args[1:]):
        sys.exit(__doc__)
    folder = Path(args[0]).resolve()
    sys.exit(measure([sys.executable, "-u", str(ROOT / "train.py"), *args[1:], "--log_dir", str(folder)], folder))

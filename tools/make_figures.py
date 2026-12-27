"""The figure of the README and the numbers of docs/details.md, from the evaluations in results/.

    python tools/make_figures.py        # figures/learning_curves.png and its dark version, the numbers on the screen

results/METHOD/SEED/eval.jsonl has one line per saved policy, written by xsoma/evaluate.py. wall_s is the time from the start of the program until
the policy was saved. A run reaches the target when three consecutive policies reach it, and the time is that of the first of them.
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
END = 900  # s
METHODS = {  # folder: (name, color, color on a dark background)
    "ppo": ("PPO", "#8e8e93", "#8e8e93"),
    "fast_sac": ("FastSAC", "#f54d3d", "#f54d3d"),
    "nablapo": ("∇PO", "#f9a11b", "#f9a11b"),
    "xsoma_v5_4gpu": ("XSoma, 4 GPUs", "#10224f", "#8fa6e0"),
    "xsoma_v5": ("XSoma, 1 GPU", "#0db3c1", "#0db3c1"),
}
PANELS = (("rew_tracking_lin_vel", "Velocity tracking", (0, 1.6)), ("no_fall", "Episodes without a fall (%)", (0, 102)), ("return", "Return", (0, 320)))
THEMES = {"light": dict(surface="#ffffff", ink="#1d1d1f", axis="#c7c7cc", grid="#ececf0"), "dark": dict(surface="#0d1117", ink="#e6edf3", axis="#484f58", grid="#21262d")}


def runs(method):
    """The evaluated policies of every seed, in the order of their time."""
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results", method, "*", "eval.jsonl"))):
        with open(path) as f:
            rows = sorted(map(json.loads, f), key=lambda r: r["wall_s"])
        for r in rows:
            r["return"], r["no_fall"] = 20 * sum(v for k, v in r.items() if k.startswith("rew_")), 100 * r["success"]
        out.append(rows)
    return out


def target_time(rows):
    """Seconds until the first of three consecutive policies that reach the target. NaN if there are none."""
    ok = [r["rew_tracking_lin_vel"] >= 0.95 and r["rew_tracking_ang_vel"] >= 0.8 for r in rows]
    return next((rows[i]["wall_s"] for i in range(len(rows) - 2) if all(ok[i : i + 3])), np.nan)


def numbers(data):
    pm = lambda x: f"{np.mean(x):.2f} ± {np.std(x, ddof=1) / len(x) ** 0.5:.2f}" if len(x) > 1 else f"{x[0]:.2f}"  # noqa: E731
    for method, all_runs in data.items():
        print(f"{METHODS[method][0]}, {len(all_runs)} seeds: target after {pm([target_time(r) for r in all_runs])} s")
        for limit in (60, END):
            last = [[r for r in rows if r["wall_s"] <= limit][-1] for rows in all_runs if rows[0]["wall_s"] <= limit]
            if last:
                print(f"  last policy before {limit} s, after {pm([r['wall_s'] for r in last])} s: return {pm([r['return'] for r in last])}, falls {pm([100 - r['no_fall'] for r in last])} %, "
                      f"velocity error {pm([r['err_v'] for r in last])} m/s, yaw velocity error {pm([r['err_w'] for r in last])} rad/s")  # fmt: skip


def figure(data, theme):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), facecolor=t["surface"])
    for ax, (key, title, ylim) in zip(axes, PANELS):
        for method, all_runs in data.items():
            all_runs = [r for r in all_runs if r[-1]["wall_s"] >= END]  # every curve goes to the end of the axis
            if not all_runs:
                continue
            x = np.linspace(max(r[0]["wall_s"] for r in all_runs), END, 4000)
            y = np.array([np.interp(x, [r["wall_s"] for r in rows], [r[key] for r in rows]) for rows in all_runs])
            color = METHODS[method][1 + (theme == "dark")]
            ax.fill_between(x / 60, y.min(0), y.max(0), color=color, alpha=0.18, lw=0)
            ax.plot(x / 60, y.mean(0), color=color, lw=2.2, label=METHODS[method][0], solid_capstyle="round")
        if key == "rew_tracking_lin_vel":
            ax.axhline(0.95, color=t["ink"], alpha=0.5, lw=1.0, zorder=1)
            ax.text(14.9, 0.92, "target", ha="right", va="top", color=t["ink"], alpha=0.7, fontsize=9.5)
        ax.set(xlim=(0, END / 60), ylim=ylim, xticks=(0, 5, 10, 15), facecolor=t["surface"])
        ax.set_title(title, loc="left", color=t["ink"], fontsize=11.5)
        ax.set_xlabel("Training time (min)", color=t["ink"])
        ax.tick_params(colors=t["ink"], length=0)
        ax.grid(axis="y", color=t["grid"])
        ax.set_axisbelow(True)
        for side, spine in ax.spines.items():
            spine.set_visible(side in ("left", "bottom"))
            spine.set_color(t["axis"])
    handles, labels = axes[0].get_legend_handles_labels()
    if METHODS["xsoma_v5_4gpu"][0] not in labels:  # only one curve of XSoma
        labels = [name.split(",")[0] for name in labels]
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=5, frameon=False, labelcolor=t["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2.5)
    path = os.path.join(ROOT, "figures", f"learning_curves{'_dark' if theme == 'dark' else ''}.png")
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    data = {m: r for m in METHODS if (r := runs(m))}
    if not data:
        sys.exit("results/ has no evaluations")
    numbers(data)
    for theme in THEMES:
        figure(data, theme)

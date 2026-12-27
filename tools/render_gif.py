"""Render a rollout of a policy as a GIF.

    bash tools/download_meshes.sh                                      # the visual meshes of the G1, once
    python tools/rollout.py ckpt=POLICY.npz plan=tour ramp=0.8         # on a machine with a GPU, writes rollout.npz
    python tools/render_gif.py rollout.npz --env 12 --out walk.gif     # needs OpenGL
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform == "linux" and not os.environ.get("DISPLAY") else "glfw")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xsoma import scene, terrain  # noqa: E402


def model(rec, width, height):
    """The training scene (the rollout's terrain, the G1 with its visual meshes) restyled: a white sky the terrain fades into,
    light gray ground whose relief shows in a key light's shading, and soft shadows. width and height bound the image size."""
    tr = terrain.generate(terrain.TerrainCfg.scaled(float(rec["scale"]), int(rec["seed"]) if "seed" in rec.files else 42))
    if not os.path.isdir(os.path.join(ROOT, "assets", "meshes")) and not os.environ.get("XSOMA_G1_XML"):
        sys.exit("the G1 meshes are missing: run bash tools/download_meshes.sh")
    spec = scene.spec(terrain=tr, visual=True)
    v = spec.visual
    v.global_.offwidth, v.global_.offheight = width, height
    v.quality.shadowsize, v.quality.offsamples = 8192, 8
    v.headlight.ambient, v.headlight.diffuse, v.headlight.specular = [0.22] * 3, [0.10] * 3, [0.02] * 3
    v.map.fogstart, v.map.fogend, v.map.shadowclip, v.map.shadowscale = 4.0, 12.0, 3.0, 0.8
    v.rgba.fog = [1.0, 1.0, 1.0, 1.0]
    spec.stat.extent = 2.0  # MuJoCo scales the clipping planes with the scene's extent, which the terrain makes 100+ m
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1],
                     rgb2=[1, 1, 1], width=64, height=64)  # fmt: skip
    for name, d, diffuse, shadow in (("key", [-0.45, 0.6, -0.9], 0.80, True), ("fill", [0.5, -0.4, -1.0], 0.20, False)):
        light = spec.worldbody.add_light(name=name, pos=[0, 0, 6], dir=d, castshadow=shadow, diffuse=[diffuse] * 3, specular=[0.08 if shadow else 0.0] * 3)
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    for g in spec.geoms:
        if g.name.startswith("floor"):
            g.rgba = [0.78, 0.79, 0.80, 1.0]
    return spec.compile()


def robot_frames(rec, env, start, seconds, fps, width, height):
    """The images at fps frames per second, interpolated from the 50 Hz recording; the camera follows the pelvis."""
    m = model(rec, width, height)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height, width)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
    cam = mujoco.MjvCamera()
    qpos = rec["qpos"][:, env].astype(np.float64)
    T = len(qpos)
    k = 40  # smoothed camera target: moving average of the pelvis over +-0.8 s
    xyz = np.pad(qpos[:, :3], ((k, k), (0, 0)), mode="edge")
    look = np.stack([np.convolve(xyz[:, j], np.ones(2 * k + 1) / (2 * k + 1), mode="valid") for j in range(3)], 1)
    out = []
    for i in range(int(round(seconds * fps))):
        s = min((start + i / fps) / float(rec["dt"]), T - 1.001)
        i0, w = int(s), s - int(s)
        q = (1 - w) * qpos[i0] + w * qpos[i0 + 1]
        q0, q1 = qpos[i0, 3:7], qpos[i0 + 1, 3:7] * (1 if np.dot(qpos[i0, 3:7], qpos[i0 + 1, 3:7]) >= 0 else -1)
        q[3:7] = ((1 - w) * q0 + w * q1) / np.linalg.norm((1 - w) * q0 + w * q1)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        cam.azimuth, cam.elevation, cam.distance = 140 + 2.0 * i / fps, -16, 3.4
        cam.lookat[:] = [look[i0, 0], look[i0, 1], look[i0, 2] - 0.3]
        renderer.update_scene(d, camera=cam)
        out.append(Image.fromarray(renderer.render()))
    return out


def main():
    ap = argparse.ArgumentParser(description="Render a rollout of a policy as a GIF.")
    ap.add_argument("rollout", help="the file of tools/rollout.py")
    ap.add_argument("--out", default="walk.gif")
    ap.add_argument("--env", type=int, default=0, help="which of the recorded robots")
    ap.add_argument("--start", type=float, default=0.5, help="start in the recording (s)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=405)
    ap.add_argument("--colors", type=int, default=96)
    args = ap.parse_args()
    # rendered at twice the size, then scaled down
    frames = robot_frames(np.load(args.rollout), args.env, args.start, args.seconds, args.fps, 2 * args.width, 2 * args.height)
    frames = [f.resize((args.width, args.height), Image.Resampling.LANCZOS) for f in frames]
    sample = Image.new("RGB", (args.width, args.height * 4))  # one palette for all images, so that the colors don't flicker
    for j, f in enumerate(frames[:: max(1, len(frames) // 4)][:4]):
        sample.paste(f, (0, args.height * j))
    pal = sample.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 / args.fps), loop=0, optimize=True)
    print(f"{len(frames)} images of {args.width}x{args.height} -> {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

"""Export an XSoma checkpoint as an RLBase policy for policy_deployment_ros2."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import yaml
from ml_dtypes import bfloat16
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xsoma import nets, task


DEPLOY_ROBOTS = ("g1", "r1")
# R1 HG motor slots in MJCF joint order. The neck and unused slots are excluded.
R1_MOTORS = (*range(14), *range(15, 20), *range(22, 27))


def ros_observations(joints):
    # Insertion order defines the ROS input. The graph assembles the actor layout from it.
    return (
        ("last_action", joints, 1.0, {}),
        ("base_ang_vel", 3, task.ANG_VEL_SCALE, {}),
        ("velocity_commands", 3, 1.0, {"command_name": "base_velocity"}),
        ("gait_phase", 2, 1.0, {"period": 1.0}),
        ("joint_pos_rel", joints, 1.0, {}),
        ("joint_vel_rel", joints, task.DOF_VEL_SCALE, {}),
        ("projected_gravity", 3, 1.0, {}),
    )


def load_layers(checkpoint: Path, which: str, robot=task.G1):
    with np.load(checkpoint, allow_pickle=False) as data:
        layers = {}
        for key in data.files:
            if key.startswith(f"{which}/"):
                _, index, param = key.split("/")
                layers.setdefault(int(index), {})[param] = np.asarray(data[key], dtype=np.float32)

    if not layers or sorted(layers) != list(range(len(layers))):
        raise ValueError(f"{checkpoint} does not contain a complete XSoma '{which}' policy")
    result = list(layers[i] for i in range(len(layers)))
    in_dim = robot.actor_dim
    for i, layer in enumerate(result):
        weight, bias = layer.get("w"), layer.get("b")
        last = i == len(result) - 1
        expected = {"w", "b"} | ({"rms_g"} if "rms_g" in layer and not last else set())
        if layer.keys() != expected or weight.ndim != 2 or weight.shape[0] != in_dim or weight.shape[1] == 0:
            raise ValueError(f"Invalid weights in '{which}' layer {i}")
        in_dim = weight.shape[1]
        if bias.shape != (in_dim,) or ("rms_g" in layer and layer["rms_g"].shape != bias.shape):
            raise ValueError(f"Invalid bias or RMSNorm gain in '{which}' layer {i}")
        if not all(np.isfinite(value).all() for value in layer.values()):
            raise ValueError(f"Non-finite parameters in '{which}' layer {i}")
    if in_dim != robot.joints:
        raise ValueError(f"Expected {robot.joints} output joints, got {in_dim}")
    return result


def deploy_config(robot_name="g1"):
    robot = task.robot_cfg(robot_name)
    motors = list(R1_MOTORS if robot_name == "r1" else range(robot.joints))
    stiffness, damping = (np.zeros(max(motors) + 1, dtype=np.float32) for _ in range(2))
    stiffness[motors], damping[motors] = robot.kp, robot.kd
    pose = robot.default_q.tolist()
    scale = np.broadcast_to(np.asarray(robot.action_scale, dtype=np.float32), (robot.joints,)).tolist()
    limits = [[q - s * task.ACTION_CLIP, q + s * task.ACTION_CLIP] for q, s in zip(pose, scale)]
    cmd_min = np.broadcast_to(robot.command_min, (3,)).tolist()
    cmd_max = np.broadcast_to(robot.command_max, (3,)).tolist()
    r1 = {"robot_id": "r1", "effort_limits": robot.effort.tolist()} if robot_name == "r1" else {}
    return {
        **r1,
        "joint_ids_map": motors,
        "joint_names": [f"{name}_joint" for name in robot.dof],
        "step_dt": task.DT,
        "stiffness": stiffness.tolist(),
        "damping": damping.tolist(),
        "default_joint_pos": pose,
        "commands": {"base_velocity": {"ranges": {
            name: [lo, hi] for name, lo, hi in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), cmd_min, cmd_max)
        }}},
        "actions": {"JointPositionAction": {
            # ROS clips the target after applying scale and offset.
            "clip": limits,
            "joint_names": [".*"],
            "scale": scale,
            "offset": pose.copy(),
            "joint_ids": None,
        }},
        "observations": {
            name: {"params": params, "clip": None, "scale": [scale] * width, "history_length": 1}
            for name, width, scale, params in ros_observations(robot.joints)
        },
    }


def make_model(layers, robot=task.G1):
    nodes, initializers = [], []

    def constant(value, dtype=np.float32):
        name = f"constant_{len(initializers)}"
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(kind, *inputs, output=None, **attrs):
        output = output or f"value_{len(nodes)}"
        nodes.append(helper.make_node(kind, inputs, [output], **attrs))
        return output

    def columns(source, *indices):
        return op("Gather", source, constant(indices, np.int64), axis=1)

    terms, width = {}, 0
    for name, size, _, _ in ros_observations(robot.joints):
        terms[name] = columns("obs", *range(width, width + size))
        width += size

    cmd = terms["velocity_commands"]
    xy, yaw = columns(cmd, 0, 1), columns(cmd, 2)
    norm = op("ReduceL2", xy, axes=[1], keepdims=1)
    threshold = constant(task.STAND_THRESHOLD)
    stand = op("And", op("Less", norm, threshold), op("Less", op("Abs", yaw), threshold))
    sin = columns(terms["gait_phase"], 0)
    cos = columns(terms["gait_phase"], 1)

    def foot_pair(left, stationary):
        pair = op("Concat", left, op("Neg", left), axis=1)
        return op("Where", stand, constant(stationary), pair)

    phase = np.float32(task.STAND_PHASE)
    actor_terms = {
        "actions": terms["last_action"],
        "base_ang_vel": terms["base_ang_vel"],
        "command_ang_vel": yaw,
        "command_lin_vel": xy,
        "cos_phase": foot_pair(cos, np.cos(phase)),
        "dof_pos": terms["joint_pos_rel"],
        "dof_vel": terms["joint_vel_rel"],
        "projected_gravity": terms["projected_gravity"],
        "sin_phase": foot_pair(sin, np.sin(phase)),
    }
    actor_obs = op("Concat", *(actor_terms[name] for name, _ in task.actor_layout(robot.joints)), axis=1)
    hidden = op("Clip", actor_obs, constant(-task.OBS_CLIP), constant(task.OBS_CLIP))

    for i, layer in enumerate(layers):
        # Match pi_apply's bf16 operands with an fp32 matmul supported by the CPU runtime.
        hidden = op("Cast", op("Cast", hidden, to=TensorProto.BFLOAT16), to=TensorProto.FLOAT)
        weight = constant(layer["w"].astype(bfloat16).astype(np.float32))
        product = op("MatMul", hidden, weight)
        if i == len(layers) - 1:
            op("Add", product, constant(layer["b"]), output="actions")
            break
        hidden = op("Add", product, constant(layer["b"]))
        if "rms_g" in layer:
            square_mean = op("ReduceMean", op("Mul", hidden, hidden), axes=[1], keepdims=1)
            rms = op("Sqrt", op("Add", square_mean, constant(nets.PI_RMS_EPS)))
            hidden = op("Mul", op("Mul", hidden, op("Reciprocal", rms)), constant(layer["rms_g"]))
        hidden = op("Elu", hidden)

    graph = helper.make_graph(
        nodes, "XSoma ROS2 policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, width])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, robot.joints])],
        initializer=initializers,
    )
    model = helper.make_model(graph, producer_name="xsoma", ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model, full_check=True)
    return model


def checkpoint_path(source: Path):
    if source.is_file() and source.suffix == ".npz":
        return source
    directory = source / "ckpt" if (source / "ckpt").is_dir() else source
    checkpoints = [p for p in directory.glob("*.npz") if p.stem.isdecimal() and p.is_file()]
    if not checkpoints:
        raise ValueError(f"Expected a .npz checkpoint or a directory with numbered checkpoints: {source}")
    return max(checkpoints, key=lambda p: int(p.stem))


def export_policy(checkpoint: Path, policy_dir: Path, which: str, robot_name=None):
    run = checkpoint.parent.parent if checkpoint.parent.name == "ckpt" else checkpoint.parent
    run_config = run / "config.json"
    trained_robot = json.loads(run_config.read_text()).get("robot") if run_config.is_file() else None
    if trained_robot and robot_name and trained_robot != robot_name:
        raise ValueError(f"Checkpoint used {trained_robot}, but --robot is {robot_name}")
    robot_name = robot_name or trained_robot or "g1"
    if robot_name not in DEPLOY_ROBOTS:
        raise ValueError(f"ROS 2 export is available for {', '.join(DEPLOY_ROBOTS)}; got {robot_name}")
    robot = task.robot_cfg(robot_name)
    model_path = policy_dir / "exported/policy.onnx"
    config_path = policy_dir / "params/deploy.yaml"
    for path in (model_path, config_path, policy_dir / "params/policy.onnx", policy_dir / "params/config.yaml",
                 policy_dir / "params/wbc_tracking_params.yaml"):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Use a different output directory; found {path}")

    model = make_model(load_layers(checkpoint, which, robot), robot)
    config = yaml.safe_dump(deploy_config(robot_name), sort_keys=False, default_flow_style=None)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    # Stage both files before publishing. Hard links fail if a concurrent export already wrote them.
    with tempfile.TemporaryDirectory(dir=policy_dir) as stage:
        staged_model = Path(stage) / "policy.onnx"
        staged_config = Path(stage) / "deploy.yaml"
        onnx.save_model(model, staged_model)
        staged_config.write_text(config, encoding="utf-8")
        os.link(staged_model, model_path)
        try:
            os.link(staged_config, config_path)
        except OSError:
            model_path.unlink()
            raise
    return model_path, config_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="XSoma .npz file or run directory (latest numbered checkpoint)")
    parser.add_argument("policy_dir", type=Path, help="Output directory used as the RLBase policy_dir")
    parser.add_argument("--which", choices=("avg", "live"), default="avg", help="Policy weights (default: avg)")
    parser.add_argument("--robot", choices=DEPLOY_ROBOTS, help="defaults to the robot of the training run, or g1 for a standalone checkpoint")
    args = parser.parse_args()
    try:
        checkpoint = checkpoint_path(args.checkpoint)
        model, config = export_policy(checkpoint, args.policy_dir, args.which, args.robot)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Exported {checkpoint} ({args.which})\n{model}\n{config}")


if __name__ == "__main__":
    main()

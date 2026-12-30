"""R1 robot parameters from unitree_rl_mjlab, adapted to the XSoma velocity task."""

import math

import numpy as np

from .task import DT, FEET, FOOT_POINTS, MASS_BODIES, RobotCfg

LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
WAIST = ("waist_roll", "waist_yaw")

# (Kp, Kd, torque limit in Nm), in the MJCF's joint order within each group.
LEG_CONTROL = ((100, 2, 60),) * 4 + ((40, 2, 50),) * 2
ARM_CONTROL = ((40, 2, 60),) * 2 + ((20, 1, 33),) * 3
WAIST_CONTROL = ((100, 2, 60),) * 2
LEG_HOME = (-0.1, 0.0, 0.0, 0.3, -0.2, 0.0)
LEG_WALK_STD = (0.5, 0.15, 0.15, 0.5, 0.15, 0.1)
ARM_WALK_STD = (0.15, 0.1, 0.1, 0.1, 0.1)
WAIST_WALK_STD = (0.1, 0.15)
PAYLOAD_COM = 3.0 * 0.55 / 7.3387


def _sides(names):
    return tuple(f"{side}_{name}" for side in ("left", "right") for name in names)


def _make_r1(locked_arms):
    joints = _sides(LEG) + WAIST
    pose = LEG_HOME * 2 + (0.0, 0.0)
    control = LEG_CONTROL * 2 + WAIST_CONTROL
    walk_std = LEG_WALK_STD * 2 + WAIST_WALK_STD
    if not locked_arms:
        joints += _sides(ARM)
        pose += (0.35, 0.18, 0.0, 0.87, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0)
        control += ARM_CONTROL * 2
        walk_std += ARM_WALK_STD * 2
    kp, kd, effort = np.array(control, dtype=np.float32).T
    colliders = ("pelvis", "torso_link") + _sides(("hip_roll_link", "hip_yaw_link", "knee_link", "shoulder_yaw_link", "elbow_link", "wrist_roll_link"))
    return RobotCfg(
        dof=joints, default_q=np.asarray(pose, np.float32), kp=kp, kd=kd, effort=effort,
        vmax=None, action_scale=0.25 * effort / kp,
        # XSoma uses a weighted quadratic rather than mjlab's speed-dependent pose reward.
        pose_weights=np.square(0.15 / np.asarray(walk_std, np.float32)),
        feet=FEET, foot_points=FOOT_POINTS, termination_bodies=colliders, mass_bodies=MASS_BODIES,
        spawn_height=0.76, spawn_xy=0.5, spawn_yaw=3.14, spawn_vel=0.0, spawn_q_scale=(1.0, 1.0),
        torso_com=(PAYLOAD_COM, PAYLOAD_COM, 0.0) if locked_arms else 0.05,
        stand_prob=0.05, command_min=np.asarray([-1.0, -1.0, -1.0], np.float32),
        command_max=np.asarray([2.0, 1.0, 1.0], np.float32), command_steps=round(5.5 / DT),
        min_upright=math.cos(math.radians(70)), sole_friction_range=(0.3, 1.6),
        push_interval=(5.0, 6.0), push_speed=0.5, torso_roll_joint="waist_roll",
    )


ROBOT_CFGS = {"r1": _make_r1(False), "r1_14dof": _make_r1(True)}

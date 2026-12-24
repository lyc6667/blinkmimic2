"""Export a trained BlinkMimic 2 Casbot Mini checkpoint to casbot_roboparty_deploy ONNX + YAML.

Produces:
  - <out_dir>/supermimic.onnx : float32 ONNX (obs_history[1,10,75], goal[1,570] -> actions[1,21]),
    with opset 18 and ir_version <= 8 (compatible with ARM64 libonnxruntime 1.19.0).
  - <out_dir>/supermimic.yaml : deployment metadata YAML matching casbot_roboparty_deploy's
    tools/prepare.py and src/inference/src/robot_interface.cpp, using the exact parameters of
    casbot_mini/casbot_mini_constants.py.

Usage:
  uv run python tools/export_deploy.py \
      --ckpt logs/casbot_mini_cartwheel_a305_delay1/policy/ckpt_002000.pt \
      --out_dir logs/casbot_mini_cartwheel_a305_delay1/deploy
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mujoco
import numpy as np
import onnx
import torch

import blinkmimic2.networks as networks
from blinkmimic2.casbot_mini import casbot_mini_constants as cm
from blinkmimic2.mdp import obs_dim
from blinkmimic2.networks import Policy, policy_kwargs
from blinkmimic2.robot import get_robot


class _DeployPolicyWrapper(torch.nn.Module):
    """Wraps Policy with fixed-signature (obs_history, goal) -> actions in float32."""

    def __init__(self, pi: Policy):
        super().__init__()
        self.pi = pi

    def forward(self, obs_history: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.pi(obs_history, goal)


def _write_deploy_yaml(out_path: Path, robot, a_: dict) -> None:
    up = cm._UPSTREAM
    m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    q_lo_map = {m.joint(j).name: float(m.jnt_range[j, 0]) for j in range(1, m.njnt)}
    q_hi_map = {m.joint(j).name: float(m.jnt_range[j, 1]) for j in range(1, m.njnt)}
    def_q = dict(zip(robot.joint_names, robot.default_joint_pos_list()))

    delay_steps = int(a_.get("action_delay", 0))
    ankle_kp = float(up.ANKLE_MOTOR_KP)
    ankle_kd = float(up.ANKLE_MOTOR_KD)
    ankle_p_kp = float(up.ANKLE_MOTOR_KP * up.ANKLE_PITCH_SCALE)
    ankle_p_kd = float(up.ANKLE_MOTOR_KD * up.ANKLE_PITCH_SCALE)
    ankle_r_kp = float(up.ANKLE_MOTOR_KP * up.ANKLE_ROLL_SCALE)
    ankle_r_kd = float(up.ANKLE_MOTOR_KD * up.ANKLE_ROLL_SCALE)

    lines = [
        "# ==============================================================================",
        "# Casbot Mini (LZ01_Lite_V3, 21 DoF) — BlinkMimic 2 Deployment Config",
        "# Auto-generated from casbot_mini/casbot_mini_constants.py (verbatim parameters)",
        "# ==============================================================================",
        f"# Parallel ankle: motor kp={ankle_kp}, kd={ankle_kd} -> "
        f"pitch=({ankle_p_kp:.6f}, {ankle_p_kd:.6f}), roll=({ankle_r_kp:.6f}, {ankle_r_kd:.6f})",
        "",
        "robot:",
        "  name: casbot_mini",
        f"  mjcf_path: {robot.mjcf_path}",
        "  policy_onnx: supermimic.onnx",
        "  motion_dir: motion",
        f"  root_body: {robot.tracked_bodies[0]}",
        "",
        "control:",
        "  control_dt: 0.02",
        "  sim_dt: 0.005",
        "  decimation: 4",
        "  pd_mode: explicit",
        "  motor_mode: dc_motor",
        "  parallel_ankle_clip: true",
        "  passive_dynamics: true",
        f"  action_delay_steps: {delay_steps}",
        "  friction: 1.0",
        "  self_collision: true",
        "",
        "parallel_ankle:",
        "  enabled: true",
        "  crank_arm: 0.021",
        "  pitch_arm: 0.025",
        "  roll_arm: 0.021",
        "  motor_model: P5636-36A",
        f"  motor_effort_limit: {float(up.MOTOR_P5636_36A.effort_limit)}",
        "  motor_rated_effort: 12.0",
        f"  motor_saturation_effort: {float(up.MOTOR_P5636_36A.saturation_effort)}",
        f"  motor_velocity_limit: {float(up.MOTOR_P5636_36A.velocity_limit)}",
        "  motor_efficiency: 0.72",
        "  pairs:",
        "    - [left_ankle_pitch_joint, left_ankle_roll_joint]",
        "    - [right_ankle_pitch_joint, right_ankle_roll_joint]",
        "",
        "observation:",
        f"  history_length: {int(a_['hist'])}",
        "  terms:",
        "    - joint_pos",
        "    - joint_vel",
        "    - base_ang_vel",
        "    - projected_gravity",
        "    - actions",
        "    - motion_anchor_ori_b",
        "  noise_half_width:",
        "    joint_pos: 0.01",
        "    joint_vel: 0.50",
        "    base_ang_vel: 0.20",
        "    projected_gravity: 0.05",
        "    actions: 0.00",
        "    motion_anchor_ori_b: 0.05",
        "",
        "goal:",
        f"  future_frames: {int(a_['goal_frames'])}",
        "  qd_scale: 0.1",
        "",
        "safety:",
        "  term_height_err: 0.25",
        "  term_tilt_err: 0.80",
        "  action_clip: null",
        "  clamp_q_target: false",
        "",
        "joints:",
    ]

    for name in robot.joint_names:
        kp, kd, eff, sat, arm, vlim, fric = up.params_of(name)
        is_big = any(k in name for k in ("hip_pitch", "hip_roll", "knee"))
        is_ankle = "ankle_" in name
        model_str = "2xP5636-36A" if is_ankle else ("P8616-80A" if is_big else "P5636-36A")
        rated = (28.57 if "pitch" in name else 24.0) if is_ankle else (30.0 if is_big else 12.0)
        eff_pct = 0.75 if is_big else 0.72
        sc = float(robot.action_scale[name])
        dp = float(def_q[name])
        lo, hi = q_lo_map[name], q_hi_map[name]
        lines.append(
            f"  - {{ name: {name}, motor_model: {model_str}, kp: {kp:.6f}, kd: {kd:.6f}, "
            f"effort_limit: {eff:.1f}, rated_effort: {rated:.2f}, saturation_effort: {sat:.2f}, "
            f"velocity_limit: {vlim:.2f}, frictionloss: {fric:.2f}, viscous_damping: 0.0, "
            f"efficiency: {eff_pct:.2f}, armature: {arm:.6f}, armature_est: {arm:.6f}, "
            f"default_pos: {dp:.4f}, action_scale: {sc:.6f}, q_lo: {lo:.3f}, q_hi: {hi:.3f} }}"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Trained policy checkpoint (.pt)")
    ap.add_argument("--out_dir", required=True, help="Output directory for supermimic.onnx and supermimic.yaml")
    ap.add_argument("--name", default="supermimic", help="Output stem (default: supermimic)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a_ = ck["args"]
    robot = get_robot(a_.get("robot", "casbot_mini"))
    assert robot.name == "casbot_mini", f"Expected casbot_mini checkpoint, got {robot.name}"

    J = robot.num_joints
    K = int(a_["goal_frames"])
    Hh = int(a_["hist"])
    od = obs_dim(J)
    gd = K * (15 + 2 * J)
    widths = lambda key: tuple(int(x) for x in a_.get(key, "2048,1024,512,256").split(","))

    networks.AMP_DTYPE = None  # export strictly in fp32
    pi = Policy(
        od, gd, J, hist=Hh,
        enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
        **policy_kwargs(a_, robot),
    )
    pi.load_state_dict(ck["pi"])
    pi.eval()

    wrapper = _DeployPolicyWrapper(pi).eval()
    dummy_obs = torch.zeros(1, Hh, od, dtype=torch.float32)
    dummy_goal = torch.zeros(1, gd, dtype=torch.float32)

    onnx_path = out_dir / f"{args.name}.onnx"
    # Use legacy TorchScript ONNX exporter to produce a clean single-file IR v8 / opset 18 graph
    # matching the existing supermimic.onnx running on ARM64 libonnxruntime 1.19.0.
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_goal),
        str(onnx_path),
        input_names=["obs_history", "goal"],
        output_names=["actions"],
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
    model = onnx.load(str(onnx_path))
    if model.ir_version > 8:
        model.ir_version = 8
        onnx.save(model, str(onnx_path))
    onnx.checker.check_model(model)

    yaml_path = out_dir / f"{args.name}.yaml"
    _write_deploy_yaml(yaml_path, robot, a_)

    print(f"Exported ONNX : {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  ir_version  : {model.ir_version}, opset: {[(o.domain, o.version) for o in model.opset_import]}")
    print(f"  inputs      : {[(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]}")
    print(f"  outputs     : {[(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]}")
    print(f"Exported YAML : {yaml_path}")


if __name__ == "__main__":
    main()

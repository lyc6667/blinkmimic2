"""Casbot Mini (21 DoF, serial ankle) robot specification for BlinkMimic 2.

Loads all model, actuator, collision, default-pose, and action-scale parameters verbatim from the
top-level ``casbot_mini/casbot_mini_constants.py`` without altering any of its configuration values.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import mjlab.utils.os as _mjlab_os
import mjlab.utils.spec_config as _mjlab_sc

from blinkmimic2.robot import MotionArrays, RobotSpec

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CASBOT_MINI_DIR = os.path.join(REPO, "casbot_mini")
MOTION_DIR = os.path.join(REPO, "data", "casbot_mini_motions")


def _compat_update_assets(
    assets: dict[str, bytes], path: str | Path, meshdir: str | None = None, recursive: bool = True
) -> None:
    """Compatibility shim for ``mjlab.utils.os.update_assets`` removed in mjlab>=1.6."""
    root = Path(path)
    files = root.rglob("*") if recursive else root.glob("*")
    for f in files:
        if f.is_file():
            rel = f.relative_to(root)
            key = str(Path(meshdir) / rel) if meshdir else str(rel)
            assets[key] = f.read_bytes()


def _load_upstream_constants():
    """Import ``casbot_mini/casbot_mini_constants.py`` without modifying its file or parameters."""
    src_path = os.path.join(CASBOT_MINI_DIR, "casbot_mini_constants.py")
    assert os.path.exists(src_path), f"Casbot Mini constants not found: {src_path}"

    orig_collision_cfg = _mjlab_sc.CollisionCfg

    def _compat_collision_cfg(*args, **kwargs):
        # mjlab>=1.6 made contype/conaffinity and a catch-all priority pattern required;
        # fill only the omitted defaults matching casbot_mini_21dof.xml and older mjlab.
        kwargs.setdefault("contype", 1)
        kwargs.setdefault("conaffinity", 1)
        prio = kwargs.get("priority")
        if isinstance(prio, dict) and ".*" not in prio:
            kwargs["priority"] = {**prio, ".*": 0}
        return orig_collision_cfg(*args, **kwargs)

    had_update_assets = hasattr(_mjlab_os, "update_assets")
    if not had_update_assets:
        _mjlab_os.update_assets = _compat_update_assets
    _mjlab_sc.CollisionCfg = _compat_collision_cfg
    try:
        spec = importlib.util.spec_from_file_location("_casbot_mini_upstream_constants", src_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        _mjlab_sc.CollisionCfg = orig_collision_cfg
        if not had_update_assets:
            delattr(_mjlab_os, "update_assets")


_UPSTREAM = _load_upstream_constants()

CASBOT_MINI_XML: Path = _UPSTREAM.CASBOT_MINI_XML
CASBOT_MINI_JOINT_NAMES: tuple[str, ...] = tuple(_UPSTREAM.CASBOT_MINI_JOINT_NAMES)
DEFAULT_JOINT_POS: dict[str, float] = dict(_UPSTREAM.DEFAULT_JOINT_POS)
CASBOT_MINI_ACTION_SCALE: dict[str, float] = dict(_UPSTREAM.CASBOT_MINI_ACTION_SCALE)
get_casbot_mini_robot_cfg = _UPSTREAM.get_casbot_mini_robot_cfg

# Tracked bodies for the BeyondMimic / SuperMimic reward; pelvis_link is the root anchor.
# Casbot Mini has no wrist joints, so left/right_elbow_link are the terminal arm bodies.
TRACKED_BODIES: tuple[str, ...] = (
    "pelvis_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_yaw_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
)

FOOT_BODIES: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
# Flat-foot ankle_roll_link origin is at z = 0.0291 m (vs ~0.035 m on G1 where contact_z = 0.045 m).
FOOT_CONTACT_Z: float = 0.039

NUM_JOINTS: int = len(CASBOT_MINI_JOINT_NAMES)


def _fps_of(data, default: float = 50.0) -> float:
    return float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else default


def load_casbot_mini_motion(path: str) -> MotionArrays:
    """Load a Casbot Mini (21 DoF) motion clip from ``.npz`` or LAFAN1-style ``.csv``.

    Supported ``.npz`` schemas:
    - ``p`` (T,3), ``q`` (T,4 wxyz), ``j`` (T,21), optional ``fps`` (default 50 Hz)
    - mjlab / BeyondMimic: ``body_pos_w`` (T,B,3), ``body_quat_w`` (T,B,4 wxyz), ``joint_pos`` (T,21), optional ``fps``
    - MuJoCo qpos: ``qpos`` (T,28) = [root_p(3), root_quat_wxyz(4), joint_pos(21)], optional ``fps``
    - Generic: ``root_pos``/``root_p`` (T,3), ``root_quat``/``root_rot`` (T,4 wxyz) or ``root_quat_xyzw`` (T,4 xyzw),
      ``joint_pos``/``dof_pos`` (T,21), optional ``fps``

    Supported ``.csv`` schema:
    - 30 fps rows of [root_p(3), root_quat_xyzw(4), joint_pos(21)] (28 columns), matching LAFAN1 CSVs.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        with open(path, "r") as fh:
            first = fh.readline().strip()
        skip = 1 if first and not first[0].lstrip("+-").replace(".", "", 1)[0:1].isdigit() else 0
        raw = np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2)
        if raw.shape[1] < 7 + NUM_JOINTS:
            raise ValueError(f"{path}: expected at least {7 + NUM_JOINTS} columns, got {raw.shape[1]}")
        p = raw[:, :3]
        q_xyzw = raw[:, 3:7]
        quat = np.concatenate((q_xyzw[:, 3:4], q_xyzw[:, :3]), axis=-1)
        j = raw[:, 7 : 7 + NUM_JOINTS]
        return p, quat, j, 30.0

    if ext == ".npz":
        with np.load(path, allow_pickle=True) as d:
            keys = set(d.files)
            fps = _fps_of(d, default=50.0)
            if {"p", "q", "j"} <= keys:
                p, quat, j = d["p"], d["q"], d["j"]
            elif {"body_pos_w", "body_quat_w", "joint_pos"} <= keys:
                p, quat, j = d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"]
            elif "qpos" in keys:
                qpos = d["qpos"]
                p, quat, j = qpos[:, :3], qpos[:, 3:7], qpos[:, 7 : 7 + NUM_JOINTS]
            elif {"root_pos", "root_quat_wxyz", "dof_pos"} <= keys:
                p, quat, j = d["root_pos"], d["root_quat_wxyz"], d["dof_pos"]
            elif "q" in keys and d["q"].ndim == 2 and d["q"].shape[-1] == 7 + NUM_JOINTS:
                qpos = d["q"]
                p, quat, j = qpos[:, :3], qpos[:, 3:7], qpos[:, 7 : 7 + NUM_JOINTS]
            else:
                p_key = next((k for k in ("root_pos", "root_p", "base_pos") if k in keys), None)
                j_key = next((k for k in ("joint_pos", "dof_pos", "joints") if k in keys), None)
                q_key = next(
                    (k for k in ("root_quat_wxyz", "root_quat", "root_rot", "base_quat", "root_quat_xyzw") if k in keys),
                    None,
                )
                if not (p_key and j_key and q_key):
                    raise KeyError(f"{path}: unrecognized npz keys {sorted(keys)}")
                p, j = d[p_key], d[j_key]
                quat = d[q_key]
                if q_key == "root_quat_xyzw":
                    quat = np.concatenate((quat[:, 3:4], quat[:, :3]), axis=-1)
            if "joint_names" in keys:
                src_names = [str(x) for x in d["joint_names"].tolist()]
                if tuple(src_names) != CASBOT_MINI_JOINT_NAMES:
                    idx = [src_names.index(n) for n in CASBOT_MINI_JOINT_NAMES]
                    j = j[:, idx]
        if j.shape[-1] != NUM_JOINTS:
            raise ValueError(f"{path}: expected {NUM_JOINTS} joints for casbot_mini, got {j.shape[-1]}")
        return np.asarray(p, dtype=np.float32), np.asarray(quat, dtype=np.float32), np.asarray(j, dtype=np.float32), fps

    raise ValueError(f"{path}: unsupported motion file extension {ext!r} (expected .npz or .csv)")


SPEC = RobotSpec(
    name="casbot_mini",
    mjcf_path=str(CASBOT_MINI_XML),
    joint_names=CASBOT_MINI_JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale=CASBOT_MINI_ACTION_SCALE,
    com_body="torso_yaw_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_casbot_mini_robot_cfg,
    motion_dir=MOTION_DIR,
    motion_glob="*.npz,*.csv",
    load_motion=load_casbot_mini_motion,
    solver=(10, 20, 1e-8, 50),
    foot_bodies=FOOT_BODIES,
    foot_contact_z=FOOT_CONTACT_Z,
)

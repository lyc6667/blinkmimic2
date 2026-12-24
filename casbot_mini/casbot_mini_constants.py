"""Casbot Mini (LZ01_Lite_V3, 21 DoF, serial ankle) constants for mjlab.

Structured after ``mujocolab/mjlab``'s ``unitree_g1/g1_constants.py``.

Motor specs (48 V trapezoidal torque-speed curves) from the LENS joint module manual:
- P8616-80A (hip_pitch, hip_roll, knee):
  N=16, rated 30 Nm @ 70 RPM (7.33 rad/s), peak 80 Nm, peak 100 RPM (10.47 rad/s),
  Kt=4.4 Nm/A, eff=75%, backlash=12 arcmin.
- P5636-36A (hip_yaw, ankles x2, torso_yaw, shoulders, elbow):
  N=36, rated 12 Nm @ 77 RPM (8.06 rad/s), peak 36 Nm, peak 87 RPM (9.11 rad/s),
  Kt=3.0 Nm/A, eff=72%, backlash=12 arcmin.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets (self-contained under this casbot_mini/ directory).
##

_ROBOT_DIR: Path = Path(__file__).resolve().parent
CASBOT_MINI_XML: Path = _ROBOT_DIR / "mjcf" / "casbot_mini_21dof.xml"
assert CASBOT_MINI_XML.exists(), f"Casbot Mini XML not found: {CASBOT_MINI_XML}"


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, _ROBOT_DIR / "meshes", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(CASBOT_MINI_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Motor specs & parallel-ankle geometry.
##


@dataclass(frozen=True)
class MotorSpec:
  """Single-actuator 48 V DC motor specification."""

  effort_limit: float  # Flat peak torque [Nm]
  saturation_effort: float  # Back-EMF intercept torque [Nm]
  velocity_limit: float  # Peak no-load speed [rad/s]
  armature: float  # Nominal reflected rotor inertia [kg*m^2]
  frictionloss: float  # Nominal gearbox static friction [Nm]


MOTOR_P8616_80A = MotorSpec(
  effort_limit=80.0,
  saturation_effort=110.0,  # Conservative real-calibrated slope (manual 48V: 100.0, full-bat peak: ~128)
  velocity_limit=11.2,      # Conservative high-speed cap (manual 48V: 10.47, real peak: ~12.8)
  armature=0.0170,
  frictionloss=0.25,
)

MOTOR_P5636_36A = MotorSpec(
  effort_limit=36.0,
  saturation_effort=80.0,   # Conservative real-calibrated slope (real peak: ~72 @ 11.5)
  velocity_limit=10.0,      # Conservative cap at 10 rad/s (manual 48V: 9.11, real peak: ~11.5)
  armature=0.0160,  # Identified from 500 Hz live arm data (R^2=0.80~0.85, range 0.015~0.018)
  frictionloss=0.25,
)

# Parallel-to-serial ankle PD & armature mapping from LZ01_Lite_V3 ankle linkage:
# crank arm = 0.021 m, foot pitch arm = 0.025 m, foot roll arm = 0.021 m.
# Zero-pose Jacobian J = d[upper, lower] / d[pitch, roll]:
#   left  = [[-25/21, +1], [+25/21, +1]]
#   right = [[+25/21, +1], [-25/21, +1]]
# => J^T diag(k, k) J = diag(2 * (25/21)^2 * k, 2 * k) = diag(2.8345 * k, 2.0 * k).
ANKLE_PARALLEL_TO_SERIAL = True
ANKLE_MOTOR_KP = 8.0  # Keep synced with deploy robot.yaml `ankle_motors.kp`
ANKLE_MOTOR_KD = 1.0  # Keep synced with deploy robot.yaml `ankle_motors.kd`
ANKLE_PITCH_SCALE = 2.0 * (0.025 / 0.021) ** 2 if ANKLE_PARALLEL_TO_SERIAL else 1.0
ANKLE_ROLL_SCALE = 2.0 if ANKLE_PARALLEL_TO_SERIAL else 1.0

# Joint order MUST match LZ01_Lite_V3.xml (21 DoF: left leg, right leg, torso, left arm, right arm).
CASBOT_MINI_JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "torso_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
)


##
# Actuator config (grouped cleanly by joint type, following mjlab g1_constants.py).
##


def _dc_actuator(
  expr: tuple[str, ...],
  motor: MotorSpec,
  *,
  kp: float,
  kd: float,
  effort_limit: float | None = None,
  saturation_effort: float | None = None,
  velocity_limit: float | None = None,
  armature: float | None = None,
  frictionloss: float | None = None,
) -> DcMotorActuatorCfg:
  return DcMotorActuatorCfg(
    target_names_expr=expr,
    stiffness=kp,
    damping=kd,
    effort_limit=motor.effort_limit if effort_limit is None else effort_limit,
    saturation_effort=(
      motor.saturation_effort if saturation_effort is None else saturation_effort
    ),
    velocity_limit=motor.velocity_limit if velocity_limit is None else velocity_limit,
    armature=motor.armature if armature is None else armature,
    frictionloss=motor.frictionloss if frictionloss is None else frictionloss,
  )


# Legs (P8616-80A for pitch/roll/knee, P5636-36A for yaw, 2x P5636-36A for parallel ankles).
CASBOT_ACTUATOR_HIP_PITCH = _dc_actuator(
  (".*_hip_pitch_joint",), MOTOR_P8616_80A, kp=75.0, kd=4.0
)
CASBOT_ACTUATOR_HIP_ROLL = _dc_actuator(
  (".*_hip_roll_joint",), MOTOR_P8616_80A, kp=65.0, kd=4.0
)
CASBOT_ACTUATOR_HIP_YAW = _dc_actuator(
  (".*_hip_yaw_joint",), MOTOR_P5636_36A, kp=40.0, kd=2.0
)
CASBOT_ACTUATOR_KNEE = _dc_actuator(
  (".*_knee_joint",), MOTOR_P8616_80A, kp=80.0, kd=4.0
)
CASBOT_ACTUATOR_ANKLE_PITCH = _dc_actuator(
  (".*_ankle_pitch_joint",),
  MOTOR_P5636_36A,
  kp=ANKLE_MOTOR_KP * ANKLE_PITCH_SCALE,  # 22.6757 Nm/rad
  kd=ANKLE_MOTOR_KD * ANKLE_PITCH_SCALE,  # 2.8345 Nms/rad
  effort_limit=30.0,
  saturation_effort=2.0 * (0.025 / 0.021) * MOTOR_P5636_36A.saturation_effort,  # 190.5 Nm
  velocity_limit=MOTOR_P5636_36A.velocity_limit / (0.025 / 0.021),              # 8.40 rad/s
  armature=MOTOR_P5636_36A.armature * ANKLE_PITCH_SCALE,
)
CASBOT_ACTUATOR_ANKLE_ROLL = _dc_actuator(
  (".*_ankle_roll_joint",),
  MOTOR_P5636_36A,
  kp=ANKLE_MOTOR_KP * ANKLE_ROLL_SCALE,  # 16.0 Nm/rad
  kd=ANKLE_MOTOR_KD * ANKLE_ROLL_SCALE,  # 2.0 Nms/rad
  effort_limit=30.0,
  saturation_effort=2.0 * MOTOR_P5636_36A.saturation_effort,  # 160.0 Nm
  velocity_limit=MOTOR_P5636_36A.velocity_limit,              # 10.0 rad/s
  armature=MOTOR_P5636_36A.armature * ANKLE_ROLL_SCALE,
)

# Torso & Arms (all P5636-36A).
CASBOT_ACTUATOR_TORSO_YAW = _dc_actuator(
  ("torso_yaw_joint",), MOTOR_P5636_36A, kp=55.0, kd=3.0
)
CASBOT_ACTUATOR_SHOULDER_PR = _dc_actuator(
  (".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"),
  MOTOR_P5636_36A,
  kp=35.0,
  kd=1.5,
)
CASBOT_ACTUATOR_SHOULDER_YAW = _dc_actuator(
  (".*_shoulder_yaw_joint",), MOTOR_P5636_36A, kp=20.0, kd=1.0
)
CASBOT_ACTUATOR_ELBOW = _dc_actuator(
  (".*_elbow_joint",), MOTOR_P5636_36A, kp=30.0, kd=1.5
)


##
# Keyframe config.
##

DEFAULT_JOINT_POS: dict[str, float] = {
  ".*_hip_pitch_joint": -0.2,
  ".*_knee_joint": 0.4,
  ".*_ankle_pitch_joint": -0.2,
  ".*_elbow_joint": -0.3,
  "left_shoulder_roll_joint": 0.15,
  "right_shoulder_roll_joint": -0.15,
}

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.655),
  joint_pos=DEFAULT_JOINT_POS,
  joint_vel={".*": 0.0},
)


##
# Collision config.
##

# Enables all collisions, including self collisions.
# Self-collisions are given condim=1 while foot collisions are given condim=3.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot[1-7]_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)


##
# Final config.
##

CASBOT_MINI_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    CASBOT_ACTUATOR_HIP_PITCH,
    CASBOT_ACTUATOR_HIP_ROLL,
    CASBOT_ACTUATOR_HIP_YAW,
    CASBOT_ACTUATOR_KNEE,
    CASBOT_ACTUATOR_ANKLE_PITCH,
    CASBOT_ACTUATOR_ANKLE_ROLL,
    CASBOT_ACTUATOR_TORSO_YAW,
    CASBOT_ACTUATOR_SHOULDER_PR,
    CASBOT_ACTUATOR_SHOULDER_YAW,
    CASBOT_ACTUATOR_ELBOW,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_casbot_mini_robot_cfg() -> EntityCfg:
  """Get a fresh Casbot Mini robot configuration instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=CASBOT_MINI_ARTICULATION,
  )


# Explicit 21-joint action scale table (capped at 0.25 rad so softer ankle/arm kp
# never inflates single-step target jumps).
MAX_ACTION_SCALE = 0.25
CASBOT_MINI_ACTION_SCALE: dict[str, float] = {}
JOINT_PARAMS: dict[str, tuple[float, float, float, float, float, float, float]] = {}

for _act in CASBOT_MINI_ARTICULATION.actuators:
  assert isinstance(_act, DcMotorActuatorCfg)
  assert _act.effort_limit is not None
  _scale = min(MAX_ACTION_SCALE, 0.25 * _act.effort_limit / _act.stiffness)
  for _pattern in _act.target_names_expr:
    _rx = re.compile(f"^(?:{_pattern})$")
    for _jname in CASBOT_MINI_JOINT_NAMES:
      if _rx.match(_jname):
        assert _jname not in CASBOT_MINI_ACTION_SCALE, f"Duplicate actuator match: {_jname}"
        CASBOT_MINI_ACTION_SCALE[_jname] = _scale
        _key = _jname.replace("left_", "").replace("right_", "").replace("_joint", "")
        JOINT_PARAMS[_key] = (
          _act.stiffness,
          _act.damping,
          _act.effort_limit,
          _act.saturation_effort,
          _act.armature,
          _act.velocity_limit,
          _act.frictionloss,
        )

assert len(CASBOT_MINI_ACTION_SCALE) == len(CASBOT_MINI_JOINT_NAMES)


def params_of(joint_name: str) -> tuple[float, float, float, float, float, float, float]:
  """Backward-compatible lookup returning (kp, kd, effort, sat, arm, vlim, fric)."""
  key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
  return JOINT_PARAMS[key]


if __name__ == "__main__":
  import mujoco.viewer as viewer
  from mjlab.entity.entity import Entity

  robot = Entity(get_casbot_mini_robot_cfg())
  viewer.launch(robot.spec.compile())

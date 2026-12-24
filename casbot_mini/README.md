# Casbot Mini (21 DoF) Robot Description

Unified robot model assets (URDF, MuJoCo MJCF, and shared link meshes) for **Casbot Mini** (21 DoF, serial ankle representation).

## Directory Structure

```text
data/casbot_mini/
├── meshes/              # 22 link STL meshes (shared by URDF and MJCF)
├── mjcf/
│   ├── casbot_mini_21dof.xml  # Primary MuJoCo MJCF (full self-collision + mesh feet + IMU site)
│   └── scene.xml              # Studio MuJoCo preview scene (includes casbot_mini_21dof.xml)
└── urdf/
    └── casbot_mini.urdf # Standard 21-DoF URDF description (relative ../meshes/ paths)
```

## Joint Layout (21 DoF)

- **Left Leg (0–5)**: `left_hip_pitch`, `left_hip_roll`, `left_hip_yaw`, `left_knee`, `left_ankle_pitch`, `left_ankle_roll`
- **Right Leg (6–11)**: `right_hip_pitch`, `right_hip_roll`, `right_hip_yaw`, `right_knee`, `right_ankle_pitch`, `right_ankle_roll`
- **Torso (12)**: `torso_yaw`
- **Left Arm (13–16)**: `left_shoulder_pitch`, `left_shoulder_roll`, `left_shoulder_yaw`, `left_elbow`
- **Right Arm (17–20)**: `right_shoulder_pitch`, `right_shoulder_roll`, `right_shoulder_yaw`, `right_elbow`

## Quick Preview

```bash
uv run python -m mujoco.viewer --mjcf data/casbot_mini/mjcf/scene.xml
```

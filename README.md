# BlinkMimic 2 — Casbot Mini

**Whole-body humanoid motion tracking for CASBOT Mini (21 DoF, parallel ankle), built on [BlinkMimic 2](https://github.com/jyl681/blinkmimic2) with differentiable world-model BPTT training, 1/2-step motor delay, PD & rotor-armature domain randomization, and one-command ONNX/YAML export for `casbot_roboparty_deploy`.**

## Cartwheel Demo (`cartwheel_R_103__A305`)

Trained in **8.6 minutes (2000 iterations)** on a single GPU with 2-step (`40 ms`) motor delay, `Kp/Kd` randomization (`[0.8, 1.2]`), and rotor armature randomization (`[0.8, 1.2]`). Verified in a **500 Hz C++-exact Sim2Sim** matching `casbot_roboparty_deploy` (0.5 s `STAND → Policy` ramp, Scheme B parallel-ankle `22 N·m` motor clipping, DC torque-speed limits, forearm contact friction, and active last-frame standing hold).

![Casbot Mini Cartwheel 500 Hz Sim2Sim](docs/media/casbot_mini_cartwheel.gif)

![Casbot Mini Cartwheel Keyframes](docs/media/casbot_mini_cartwheel_keyframes.png)

### 500 Hz Sim2Sim Stress Test

| Scenario (500 Hz Sim2Sim + Last-Frame Hold) | `delay1` (20 ms) | **`delay2 + PD/Armature DR` (40 ms)** |
|---|---|---|
| Standard Eval (`norm_return` / failed) | `0.9284` (`0/1`) | **`0.9251` (`0/1`)** |
| Training Exam (last 100 iters) | `0` failed | **`0 / 3,278` failed** |
| `0 – 30 ms` Motor Delay | PASS (`z_err 0.056–0.061 m`) | **PASS (`z_err 0.046–0.076 m`, head `14–17 cm`)** |
| `40 / 50 ms` Motor Delay | PASS (`z_err 0.100–0.125 m`, head `9–11 cm`) | **PASS (`z_err 0.050–0.053 m`, head `15–17 cm`)** |
| `20 ms` + `PD 0.8× / 1.2×` | PASS (`z_err 0.033–0.074 m`) | **PASS (`z_err 0.053–0.068 m`)** |
| `20 ms` + `Armature 0.7× / 1.3×` | PASS (`z_err 0.055–0.056 m`) | **PASS (`z_err 0.045–0.046 m`, head `17–18 cm`)** |
| `20 ms` + `Mass +10%` + `μ = 0.35` / `IMU +3°` | PASS (`z_err 0.048–0.065 m`) | **PASS (`z_err 0.047–0.048 m`, head `17 cm`)** |
| `40 ms` + `PD 0.8×` + `Armature 1.2×` + `μ = 0.4` | FAIL (`@133`) | **PASS (`z_err 0.054 m`, head `15 cm`)** |
| `40 ms` + `PD 1.2×` + `Armature 0.8×` + `IMU -2°` | FAIL (`@201`) | **PASS (`z_err 0.043 m`, head `16 cm`)** |
| Post-Landing Active Hold (+10 s) | `z = 0.651 m`, `R22 = 0.9997` | **`z = 0.651 m`, `R22 = 0.9997`, `v = 0.0002 m/s`** |

## Key Features

- **Untouched upstream robot config**: `src/blinkmimic2/casbot_mini/` loads `casbot_mini/casbot_mini_constants.py` and `casbot_mini/mjcf/casbot_mini_21dof.xml` verbatim without modifying any hardware parameters.
- **Single-clip or directory training**: `--motion_dir` accepts a single `.npz` / `.csv` clip or a folder of clips.
- **1/2-step motor delay (`--action_delay {0,1,2}`)**: exact delay queue across MuJoCo-Warp simulation, world-model rollouts, BPTT imagination, and evaluation.
- **CUDA-graph-safe domain randomization**: startup per-env `Kp/Kd` (`--pd_dr`) and rotor armature (`--armature_dr`) randomization alongside contact friction (`[0.3, 1.2]`), torso CoM offset, joint encoder offset (`±0.01 rad`), and observation/reset noise.
- **Real-robot ONNX/YAML export**: `tools/export_deploy.py` exports `supermimic.onnx` (`float32`, `ir=8`, `opset=18`, `obs_history[1,10,75]` + `goal[1,570]` → `actions[1,21]`) and `supermimic.yaml` directly compatible with `casbot_roboparty_deploy`.

## Setup

Linux `x86_64`, NVIDIA GPU with CUDA 12.8 driver, [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lyc6667/blinkmimic2.git
cd blinkmimic2
uv sync
```

## Train, Evaluate & Export

```bash
# 1. Train (2000 iters, 40 ms 2-step delay, PD [0.8, 1.2], Armature [0.8, 1.2])
uv run python -u -m blinkmimic2.train \
  --robot casbot_mini \
  --motion_dir /path/to/cartwheel_R_103__A305.npz \
  --motion_store full \
  --action_delay 2 \
  --pd_dr 0.8,1.2 \
  --armature_dr 0.8,1.2 \
  --iterations 2000 --ckpt_every 200 --log_every 100 \
  --buffer_steps 500 --exam_every 100 --exam_pre_every 200 \
  --phase "0:exam_frac=0,front_share=0,fail_penalty=0,reset_aprev_ref=0,lr_decay_iters=250000,lr_end=0.03,wstream_frac=0;500:exam_frac=0.5,front_share=1,fail_penalty=3,reset_aprev_ref=1,lr_decay_iters=1800,lr_end=0.3;1000:exam_frac=0.5,lr_decay_iters=1900,wstream_frac=0.25,critic_epochs=1;1500:exam_frac=0.9" \
  --log_dir logs/casbot_mini_cartwheel_a305_delay2_dr

# 2. Average checkpoints (1200..2000) & evaluate
uv run python tools/avg_ckpt.py \
  --run_dir logs/casbot_mini_cartwheel_a305_delay2_dr \
  --ckpts 1200,1400,1600,1800,2000 \
  --out_dir logs/casbot_mini_cartwheel_a305_delay2_dr/policy

uv run python tools/evaluate.py \
  --run_dir logs/casbot_mini_cartwheel_a305_delay2_dr/policy \
  --tag eval --ckpts 2000

# 3. Export ONNX + deployment YAML for casbot_roboparty_deploy
uv run python tools/export_deploy.py \
  --ckpt logs/casbot_mini_cartwheel_a305_delay2_dr/policy/ckpt_002000.pt \
  --out_dir logs/casbot_mini_cartwheel_a305_delay2_dr/deploy
```

## Acknowledgements & License

Built on [BlinkMimic 2](https://github.com/jyl681/blinkmimic2), [SuperMimic](https://arxiv.org/abs/2610.28480), [BeyondMimic](https://doi.org/10.1126/scirobotics.adx8924), [mjlab](https://github.com/mujocolab/mjlab), and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSE](LICENSE) (MIT).

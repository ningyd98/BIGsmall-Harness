# BIGsmall-Harness

**Universal embodied-agent runtime, middleware, and multi-backend evaluation harness** — benchmarked against SenseTime's [`OpenSenseNova/SenseNova-RoboRSI`](https://github.com/OpenSenseNova/SenseNova-RoboRSI) and extended with BIGsmall's four cloud-edge real-time safety differentiators:

1. **Non-Pausing World Clock (`SIM_TIME_V1` + `NetworkInjector`)**: Physical simulation continues running during cloud inference and seeded RTT/packet-loss waits (directly addressing SenseNova's Principle 3, *"A World That Keeps Running"*).
2. **G3 Observation-Plan Consistency Gate**: Completion-time error bound (`geometric_error + motion * (age + duration) <= allowed_error_m`) with ablation modes (`full`, `b3`, `no_uncertainty`, `no_time_validity`).
3. **G4 Effect-Dependency Ledger & Bounded Local Recovery**: Tracks physically verified commits (`CompletedActionLedger`) with `completed_resubmissions == 0` and plans minimal local DAG subgraphs (`EffectDependencyPlanner`).
4. **Deterministic `SafetyShield` & `HardwareExecutionGate`**: Unbypassable workspace, velocity, delta-step, and e-stop guardrails; physical hardware execution stays `LOCKED` by default.

## Multi-Backend Isolation (Zero-Docker First)

Each simulator/robot backend runs in its own isolated Python/Conda/Omniverse runtime via `SubprocessBenchmarkHost` over authenticated loopback HTTP (`InteractionEnvelopeV1`), guaranteeing structural zero-ground-truth leakage:

| Benchmark | Runtime Profile | Default Transport | Description |
| :--- | :--- | :--- | :--- |
| `fake_manipulation` | `core_harness` (Py 3.12) | `inprocess` | Deterministic zero-GPU CI double |
| `libero` | `libero` (Py 3.11 `.envs/libero`) | `subprocess` | LIBERO / LIBERO-PRO / LIBERO-Long++ multi-step tasks |
| `bigsmall_franka` | `bigsmall_mujoco` (sibling `../BIGsmall`) | `subprocess` | Franka Panda MuJoCo EGL tabletop RGB-D benchmark |
| `ros2_moveit_dry_run` | `ros2_moveit` (ROS 2 Jazzy + MoveIt 2) | `inprocess` | Planning-only collision-free safety dry-run (`sent_to_hardware=false`) |
| `isaac_franka` | `isaac_sim` (NVIDIA Isaac Sim 6.0) | `inprocess` | Headless GPU cross-backend verification with 16 GB VRAM guard |

## Quick Start

```bash
# 1. Cross-platform environment & safety boundary doctor
./scripts/bigsmall-harness env doctor

# 2. List all registered multi-backend benchmarks
./scripts/bigsmall-harness bench list

# 3. Preview Exp 6 (LIBERO non-pausing world clock 4-way matrix) without API/sim cost
./scripts/bigsmall-harness bench eval \
  --agent-matrix configs/matrices/exp6_libero_world_clock.yaml \
  --results-root results/exp6 --run-id dry-check --dry-run

# 4. Run full static checks (Ruff + strict Mypy + AST Zero-GT-Leakage Audit)
./scripts/bigsmall-harness dev check
```

# BIGsmall-Harness v1.4

BIGsmall-Harness is an open, benchmark-neutral embodied-agent harness. v1.4 adds:

- `M8_adaptive_router`: zero-ground-truth cloud/edge tiering with ledger-aware escalation.
- `VLASkillBackend`: fast VLA chunks wrapped by `SIM_TIME_V1`, G3, G4 and `SafetyShield`.
- S-E1..S-E3 contact-rich protocol scenarios and a gated Sim2Real state machine.
- `ModelRegistry` + same-denominator Pareto reports.
- `FleetGateway`: 4/8/10-robot priority scheduling, semantic plan cache, budget/VRAM governor.
- Web Studio v1.4 on port `7864`, with fault injection, router switching, SafetyShield toggle and telemetry.

## Quick start

```bash
python3.12 -m venv .venv
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e '.[dev,studio]'
./scripts/bigsmall-harness dev check
PYTHONPATH=src .venv/bin/python -m pytest -q
./scripts/bigsmall-harness studio --app apps/tabletop_arm_workstation/app.yaml --port 7864
```

## Safety boundary

`REAL_MOTION_DISPATCH_ENABLED=false` and `HardwareExecutionGate=LOCKED` are the defaults and CI invariants. See [docs/sim2real-deployment-guide.md](docs/sim2real-deployment-guide.md).

## Evidence

See [docs/v1.4-acceptance-report.md](docs/v1.4-acceptance-report.md), [docs/v1.3.2-final-acceptance-report.md](docs/v1.3.2-final-acceptance-report.md), and the frozen `results/v13_1/` evidence left untouched by v1.4.

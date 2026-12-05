#!/usr/bin/env python3
"""v1.3 受控批量实验入口（dry-run / resume / 硬预算）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
from bigsmall_harness.evaluation.experiment_runner import (
    BudgetPolicy,
    ExperimentRunner,
    load_presets,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path, action="append", required=True)
    parser.add_argument("--tasks", required=True, help="comma-separated scene ids")
    parser.add_argument("--seeds-per-task", type=int, default=20)
    parser.add_argument("--seeds", default="", help="optional comma-separated explicit seeds")
    parser.add_argument("--ood-mode", default="none")
    parser.add_argument("--ood-language-variant", type=int, default=0)
    parser.add_argument("--platform-speed", type=float, default=None)
    parser.add_argument("--cap-usd", type=float, required=True)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--prompt-usd-per-1k", type=float, default=0.01)
    parser.add_argument("--completion-usd-per-1k", type=float, default=0.03)
    args = parser.parse_args(argv)
    tasks = tuple(part.strip() for part in args.tasks.split(",") if part.strip())
    adapter = GeneralizedMujocoAdapter(
        ood_mode=args.ood_mode, ood_language_variant=args.ood_language_variant
    )
    manifest = adapter.manifest()
    adapter.close()
    explicit = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    seeds_by_task = {}
    for task in manifest.tasks:
        if task.task_id not in tasks:
            continue
        if explicit:
            seeds_by_task[task.task_id] = tuple(seed for seed in task.seeds if seed in explicit)
        else:
            seeds_by_task[task.task_id] = task.seeds[: args.seeds_per_task]
    presets = load_presets(list(args.agent_config))
    runner = ExperimentRunner(
        results_root=args.results_root,
        adapter_kwargs={
            "ood_mode": args.ood_mode,
            "ood_language_variant": args.ood_language_variant,
            "platform_speed_m_s": args.platform_speed,
        },
    )
    summary = runner.run(
        experiment=args.experiment,
        run_id=args.run_id,
        presets=presets,
        task_ids=tasks,
        seeds_by_task=seeds_by_task,
        budget=BudgetPolicy(
            cap_usd=args.cap_usd,
            prompt_usd_per_1k=args.prompt_usd_per_1k,
            completion_usd_per_1k=args.completion_usd_per_1k,
        ),
        resume_from=args.resume_from,
        dry_run=args.dry_run,
        max_cases=args.max_cases,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

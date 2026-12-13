"""Evaluator-only solver status counts, kept outside policy inputs and control decisions."""

import json
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def count_solver_status(manager, directory):
    solver = manager.solve_ik
    accepted = []
    stats = {"ik_calls": 0, "ik_successes": 0, "ik_rejections": 0}

    def observed(*args, **kwargs):
        result = solver(*args, **kwargs)
        accepted.append(result["status"] == "Success")
        stats["ik_calls"] += 1
        key = "ik_successes" if result["status"] == "Success" else "ik_rejections"
        stats[key] += 1
        return result

    manager.solve_ik = observed
    try:
        yield
    finally:
        manager.solve_ik = solver
        output = Path(directory) / "client_ik.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_name("solver-status.json").write_text(json.dumps(accepted))
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)

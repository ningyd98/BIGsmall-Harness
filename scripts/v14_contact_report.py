#!/usr/bin/env python3
"""Run S-E1..E3 five-seed protocol smoke and write v1.4 evidence JSON."""

from __future__ import annotations

import json
from pathlib import Path

from bigsmall_harness.envs.generalized.contact_rich import ContactRichProtocolSuite

root = Path(__file__).resolve().parents[1]
out = root / "results" / "v14" / "contact_rich_5seed.json"
suite = ContactRichProtocolSuite()
rows = []
for scene in ("S-E1", "S-E2", "S-E3"):
    for seed in range(5):
        result = suite.run(scene, seed)  # type: ignore[arg-type]
        rows.append(result.__dict__)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(json.dumps(rows, indent=2))

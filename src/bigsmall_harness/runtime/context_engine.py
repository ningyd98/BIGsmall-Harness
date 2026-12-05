"""Rolling History Compression context engine (inspired by SenseNova Table 13)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TurnRecord:
    turn_index: int
    sim_time_s: float
    action_summary: str
    feedback_summary: str
    accepted: bool
    middleware_outcomes: tuple[str, ...] = ()


class ContextEngine:
    """Keeps the latest N turns verbatim and rolls earlier turns into a bounded summary.

    In SenseNova's RoboDojo harness ablation (arXiv:2610.22471 Table 13), rolling history
    compression cut prompt tokens by ~66% while raising task success rate.
    """

    def __init__(
        self,
        *,
        keep_recent_turns: int = 4,
        max_summary_chars: int = 4000,
        compression_enabled: bool = True,
    ) -> None:
        if keep_recent_turns < 1:
            raise ValueError("keep_recent_turns must be >= 1")
        self._keep_recent = keep_recent_turns
        self._max_summary_chars = max_summary_chars
        self._compression_enabled = compression_enabled
        self._turns: list[TurnRecord] = []
        self._compressed_lines: list[str] = []
        self._compressions_performed = 0

    @property
    def compressions_performed(self) -> int:
        return self._compressions_performed

    @property
    def total_turns(self) -> int:
        return len(self._turns) + len(self._compressed_lines)

    def append(self, turn: TurnRecord) -> None:
        self._turns.append(turn)
        if self._compression_enabled and len(self._turns) > self._keep_recent:
            evicted = self._turns.pop(0)
            status = "OK" if evicted.accepted else "NO"
            short_fb = evicted.feedback_summary[:64]
            self._compressed_lines.append(
                f"#{evicted.turn_index}@{evicted.sim_time_s:.1f}s "
                f"{evicted.action_summary}[{status}]:{short_fb}"
            )
            self._compressions_performed += 1
            self._trim_summary()

    def _trim_summary(self) -> None:
        while (
            len(self._compressed_lines) > 1
            and sum(len(line) + 1 for line in self._compressed_lines) > self._max_summary_chars
        ):
            self._compressed_lines.pop(0)

    def render_prompt_history(self) -> dict[str, Any]:
        if self._compression_enabled:
            return {
                "summary": "; ".join(self._compressed_lines),
                "compressed_turn_count": len(self._compressed_lines),
                "recent_turns": [
                    {
                        "t": t.turn_index,
                        "s": round(t.sim_time_s, 2),
                        "a": t.action_summary,
                        "fb": t.feedback_summary[:100],
                        "ok": t.accepted,
                    }
                    for t in self._turns
                ],
            }
        return {
            "compressed_summary": "\n".join(self._compressed_lines),
            "compressed_turn_count": len(self._compressed_lines),
            "recent_turns": [
                {
                    "turn": t.turn_index,
                    "sim_time_s": t.sim_time_s,
                    "action": t.action_summary,
                    "feedback": t.feedback_summary,
                    "accepted": t.accepted,
                    "middleware": list(t.middleware_outcomes),
                }
                for t in self._turns
            ],
        }

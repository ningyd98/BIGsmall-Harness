"""Durable pre-dispatch limits for the Exp 12 OpenAI Responses calls."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

type Phase = Literal["smoke", "formal"]

MODEL = "gpt-6.2-sol"
OPENAI_BASE_URL = "https://api.openai.com/v1"
USD = 1_000_000_000
HARD_CAP_NUSD = 10 * USD
SOFT_CAP_NUSD = 9_500_000_000
SMOKE_CAP_NUSD = 500_000_000
# GPT-6.2 Sol, standard short context, explicit caching with no breakpoints.
INPUT_TOKEN_NUSD = 2_000
OUTPUT_TOKEN_NUSD = 10_000
SHORT_CONTEXT_CEILING = 272_000
_MODEL_MAX_INPUT_TOKENS = 922_000
_MODEL_MAX_OUTPUT_TOKENS = 128_000
_LONG_INPUT_TOKEN_NUSD = 4_000
_LONG_OUTPUT_TOKEN_NUSD = 15_000
UNSETTLED_REASON = "Unsettled or inconsistent provider request must be reconciled"

_COMMITTED_QUERY = """
SELECT COALESCE(SUM(COALESCE(charged_nusd, deferred_hold_nusd, reserved_nusd)), 0)
FROM requests LEFT JOIN deferred_formal_charges USING(request_no)
"""


class BudgetDenied(RuntimeError):
    """No paid generation was dispatched."""


@dataclass(frozen=True)
class Reservation:
    request_no: int
    input_bound: int
    output_bound: int


def token_cost_nusd(input_tokens: int, output_tokens: int) -> int:
    return INPUT_TOKEN_NUSD * input_tokens + OUTPUT_TOKEN_NUSD * output_tokens


class ResponsesLedger:
    """A pending reservation consumes budget even after a crash or an ambiguous timeout."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS requests (
                    request_no INTEGER PRIMARY KEY,
                    phase TEXT NOT NULL CHECK (phase IN ('smoke', 'formal')),
                    run_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    counted_input_tokens INTEGER NOT NULL,
                    input_bound INTEGER NOT NULL,
                    output_bound INTEGER NOT NULL,
                    reserved_nusd INTEGER NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    charged_nusd INTEGER,
                    provider_request_id TEXT,
                    provider_model TEXT
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS deferred_formal_charges (
                    request_no INTEGER PRIMARY KEY REFERENCES requests(request_no),
                    deferred_hold_nusd INTEGER NOT NULL CHECK (deferred_hold_nusd > 0)
                )
                """
            )

    def defer_formal_charge(self, request_no: int) -> int:
        """Hold the full Standard model maximum for an unresolved formal request."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT phase, output_bound, charged_nusd, provider_model "
                "FROM requests WHERE request_no = ?",
                (request_no,),
            ).fetchone()
            if row is None or row[0] != "formal" or row[2] is not None:
                raise BudgetDenied("Only an unconfirmed formal generation can be deferred")
            if row[3] is not None:
                raise BudgetDenied("A recorded tariff mismatch cannot be deferred")
            output_bound = int(row[1])
            if not 0 < output_bound <= _MODEL_MAX_OUTPUT_TOKENS:
                raise BudgetDenied("The unconfirmed request has no supported output bound")
            hold = (
                _MODEL_MAX_INPUT_TOKENS * _LONG_INPUT_TOKEN_NUSD
                + output_bound * _LONG_OUTPUT_TOKEN_NUSD
            )
            other = db.execute(
                _COMMITTED_QUERY + " WHERE request_no <> ?", (request_no,)
            ).fetchone()[0]
            if other + hold > min(HARD_CAP_NUSD, SOFT_CAP_NUSD):
                raise BudgetDenied("No budget remains for the full unconfirmed-charge hold")
            db.execute(
                """
                INSERT INTO deferred_formal_charges (request_no, deferred_hold_nusd)
                VALUES (?, ?) ON CONFLICT(request_no) DO NOTHING
                """,
                (request_no, hold),
            )
        return hold

    def record_tariff_mismatch(
        self,
        reservation: Reservation,
        *,
        provider_request_id: str | None,
        provider_model: str,
    ) -> None:
        """Preserve response metadata so a known mismatch remains a hard stop."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """
                UPDATE requests SET provider_request_id = ?, provider_model = ?
                WHERE request_no = ? AND charged_nusd IS NULL
                """,
                (provider_request_id, provider_model, reservation.request_no),
            )

    def reserve(
        self,
        *,
        phase: Phase,
        run_id: str,
        case_id: str,
        counted_input_tokens: int,
        output_bound: int,
    ) -> Reservation:
        # Use the provider's complete multimodal input count and reserve room for
        # a small accounting variance while staying at Standard short-context rates.
        input_bound = counted_input_tokens + 128
        if counted_input_tokens <= 0 or input_bound > SHORT_CONTEXT_CEILING:
            raise BudgetDenied("Input falls outside the verified short-context tariff")
        if output_bound <= 0:
            raise BudgetDenied("A finite positive output limit is required")
        amount = token_cost_nusd(input_bound, output_bound)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            total, smoke, unknown = db.execute(
                """
                SELECT COALESCE(SUM(COALESCE(charged_nusd, deferred_hold_nusd, reserved_nusd)), 0),
                       COALESCE(SUM(CASE WHEN phase = 'smoke'
                           THEN COALESCE(charged_nusd, reserved_nusd) ELSE 0 END), 0),
                       COALESCE(SUM(
                           (charged_nusd IS NULL AND deferred_hold_nusd IS NULL)
                           OR charged_nusd > reserved_nusd
                           OR input_tokens > input_bound
                           OR output_tokens > output_bound
                       ), 0)
                FROM requests LEFT JOIN deferred_formal_charges USING(request_no)
                """
            ).fetchone()
            if unknown:
                raise BudgetDenied(UNSETTLED_REASON)
            if total + amount > min(HARD_CAP_NUSD, SOFT_CAP_NUSD):
                raise BudgetDenied("The request would pass the cumulative soft limit")
            if phase == "smoke" and smoke + amount > SMOKE_CAP_NUSD:
                raise BudgetDenied("The request would pass the smoke limit")
            cursor = db.execute(
                """
                INSERT INTO requests (
                  phase, run_id, case_id, counted_input_tokens, input_bound, output_bound,
                  reserved_nusd
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (phase, run_id, case_id, counted_input_tokens, input_bound, output_bound, amount),
            )
            assert cursor.lastrowid is not None
            request_no = cursor.lastrowid
        return Reservation(request_no, input_bound, output_bound)

    def settle(
        self,
        reservation: Reservation,
        *,
        input_tokens: int,
        output_tokens: int,
        provider_request_id: str | None,
        provider_model: str,
    ) -> None:
        if type(input_tokens) is not int or type(output_tokens) is not int:
            raise ValueError("Provider token usage must be integer counts")
        if input_tokens <= 0 or output_tokens < 0:
            raise ValueError("Provider returned invalid token usage")
        amount = token_cost_nusd(input_tokens, output_tokens)
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                """
                UPDATE requests
                SET input_tokens = ?, output_tokens = ?, charged_nusd = ?,
                    provider_request_id = ?, provider_model = ?
                WHERE request_no = ? AND charged_nusd IS NULL
                """,
                (
                    input_tokens,
                    output_tokens,
                    amount,
                    provider_request_id,
                    provider_model,
                    reservation.request_no,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("Reservation is missing or already settled")
        if input_tokens > reservation.input_bound or output_tokens > reservation.output_bound:
            raise RuntimeError("Provider usage exceeded the reserved bounds")

    def receipts(self) -> list[dict[str, int | str | None]]:
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute(
                    """
                    SELECT requests.*, deferred_hold_nusd
                    FROM requests LEFT JOIN deferred_formal_charges USING(request_no)
                    ORDER BY request_no
                    """
                )
            ]

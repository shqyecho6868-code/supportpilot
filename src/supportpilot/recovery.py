"""What really happened in a turn whose process died before it could record the reply.

"No reply" does not mean "nothing was done": the process may have died after a change. Two records survive
a crash: the turn's LangGraph checkpoint has every finished step with its tool results, and
``action_requests`` (``executor.py``) has every change, committed before it was sent. What the checkpoint
has not seen yet is taken from there.
"""

import datetime as dt
from dataclasses import dataclass
from typing import Any, Literal

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.errors import UndefinedTable
from psycopg_pool import AsyncConnectionPool

from supportpilot.actions import (
    AWAITING,
    NEVER_CONFIRMED,
    action_label,
    action_line,
    action_log,
    failed_reply,
    unfinished_reply,
)

# A confirmed turn whose last step was saved this recently may still be running: the model is writing
# the answer. Should it take longer, the finished answer replaces the record anyway.
MAY_BE_RUNNING = dt.timedelta(minutes=5)
_LONG_AGO = dt.datetime.min.replace(tzinfo=dt.UTC)


@dataclass(frozen=True)
class Outcome:
    status: Literal["completed", "failed", "awaiting_confirmation"]
    reply: str | None  # None: keep the stored text (the confirmation question)
    actions: list[str]


class TurnRecovery:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def outcome(self, turn_id: str, *, abandoned: bool, stopped: bool) -> Outcome:
        """``abandoned``: too old to be still running or to be confirmed. ``stopped``: the caller knows
        that no process is working on it."""
        values, saved_at = await self._checkpoint(turn_id)
        actions = await self._actions(turn_id)
        lines = action_log(values.get("messages") or [])
        for action in actions:
            label = action_label(action["tool"], action["args"])
            if not any(line.startswith(f"{label} ") for line in lines):
                lines.append(action_line(action))

        if values.get("reply"):
            return Outcome("completed", values["reply"], lines)
        if not values and not actions and not abandoned:
            return Outcome("awaiting_confirmation", None, [])
        asked = actions[-1] if actions and values.get("pending_action") else None
        if asked and asked["status"] == "pending_confirmation" and not abandoned:
            return Outcome("awaiting_confirmation", None, lines)
        if asked and asked["status"] in ("pending_confirmation", "expired", "superseded"):
            # The question was never answered: it stays as it was asked, with what became of it.
            return Outcome("failed", None, [line.replace(AWAITING, NEVER_CONFIRMED) for line in lines])
        last_step = max([saved_at, *(a["finished_at"] or a["started_at"] or _LONG_AGO for a in actions)])
        if stopped or dt.datetime.now(dt.UTC) - last_step > MAY_BE_RUNNING:
            return Outcome("failed", failed_reply(lines), lines)
        return Outcome("awaiting_confirmation", unfinished_reply(lines), lines)

    async def _actions(self, turn_id: str) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                # Tickets the executor opened for another action are part of that action's result.
                "SELECT * FROM action_requests WHERE turn_id = %s AND id NOT LIKE '%%:ticket' "
                "ORDER BY created_at, id",
                (turn_id,),
            )
            return await cur.fetchall()

    async def _checkpoint(self, turn_id: str) -> tuple[dict[str, Any], dt.datetime]:
        """The state after the last finished step, and when it was saved."""
        try:
            saved = await AsyncPostgresSaver(self._pool).aget_tuple({"configurable": {"thread_id": turn_id}})
        except UndefinedTable:  # no turn has ever run on this database
            return {}, _LONG_AGO
        if saved is None:
            return {}, _LONG_AGO
        return saved.checkpoint["channel_values"], dt.datetime.fromisoformat(saved.checkpoint["ts"])

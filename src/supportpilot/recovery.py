"""What really happened in a turn whose process died before it could record the reply.

"No reply" does not mean "nothing was done": the process may have died after a change. Two records
survive a crash: the turn's LangGraph checkpoint has every finished step with its tool results, and
``idempotency_keys`` is written in the same transaction as the change itself, so it also covers a
crash after the change but before the next checkpoint.

A ticket opened in the very step that was cut off is in neither (``create_ticket`` has no key yet).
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
    action_log,
    failed_reply,
    paused_action_log,
    unfinished_reply,
)

# A confirmed turn whose last step was saved this recently may still be running: the model is writing
# the answer. Should it take longer, the finished answer replaces the record anyway.
MAY_BE_RUNNING = dt.timedelta(minutes=5)


@dataclass(frozen=True)
class Outcome:
    status: Literal["completed", "failed", "awaiting_confirmation"]
    reply: str | None  # None: keep the stored text (the confirmation question)
    actions: list[str]


class TurnRecovery:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def applied(self, user_id: str, idempotency_key: str) -> dt.datetime | None:
        """When the change with this key was made; None if it was not."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT created_at FROM idempotency_keys WHERE user_id = %s AND key = %s",
                (user_id, idempotency_key),
            )
            row = await cur.fetchone()
        return row["created_at"] if row else None

    async def outcome(self, user_id: str, turn_id: str, *, abandoned: bool, stopped: bool) -> Outcome:
        """``abandoned``: too old to be still running or to be confirmed. ``stopped``: the caller knows
        that no process is working on it."""

        def broke_off(since: dt.datetime, actions: list[str]) -> Outcome:
            if stopped or dt.datetime.now(dt.UTC) - since > MAY_BE_RUNNING:
                return Outcome("failed", failed_reply(actions), actions)
            return Outcome("awaiting_confirmation", unfinished_reply(actions), actions)

        values, saved_at = await self._checkpoint(turn_id)
        if not values and not abandoned:
            return Outcome("awaiting_confirmation", None, [])
        if action := values.get("pending_action"):
            if applied_at := await self.applied(user_id, action["idempotency_key"]):
                return broke_off(applied_at, paused_action_log(values, "succeeded"))
            if not abandoned:
                return Outcome("awaiting_confirmation", None, paused_action_log(values, AWAITING))
            return Outcome("failed", None, paused_action_log(values, NEVER_CONFIRMED))
        actions = action_log(values.get("messages") or [])
        if values.get("reply"):
            return Outcome("completed", values["reply"], actions)
        return broke_off(saved_at, actions)

    async def _checkpoint(self, turn_id: str) -> tuple[dict[str, Any], dt.datetime]:
        """The state after the last finished step, and when it was saved."""
        nothing = {}, dt.datetime.min.replace(tzinfo=dt.UTC)
        try:
            saved = await AsyncPostgresSaver(self._pool).aget_tuple({"configurable": {"thread_id": turn_id}})
        except UndefinedTable:  # no turn has ever run on this database
            return nothing
        if saved is None:
            return nothing
        return saved.checkpoint["channel_values"], dt.datetime.fromisoformat(saved.checkpoint["ts"])

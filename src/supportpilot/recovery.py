"""What really happened in a turn whose process died before it could record the reply.

"No reply" does not mean "nothing was done": the process may have died after a change. Two records
survive a crash: the turn's LangGraph checkpoint has every finished step with its tool results, and
``idempotency_keys`` is written in the same transaction as the change itself, so it also covers a
crash after the change but before the next checkpoint.

A ticket opened in the very step that was cut off is in neither (``create_ticket`` has no key yet).
"""

from dataclasses import dataclass
from typing import Any, Literal

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.errors import UndefinedTable
from psycopg_pool import AsyncConnectionPool

from supportpilot.actions import AWAITING, NEVER_CONFIRMED, action_log, failed_reply, paused_action_log


@dataclass(frozen=True)
class Outcome:
    status: Literal["completed", "failed", "awaiting_confirmation"]
    reply: str | None  # None: keep the stored text (the confirmation question)
    actions: list[str]


class TurnRecovery:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool

    async def applied(self, user_id: str, idempotency_key: str) -> bool:
        """Whether the change with this key was made."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM idempotency_keys WHERE user_id = %s AND key = %s", (user_id, idempotency_key)
            )
            return await cur.fetchone() is not None

    async def outcome(self, user_id: str, turn_id: str, *, abandoned: bool) -> Outcome:
        """``abandoned``: too old to be still running or to be confirmed."""
        values = await self._checkpoint(turn_id)
        if not values and not abandoned:
            return Outcome("awaiting_confirmation", None, [])
        if action := values.get("pending_action"):
            if await self.applied(user_id, action["idempotency_key"]):
                actions = paused_action_log(values, "succeeded")
                return Outcome("failed", failed_reply(actions), actions)
            if not abandoned:
                return Outcome("awaiting_confirmation", None, paused_action_log(values, AWAITING))
            return Outcome("failed", None, paused_action_log(values, NEVER_CONFIRMED))
        actions = action_log(values.get("messages") or [])
        if values.get("reply"):
            return Outcome("completed", values["reply"], actions)
        return Outcome("failed", failed_reply(actions), actions)

    async def _checkpoint(self, turn_id: str) -> dict[str, Any]:
        try:
            saved = await AsyncPostgresSaver(self._pool).aget_tuple({"configurable": {"thread_id": turn_id}})
        except UndefinedTable:  # no turn has ever run on this database
            return {}
        return saved.checkpoint["channel_values"] if saved else {}

"""Long-term memory extraction once a conversation goes quiet.

``ConversationStore`` marks each active conversation as due some time after its last message. The
worker claims a due conversation, sends its new turns to mem0 in one call, and moves the
conversation's ``extracted_through`` position. Any number of API instances can run it:

* Claiming is a short transaction (``FOR UPDATE SKIP LOCKED``) that takes a lease. No row lock is held
  during the model call, so the customer can keep chatting meanwhile.
* The claim pins the batch (``batch_through``). If the worker dies, the lease expires and the same
  batch is claimed again. Memories carry the batch id, so if they were already written the retry only
  moves the position.
* A failure is retried with backoff and never dropped.

mem0 and our tables commit separately, so this is at-least-once plus that check, not a distributed
transaction: a mem0 call that outlives its lease could still be repeated.
"""

import asyncio
import datetime as dt
import logging
import uuid
from dataclasses import dataclass

from psycopg_pool import AsyncConnectionPool

from supportpilot.conversations import ConversationStore, Turn
from supportpilot.llm.usage import metered
from supportpilot.longterm import LongTermMemory, worth_remembering
from supportpilot.observability import get_tracer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Claim:
    session_id: str
    user_id: str
    lease_id: str
    after: int
    through: int | None  # set when a previous worker had already pinned the batch
    attempts: int
    claimed_at: dt.datetime


def exchange(turns: list[Turn]) -> list[dict[str, str]]:
    """Turns as chat messages, with the record of what really ran next to the reply."""
    messages = []
    for t in turns:
        reply = f"{t.reply}\n(Actions taken: {'; '.join(t.actions)})" if t.actions else t.reply
        messages.append({"role": "user", "content": t.user_text})
        if reply:
            messages.append({"role": "assistant", "content": reply})
    return messages


class IdleExtractor:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        store: ConversationStore,
        long_term: LongTermMemory,
        *,
        gate: str = "all",
        lease_seconds: float = 600,
        settle_seconds: float = 1200,
        max_turns: int = 20,
        poll_seconds: float = 60,
    ):
        self._pool = pool
        self._store = store
        self._long_term = long_term
        self._gate = gate
        self._lease = lease_seconds
        self._settle = settle_seconds
        self._max_turns = max_turns
        self._poll = poll_seconds
        self._wake = asyncio.Event()
        self._stopping = False

    # -- scheduling -------------------------------------------------------------------------------

    async def run(self) -> None:
        """Process due conversations until ``stop()``."""
        while not self._stopping:
            self._wake.clear()
            try:
                while not self._stopping and await self.run_once():
                    pass
            except Exception:  # noqa: BLE001 - e.g. the database is restarting; try again later
                log.warning("memory extraction worker failed; retrying", exc_info=True)
            if self._stopping:
                break
            try:
                await asyncio.wait_for(self._wake.wait(), self._poll)
            except TimeoutError:
                pass

    def stop(self) -> None:
        self._stopping = True
        self._wake.set()

    async def end_other_sessions(self, user_id: str, session_id: str) -> None:
        """The customer opened a new conversation: extract the earlier ones now instead of waiting."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE conversations SET extract_after = now() "
                "WHERE user_id = %s AND id <> %s AND extract_after > now() AND extraction_attempts = 0",
                (user_id, session_id),
            )
        if cur.rowcount:
            self._wake.set()

    # -- one batch --------------------------------------------------------------------------------

    async def run_once(self) -> bool:
        """Claim and process one due conversation. False if none is due."""
        claim = await self._claim()
        if claim is None:
            return False
        try:
            with (
                metered() as meter,
                get_tracer().trace(
                    "memory_extraction",
                    user_id=claim.user_id,
                    session_id=claim.session_id,
                    tags=["memory"],
                    metadata={"attempts": claim.attempts},
                ) as root,
            ):
                await self._process(claim)
                root.update(metadata={"cost_usd": round(meter.cost, 6), "tokens": meter.total_tokens})
        except Exception:  # noqa: BLE001
            delay = min(60 * 2**claim.attempts, 6 * 3600)
            log.warning(
                "memory extraction of %s failed; retry in %ds", claim.session_id, delay, exc_info=True
            )
            await self._release(claim, delay)
        return True

    async def _claim(self) -> Claim | None:
        lease_id = uuid.uuid4().hex
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE conversations SET lease_id = %s, lease_until = now() + make_interval(secs => %s)
                WHERE id = (
                    SELECT id FROM conversations
                    WHERE extract_after <= now() AND (lease_until IS NULL OR lease_until < now())
                    ORDER BY extract_after LIMIT 1 FOR UPDATE SKIP LOCKED)
                RETURNING id, user_id, extracted_through, batch_through, extraction_attempts,
                          now() AS claimed_at
                """,
                (lease_id, self._lease),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return Claim(
            session_id=row["id"],
            user_id=row["user_id"],
            lease_id=lease_id,
            after=row["extracted_through"],
            through=row["batch_through"],
            attempts=row["extraction_attempts"],
            claimed_at=row["claimed_at"],
        )

    async def _process(self, claim: Claim) -> None:
        turns = await self._store.turns_between(
            claim.session_id, after=claim.after, through=claim.through, limit=self._max_turns
        )
        if not turns:
            await self._nothing_finished(claim)
            return
        through = turns[-1].seq
        batch_id = f"{claim.session_id}:{through}"
        if claim.through is None:
            if not await self._pin(claim, through):
                return  # the lease was lost
        elif await self._long_term.has_batch(claim.user_id, batch_id):
            await self._finish(claim, through)  # written before the previous worker died
            return

        if self._gate == "all" or any(worth_remembering(t.user_text, t.actions) for t in turns):
            await self._long_term.remember(
                claim.user_id, exchange(turns), {"session_id": claim.session_id, "batch_id": batch_id}
            )
        if not await self._finish(claim, through) and await self._cleared_since(claim):
            # The customer deleted their memory while the model was reading: take it back out.
            await self._long_term.forget(claim.user_id, batch_id)

    async def _pin(self, claim: Claim, through: int) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE conversations SET batch_through = %s WHERE id = %s AND lease_id = %s",
                (through, claim.session_id, claim.lease_id),
            )
        return cur.rowcount == 1

    async def _finish(self, claim: Claim, through: int) -> bool:
        """Move the position; stay due if there are more turns. False if the lease was lost."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE conversations c SET
                    extracted_through = %(through)s, batch_through = NULL, extraction_attempts = 0,
                    lease_id = NULL, lease_until = NULL,
                    extract_after = CASE WHEN EXISTS (
                        SELECT 1 FROM messages m WHERE m.session_id = c.id AND m.turn_seq > %(through)s)
                        THEN extract_after END
                WHERE id = %(session)s AND lease_id = %(lease)s
                """,
                {"through": through, "session": claim.session_id, "lease": claim.lease_id},
            )
        return cur.rowcount == 1

    async def _nothing_finished(self, claim: Claim) -> None:
        """Nothing new, or the next turn is still open (e.g. waiting for a confirmation)."""
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE conversations c SET lease_id = NULL, lease_until = NULL,
                    extract_after = CASE WHEN EXISTS (
                        SELECT 1 FROM messages m
                        WHERE m.session_id = c.id AND m.turn_seq > c.extracted_through)
                        THEN GREATEST(extract_after, now() + make_interval(secs => %s)) END
                WHERE id = %s AND lease_id = %s
                """,
                (min(self._settle, 300), claim.session_id, claim.lease_id),
            )

    async def _release(self, claim: Claim, delay: float) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE conversations SET lease_id = NULL, lease_until = NULL, "
                "extraction_attempts = extraction_attempts + 1, "
                "extract_after = GREATEST(extract_after, now() + make_interval(secs => %s)) "
                "WHERE id = %s AND lease_id = %s",
                (delay, claim.session_id, claim.lease_id),
            )

    async def _cleared_since(self, claim: Claim) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM customer_profiles WHERE user_id = %s AND cleared_at >= %s",
                (claim.user_id, claim.claimed_at),
            )
            return await cur.fetchone() is not None

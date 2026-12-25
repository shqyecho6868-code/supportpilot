"""Long-term memory extraction once a conversation goes quiet.

``ConversationStore`` marks each active conversation as due some time after its last message. The
worker claims a due conversation, sends its new turns to mem0 in one call, and moves the
conversation's ``extracted_through`` position. Any number of API instances can run it:

* Claiming is a short transaction (``FOR UPDATE SKIP LOCKED``) that takes a lease. No row lock is held
  during the model call, so the customer can keep chatting meanwhile.
* The claim pins the batch (``batch_through``). If the worker dies, the lease expires and the same
  batch is claimed again. Memories carry the batch id, so if they were already written the retry only
  moves the position.
* A failure is retried with backoff, for as long as it takes. A crash backs off too: every claim
  counts as an attempt and later leases are longer.
* An answer the model cut off or refused is different: the same batch would probably fail again, and
  each try costs money. The next batch is half the size, until the turn that causes it is alone. After
  ``MAX_UNUSABLE`` such answers in a row that one turn is skipped with an error in the log, so it cannot
  hold up everything said after it.

mem0 and our tables commit separately, so this is at-least-once plus that check, not a distributed
transaction: a mem0 call that outlives its lease could still be repeated.
"""

import asyncio
import datetime as dt
import itertools
import logging
import uuid
from dataclasses import dataclass

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from supportpilot.conversations import ConversationStore, Turn
from supportpilot.llm.usage import metered
from supportpilot.longterm import LongTermMemory, UnusableExtraction, worth_remembering
from supportpilot.observability import get_tracer

log = logging.getLogger(__name__)

MAX_UNUSABLE = 6


@dataclass(frozen=True)
class Claim:
    session_id: str
    user_id: str
    lease_id: str
    after: int
    through: int | None  # set when a previous worker had already pinned the batch
    attempts: int  # earlier attempts at this batch
    unusable: int  # unusable answers since the position last moved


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
                # Locked in id order, like CustomerProfiles.clear: any other order could deadlock with it.
                "UPDATE conversations SET extract_after = now() WHERE id IN ("
                "SELECT id FROM conversations WHERE user_id = %s AND id <> %s AND extract_after > now() "
                "AND extraction_attempts = 0 ORDER BY id FOR UPDATE)",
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
        except Exception as exc:  # noqa: BLE001
            delay = min(60 * 2**claim.attempts, 6 * 3600)
            log.warning(
                "memory extraction of %s failed; retry in %ds", claim.session_id, delay, exc_info=True
            )
            await self._release(claim, delay, unusable=_unusable(exc))
        return True

    async def _claim(self) -> Claim | None:
        lease_id = uuid.uuid4().hex
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE conversations SET lease_id = %s, extraction_attempts = extraction_attempts + 1,
                    lease_until = now() + make_interval(secs => %s * 2 ^ LEAST(extraction_attempts, 6))
                WHERE id = (
                    SELECT id FROM conversations
                    WHERE extract_after <= now() AND (lease_until IS NULL OR lease_until < now())
                    ORDER BY extract_after LIMIT 1 FOR UPDATE SKIP LOCKED)
                RETURNING id, user_id, extracted_through, batch_through, extraction_attempts, unusable_answers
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
            attempts=row["extraction_attempts"] - 1,
            unusable=row["unusable_answers"],
        )

    async def _process(self, claim: Claim) -> None:
        limit = max(1, self._max_turns >> claim.unusable)
        turns = await self._store.turns_between(
            claim.session_id, after=claim.after, through=claim.through, limit=limit
        )
        if not turns:
            await self._nothing_finished(claim)
            return
        # One day at a time: memories carry the day they were said, and the newer date wins.
        day = turns[0].created_at.astimezone(dt.UTC).date()
        turns = list(itertools.takewhile(lambda t: t.created_at.astimezone(dt.UTC).date() == day, turns))
        through = turns[-1].seq
        batch_id = f"{claim.session_id}:{through}"
        if claim.through is None:
            if not await self._pin(claim, through):
                return  # the lease was lost
        elif await self._long_term.has_batch(claim.user_id, batch_id):
            await self._finish(claim, through)  # written before the previous worker died
            return

        cleared_at = await self._cleared_at(claim)
        # Said before the customer deleted their memory (a deletion can race with a message).
        kept = [t for t in turns if cleared_at is None or t.created_at > cleared_at]
        if kept and (self._gate == "all" or any(worth_remembering(t.user_text, t.actions) for t in kept)):
            try:
                await self._long_term.remember(
                    claim.user_id,
                    exchange(kept),
                    {
                        "session_id": claim.session_id,
                        "batch_id": batch_id,
                        "created_at": kept[-1].created_at.astimezone(dt.UTC).isoformat(),
                    },
                )
            except Exception as exc:
                if not (_unusable(exc) and len(turns) == 1 and claim.unusable + 1 >= MAX_UNUSABLE):
                    raise
                log.error(
                    "no usable extraction of %s turn %s; skipped", claim.session_id, through, exc_info=True
                )
            finally:
                # Deleted while the model was reading: take it back out, even if mem0 failed half-way.
                if await self._cleared_at(claim) != cleared_at:
                    await self._long_term.forget(claim.user_id, batch_id)
        await self._finish(claim, through)

    async def _pin(self, claim: Claim, through: int) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE conversations SET batch_through = %s WHERE id = %s AND lease_id = %s",
                (through, claim.session_id, claim.lease_id),
            )
        return cur.rowcount == 1

    async def _finish(self, claim: Claim, through: int) -> None:
        """Move the position; stay due if there are more turns."""
        async with self._pool.connection() as conn, conn.transaction():
            # Lock first, look second: a turn being written meanwhile must be seen.
            if not await self._lock(conn, claim):
                return
            await conn.execute(
                """
                UPDATE conversations c SET
                    extracted_through = %(through)s, batch_through = NULL, extraction_attempts = 0,
                    unusable_answers = 0, lease_id = NULL, lease_until = NULL,
                    extract_after = CASE WHEN EXISTS (
                        SELECT 1 FROM messages m WHERE m.session_id = c.id AND m.turn_seq > %(through)s)
                        THEN extract_after END
                WHERE id = %(session)s
                """,
                {"through": through, "session": claim.session_id},
            )

    async def _nothing_finished(self, claim: Claim) -> None:
        """Nothing new, or the next turn is still open (e.g. waiting for a confirmation)."""
        async with self._pool.connection() as conn, conn.transaction():
            if not await self._lock(conn, claim):
                return
            await conn.execute(
                """
                UPDATE conversations c SET lease_id = NULL, lease_until = NULL, extraction_attempts = 0,
                    extract_after = CASE WHEN EXISTS (
                        SELECT 1 FROM messages m
                        WHERE m.session_id = c.id AND m.turn_seq > c.extracted_through)
                        THEN GREATEST(extract_after, now() + make_interval(secs => %s)) END
                WHERE id = %s
                """,
                (min(self._settle, 300), claim.session_id),
            )

    @staticmethod
    async def _lock(conn: AsyncConnection, claim: Claim) -> bool:
        """Lock the conversation; False if the lease is no longer ours."""
        cur = await conn.execute(
            "SELECT 1 FROM conversations WHERE id = %s AND lease_id = %s FOR UPDATE",
            (claim.session_id, claim.lease_id),
        )
        return await cur.fetchone() is not None

    async def _release(self, claim: Claim, delay: float, *, unusable: bool) -> None:
        """Give the batch back, due again after ``delay`` seconds.

        After an unusable answer the batch is unpinned, so that the next one can be smaller. That is
        safe: such an answer is rejected before mem0 stores anything."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE conversations SET lease_id = NULL, lease_until = NULL, "
                # A customer who wrote meanwhile has reset the attempts: then keep the new schedule.
                "extract_after = CASE WHEN extraction_attempts = 0 THEN extract_after "
                "ELSE GREATEST(extract_after, now()) + make_interval(secs => %(delay)s) END, "
                "batch_through = CASE WHEN %(unusable)s THEN NULL ELSE batch_through END, "
                "unusable_answers = unusable_answers + %(unusable)s::int "
                "WHERE id = %(session)s AND lease_id = %(lease)s",
                {
                    "delay": delay,
                    "unusable": unusable,
                    "session": claim.session_id,
                    "lease": claim.lease_id,
                },
            )

    async def _cleared_at(self, claim: Claim) -> dt.datetime | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT cleared_at FROM customer_profiles WHERE user_id = %s", (claim.user_id,)
            )
            row = await cur.fetchone()
        return row["cleared_at"] if row else None


def _unusable(exc: BaseException | None) -> bool:
    """Whether the model answered unusably; mem0 wraps the error it re-raises."""
    while exc is not None:
        if isinstance(exc, UnusableExtraction):
            return True
        exc = exc.__cause__
    return False

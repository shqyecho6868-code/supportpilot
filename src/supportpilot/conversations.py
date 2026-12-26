"""Conversations in Postgres: the source of truth for what was said.

* The customer's message is written before any model call, so a failure cannot lose it.
* A turn has at most one reply row. A turn paused for confirmation writes it as
  ``awaiting_confirmation``; approving, rejecting or expiring replaces it (same ``turn_id``).
* A turn cut off by a crash gets its reply row from what survived (``recovery.py``) before anything
  reads it, so the history and the memory built from it say what was really done.
* Every read and write is scoped by the signed-in customer. A session id belongs to whoever used it
  first, for good.
* Nothing here is trimmed: the model sees a window (``memory.py``), the customer can read it all.

Turns are ordered by ``turn_seq``, the id of the customer's message. Writers lock the conversation
row first, so within one conversation ids are committed in order and a "covered through" position
(summary, extraction) can never skip a turn that commits late.
"""

import datetime as dt
import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from psycopg import AsyncConnection
from psycopg.types.json import Json
from psycopg_pool import AsyncConnectionPool

from supportpilot.actions import FAILED_REPLY, being_checked, changes_made, resolve_lines
from supportpilot.db import as_customer
from supportpilot.recovery import Outcome, TurnRecovery

log = logging.getLogger(__name__)

ReplyStatus = Literal["completed", "awaiting_confirmation", "failed"]

NO_REPLY = "(No reply was sent to this message.)"


class SessionOwnershipError(Exception):
    pass


@dataclass(frozen=True)
class Window:
    """What the next turn sees: a summary of the older turns and the recent messages in full."""

    version: int
    summary: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class StartedTurn:
    seq: int
    version: int  # the conversation's version just before this turn
    created: bool  # this turn opened the conversation


@dataclass(frozen=True)
class Turn:
    """A finished turn, as the summarizer and the memory jobs read it."""

    seq: int
    turn_id: str
    user_text: str
    reply: str
    actions: list[str]
    created_at: dt.datetime


def _clean(text: str) -> str:
    return text.replace("\x00", "")  # Postgres text cannot hold NUL


# A turn whose reply can still change must not be summarized or extracted yet. One left waiting or cut
# off by a crash is given its final record by _recover, which every reader of these turns runs first.
_TURNS = """
SELECT u.turn_seq, u.turn_id, u.content AS user_text, u.created_at,
       COALESCE(a.content, '') AS reply, COALESCE(a.actions, '[]') AS actions,
       COALESCE(a.status IN ('completed', 'failed'), FALSE) AND NOT EXISTS (
           -- The result of a change is still being looked up, or is known but not in the text yet. After
           -- an hour, go on without it; resolve_actions corrects a summary that was made meanwhile.
           SELECT 1 FROM action_requests r WHERE r.turn_id = u.turn_id
           AND (r.status IN ('executing', 'unknown') OR r.announce)
           AND r.created_at > now() - interval '1 hour') AS settled
FROM messages u
LEFT JOIN messages a ON a.turn_id = u.turn_id AND a.role = 'assistant'
WHERE u.role = 'user'
"""


def _settled_prefix(rows: list[dict[str, Any]]) -> list[Turn]:
    turns = []
    for r in rows:
        if not r["settled"]:
            break
        turns.append(
            Turn(r["turn_seq"], r["turn_id"], r["user_text"], r["reply"], r["actions"], r["created_at"])
        )
    return turns


async def _with_known_results(
    conn: AsyncConnection, turn_id: str, text: str | None, actions: list[str]
) -> tuple[str | None, list[str]]:
    """Replace "unknown" in a turn's log by results known by now, and say so at the end of the reply.

    Runs under the conversation's lock, as does everything that writes a reply, so a result that arrives
    while the reply is being written is not lost."""
    if not being_checked(actions):
        return text, actions
    cur = await conn.execute(
        "SELECT * FROM action_requests WHERE turn_id = %s AND status IN ('succeeded', 'failed') "
        "ORDER BY finished_at",
        (turn_id,),
    )
    for action in await cur.fetchall():
        resolved = resolve_lines(actions, action)
        if resolved != actions:
            actions = resolved
            if text is not None:
                text = f"{text}\n\n[Update: {action['summary']}.]"
    return text, actions


class ConversationStore:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        *,
        window_limit: int = 60,
        settle_seconds: float = 1200,
        extract_idle_seconds: float | None = None,
    ):
        """``settle_seconds``: age at which a turn without a final reply cannot be running or be confirmed
        any more. ``extract_idle_seconds``: schedule memory extraction this long after the last activity
        (None: do not schedule it)."""
        self._pool = pool
        self._limit = window_limit
        self._settle = settle_seconds
        self._idle = extract_idle_seconds
        self._recovery = TurnRecovery(pool)

    # -- writing turns ----------------------------------------------------------------------------

    async def begin_turn(self, session_id: str, user_id: str, turn_id: str, text: str) -> StartedTurn:
        """Record the customer's message. Raises SessionOwnershipError for someone else's session."""
        await self._recover(user_id, session_id)
        async with self._pool.connection() as conn, conn.transaction():
            # Two first messages at once: ON CONFLICT covers the primary key, not the second unique index.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", (session_id,))
            cur = await conn.execute(
                """
                INSERT INTO conversations AS c (id, user_id, version, extract_after)
                VALUES (%(session)s, %(user)s, 1, now() + make_interval(secs => %(idle)s))
                ON CONFLICT (id) DO UPDATE SET
                    version = c.version + 1,
                    last_active_at = now(),
                    extract_after = EXCLUDED.extract_after,
                    extraction_attempts = 0
                WHERE c.user_id = EXCLUDED.user_id
                RETURNING version, (xmax = 0) AS created
                """,
                {"session": session_id, "user": user_id, "idle": self._idle},
            )
            row = await cur.fetchone()
            if row is None:
                raise SessionOwnershipError(session_id)
            cur = await conn.execute(
                """
                INSERT INTO messages (id, session_id, user_id, turn_id, turn_seq, role, content, status)
                SELECT n, %s, %s, %s, n, 'user', %s, 'received'
                FROM nextval(pg_get_serial_sequence('messages', 'id')) AS n
                RETURNING turn_seq
                """,
                (session_id, user_id, turn_id, _clean(text)),
            )
            seq = (await cur.fetchone())["turn_seq"]
        return StartedTurn(seq=seq, version=row["version"] - 1, created=row["created"])

    async def record_reply(
        self, session_id: str, turn_id: str, text: str, actions: list[str], status: ReplyStatus
    ) -> bool:
        """Write or replace the turn's reply. A completed reply is never replaced by a lesser one.

        Returns False if the turn is unknown (started before conversations were stored).
        """
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                UPDATE conversations SET version = version + 1, last_active_at = now(),
                    extract_after = COALESCE(now() + make_interval(secs => %s), extract_after)
                WHERE id = %s
                """,
                (self._idle, session_id),
            )
            text, actions = await _with_known_results(conn, turn_id, text, actions)
            cur = await conn.execute(
                """
                INSERT INTO messages AS m
                    (session_id, user_id, turn_id, turn_seq, role, content, actions, status)
                SELECT session_id, user_id, turn_id, turn_seq, 'assistant', %s, %s, %s
                FROM messages WHERE session_id = %s AND turn_id = %s AND role = 'user'
                ON CONFLICT (turn_id, role) DO UPDATE SET
                    content = EXCLUDED.content, actions = EXCLUDED.actions, status = EXCLUDED.status,
                    updated_at = now()
                WHERE m.status <> 'completed' OR EXCLUDED.status = 'completed'
                """,
                (_clean(text), Json([_clean(a) for a in actions]), status, session_id, turn_id),
            )
            if cur.rowcount:
                return True
            cur = await conn.execute(
                "SELECT 1 FROM messages WHERE session_id = %s AND turn_id = %s", (session_id, turn_id)
            )
            return await cur.fetchone() is not None

    # -- turns cut off by a crash -----------------------------------------------------------------

    async def _recover(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
        *,
        stopped: bool = False,
    ) -> None:
        """Give turns that ended without a final reply a true record. Best effort: a turn that cannot
        be recovered now stays open, and nothing is built on it."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM (
                    SELECT u.user_id, u.session_id, u.turn_id, a.status, a.actions,
                           COALESCE(a.updated_at, u.created_at) < now() - make_interval(secs => %(settle)s)
                               AS abandoned
                    FROM messages u LEFT JOIN messages a ON a.turn_id = u.turn_id AND a.role = 'assistant'
                    WHERE u.role = 'user' AND (a.status IS NULL OR a.status = 'awaiting_confirmation')
                      AND (%(user)s::text IS NULL OR u.user_id = %(user)s)
                      AND (%(session)s::text IS NULL OR u.session_id = %(session)s)
                      AND (%(turn)s::text IS NULL OR u.turn_id = %(turn)s)
                    ORDER BY u.turn_seq) t
                -- A turn without any reply row may simply be running; one that was paused is checked
                -- at any age, because its confirmation may have been carried out.
                WHERE status IS NOT NULL OR abandoned
                """,
                {"settle": self._settle, "user": user_id, "session": session_id, "turn": turn_id},
            )
            rows = await cur.fetchall()
        for row in rows:
            try:
                await self._recover_turn(row, stopped)
            except Exception:  # noqa: BLE001
                log.warning("could not recover turn %s", row["turn_id"], exc_info=True)

    async def _recover_turn(self, row: dict[str, Any], stopped: bool) -> None:
        found = await self._recovery.outcome(
            row["user_id"], row["turn_id"], abandoned=row["abandoned"], stopped=stopped
        )
        if found.status == "awaiting_confirmation" and (not found.reply or found.actions == row["actions"]):
            return
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT 1 FROM conversations WHERE id = %s FOR UPDATE", (row["session_id"],))
            reply, actions = await _with_known_results(conn, row["turn_id"], found.reply, found.actions)
            cur = await conn.execute(
                """
                INSERT INTO messages AS m
                    (session_id, user_id, turn_id, turn_seq, role, content, actions, status)
                SELECT session_id, user_id, turn_id, turn_seq, 'assistant', COALESCE(%(reply)s, %(none)s),
                       %(actions)s, %(status)s
                FROM messages WHERE turn_id = %(turn)s AND role = 'user'
                ON CONFLICT (turn_id, role) DO UPDATE SET
                    content = COALESCE(%(reply)s, m.content), actions = EXCLUDED.actions,
                    status = EXCLUDED.status,
                    updated_at = CASE WHEN EXCLUDED.status = m.status THEN m.updated_at ELSE now() END
                WHERE m.status = 'awaiting_confirmation'
                """,
                {
                    "reply": reply and _clean(reply),
                    "none": FAILED_REPLY,
                    "actions": Json([_clean(a) for a in actions]),
                    "status": found.status,
                    "turn": row["turn_id"],
                },
            )
            if cur.rowcount:
                # Only the version: the customer did nothing, so the activity times stay.
                await conn.execute(
                    "UPDATE conversations SET version = version + 1 WHERE id = %s", (row["session_id"],)
                )

    async def what_happened(self, user_id: str, turn_id: str) -> Outcome:
        """The true state of a turn that this process has just given up."""
        return await self._recovery.outcome(user_id, turn_id, abandoned=False, stopped=True)

    async def resolve_actions(self, turn_id: str) -> None:
        """The result of a change became known: correct the turn that said it was still being checked."""
        async with self._pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT c.id FROM conversations c JOIN messages m ON m.session_id = c.id "
                "WHERE m.turn_id = %s AND m.role = 'user' FOR UPDATE OF c",
                (turn_id,),
            )
            if (conversation := await cur.fetchone()) is None:
                return
            cur = await conn.execute(
                "SELECT content, actions, turn_seq FROM messages WHERE turn_id = %s AND role = 'assistant'",
                (turn_id,),
            )
            reply = await cur.fetchone()
            if reply is None:
                return  # not recorded yet; whoever records it looks up the results as well
            text, actions = await _with_known_results(conn, turn_id, reply["content"], reply["actions"])
            if actions == reply["actions"]:
                return
            await conn.execute(
                "UPDATE messages SET content = %s, actions = %s, updated_at = now() "
                "WHERE turn_id = %s AND role = 'assistant'",
                (text, Json(actions), turn_id),
            )
            # A summary that already covers the turn says "unknown": the model no longer sees the message.
            await conn.execute(
                "UPDATE conversation_summaries SET content = content || %s, updated_at = now() "
                "WHERE session_id = %s AND covered_through >= %s",
                (text.removeprefix(reply["content"]), conversation["id"], reply["turn_seq"]),
            )
            await conn.execute(
                "UPDATE conversations SET version = version + 1 WHERE id = %s", (conversation["id"],)
            )

    async def interrupted_change(self, user_id: str, turn_id: str) -> str | None:
        """The stored reply of a turn that sent its change but broke off before answering. The caller
        holds the turn's confirmation lock, so nothing else is working on it."""
        await self._recover(user_id, turn_id=turn_id, stopped=True)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT content, actions FROM messages WHERE turn_id = %s AND user_id = %s "
                "AND role = 'assistant' AND status = 'failed'",
                (turn_id, user_id),
            )
            row = await cur.fetchone()
        if row and (changes_made(row["actions"]) or being_checked(row["actions"])):
            return row["content"]
        return None

    async def mark_extracted(self, session_id: str, turn_id: str) -> None:
        """Per-turn extraction has read this turn: idle extraction must not read it again."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE conversations c SET extracted_through = GREATEST(c.extracted_through, m.turn_seq) "
                "FROM messages m WHERE c.id = %s AND m.turn_id = %s AND m.role = 'user'",
                (session_id, turn_id),
            )

    # -- the model's window -----------------------------------------------------------------------

    async def window(self, session_id: str, *, before: int | None = None) -> Window:
        """The summary and every message it does not cover (newest ``window_limit`` at most)."""
        async with self._pool.connection() as conn, conn.transaction():
            # One snapshot, so the version matches the messages exactly.
            await conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cur = await conn.execute(
                "SELECT c.version, s.content, COALESCE(s.covered_through, 0) AS covered FROM conversations c "
                "LEFT JOIN conversation_summaries s ON s.session_id = c.id WHERE c.id = %s",
                (session_id,),
            )
            head = await cur.fetchone()
            if head is None:
                return Window(version=0)
            cur = await conn.execute(
                "SELECT turn_id, role, content, actions FROM messages "
                "WHERE session_id = %s AND turn_seq > %s AND (%s::bigint IS NULL OR turn_seq < %s) "
                "ORDER BY turn_seq DESC, role ASC LIMIT %s",
                (session_id, head["covered"], before, before, self._limit),
            )
            rows = list(reversed(await cur.fetchall()))
        messages: list[dict[str, Any]] = []
        for i, r in enumerate(rows):
            entry = {"role": r["role"], "content": r["content"], "turn_id": r["turn_id"]}
            if r["actions"]:
                entry["actions"] = r["actions"]
            messages.append(entry)
            answered = i + 1 < len(rows) and rows[i + 1]["turn_id"] == r["turn_id"]
            if r["role"] == "user" and not answered:
                messages.append({"role": "assistant", "content": NO_REPLY, "turn_id": r["turn_id"]})
        return Window(version=head["version"], summary=head["content"], messages=messages)

    # -- rolling summary --------------------------------------------------------------------------

    async def summary_state(self, session_id: str) -> tuple[str | None, int, list[Turn], int, int]:
        """(summary, covered_through, finished turns after it, number of turns after it, number of
        turns to wait for after a failure)."""
        await self._recover(session_id=session_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT s.content, COALESCE(s.covered_through, 0) AS covered_through, "
                "c.summary_retry_turns FROM conversations c "
                "LEFT JOIN conversation_summaries s ON s.session_id = c.id WHERE c.id = %s",
                (session_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None, 0, [], 0, 0
            cur = await conn.execute(
                _TURNS + "AND u.session_id = %(session)s AND u.turn_seq > %(after)s ORDER BY u.turn_seq",
                {"session": session_id, "after": row["covered_through"]},
            )
            rows = await cur.fetchall()
        return (
            row["content"],
            row["covered_through"],
            _settled_prefix(rows),
            len(rows),
            row["summary_retry_turns"],
        )

    async def postpone_summary(self, session_id: str, turns: int) -> None:
        """Do not summarize again before ``turns`` turns are uncovered (reset by a saved summary)."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE conversations SET summary_retry_turns = %s WHERE id = %s", (turns, session_id)
            )

    async def save_summary(self, session_id: str, content: str, *, expected: int, through: int) -> bool:
        """Replace the summary only if it still covers ``expected``; False if another run got there first."""
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("SELECT 1 FROM conversations WHERE id = %s FOR UPDATE", (session_id,))
            cur = await conn.execute(
                """
                INSERT INTO conversation_summaries AS s (session_id, covered_through, content)
                SELECT %(session)s, %(through)s, %(content)s
                WHERE %(expected)s = 0
                   OR EXISTS (SELECT 1 FROM conversation_summaries WHERE session_id = %(session)s)
                ON CONFLICT (session_id) DO UPDATE SET
                    covered_through = EXCLUDED.covered_through, content = EXCLUDED.content, updated_at = now()
                WHERE s.covered_through = %(expected)s
                """,
                {
                    "session": session_id,
                    "through": through,
                    "content": _clean(content),
                    "expected": expected,
                },
            )
            if not cur.rowcount:
                return False
            await conn.execute(
                "UPDATE conversations SET version = version + 1, summary_retry_turns = 0 WHERE id = %s",
                (session_id,),
            )
        return True

    # -- history for the customer -----------------------------------------------------------------

    async def list_sessions(
        self, user_id: str, *, limit: int, before: tuple[dt.datetime, str] | None = None
    ) -> list[dict[str, Any]]:
        """The customer's conversations, most recent first."""
        at, sid = before or (None, None)
        async with as_customer(self._pool, user_id) as conn:
            cur = await conn.execute(
                """
                SELECT c.id AS session_id, c.created_at, c.last_active_at,
                       (SELECT left(content, 120) FROM messages m
                        WHERE m.session_id = c.id AND m.role = 'user' ORDER BY m.turn_seq LIMIT 1) AS title,
                       (SELECT count(*) FROM messages m WHERE m.session_id = c.id) AS message_count
                FROM conversations c
                WHERE c.user_id = %s
                  AND (%s::timestamptz IS NULL OR (c.last_active_at, c.id) < (%s::timestamptz, %s::text))
                ORDER BY c.last_active_at DESC, c.id DESC LIMIT %s
                """,
                (user_id, at, at, sid, limit),
            )
            return await cur.fetchall()

    async def messages_page(
        self, user_id: str, session_id: str, *, turns: int, before: int | None = None
    ) -> list[dict[str, Any]] | None:
        """The last ``turns`` turns before ``before``, oldest first. None if it is not theirs."""
        await self._recover(user_id, session_id)
        async with as_customer(self._pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT 1 FROM conversations WHERE id = %s AND user_id = %s", (session_id, user_id)
            )
            if await cur.fetchone() is None:
                return None
            cur = await conn.execute(
                """
                SELECT id, turn_id, turn_seq, role, content, actions, status, created_at FROM messages
                WHERE session_id = %(session)s AND user_id = %(user)s AND turn_seq IN (
                    SELECT turn_seq FROM messages
                    WHERE session_id = %(session)s AND user_id = %(user)s AND role = 'user'
                      AND (%(before)s::bigint IS NULL OR turn_seq < %(before)s)
                    ORDER BY turn_seq DESC LIMIT %(turns)s)
                ORDER BY turn_seq, role DESC
                """,
                {"session": session_id, "user": user_id, "before": before, "turns": turns},
            )
            return await cur.fetchall()

    async def turn(self, user_id: str, turn_id: str) -> dict[str, Any] | None:
        """One turn of this customer: its conversation, and the reply and its status if there is one."""
        async with as_customer(self._pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT u.session_id, a.content AS reply, a.status FROM messages u "
                "LEFT JOIN messages a ON a.turn_id = u.turn_id AND a.role = 'assistant' "
                "WHERE u.turn_id = %s AND u.role = 'user' AND u.user_id = %s",
                (turn_id, user_id),
            )
            return await cur.fetchone()

    async def search(
        self, user_id: str, query: str, *, limit: int, before: int | None = None
    ) -> list[dict[str, Any]]:
        """Full-text search over the customer's own messages, newest first."""
        async with as_customer(self._pool, user_id) as conn:
            cur = await conn.execute(
                """
                SELECT id, session_id, turn_seq, role, content, created_at FROM messages
                WHERE user_id = %s
                  AND to_tsvector('english', content) @@ websearch_to_tsquery('english', %s)
                  AND (%s::bigint IS NULL OR id < %s)
                ORDER BY id DESC LIMIT %s
                """,
                (user_id, _clean(query), before, before, limit),
            )
            return await cur.fetchall()

    # -- turns for the memory jobs ----------------------------------------------------------------

    async def turns_between(
        self, session_id: str, *, after: int, through: int | None = None, limit: int | None = None
    ) -> list[Turn]:
        """Finished turns after ``after``, stopping at the first one that is still open."""
        await self._recover(session_id=session_id)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                _TURNS + "AND u.session_id = %(session)s AND u.turn_seq > %(after)s "
                "AND (%(through)s::bigint IS NULL OR u.turn_seq <= %(through)s) "
                "ORDER BY u.turn_seq LIMIT %(limit)s",
                {"session": session_id, "after": after, "through": through, "limit": limit},
            )
            return _settled_prefix(await cur.fetchall())

    async def turns_on(self, user_id: str, day: dt.date) -> list[Turn] | None:
        """The customer's turns on a UTC day (after a memory reset). None while one is still open."""
        await self._recover(user_id)
        start = dt.datetime.combine(day, dt.time(), dt.UTC)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                _TURNS + "AND u.user_id = %(user)s AND u.created_at >= %(start)s AND u.created_at < %(end)s "
                "AND u.created_at > COALESCE((SELECT cleared_at FROM customer_profiles p "
                "WHERE p.user_id = %(user)s), '-infinity') ORDER BY u.turn_seq",
                {"user": user_id, "start": start, "end": start + dt.timedelta(days=1)},
            )
            rows = await cur.fetchall()
        turns = _settled_prefix(rows)
        return turns if len(turns) == len(rows) else None

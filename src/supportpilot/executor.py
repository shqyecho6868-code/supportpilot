"""The executor: every change the assistant makes goes through here, one row per action.

    propose()        policy decides: ask the customer, or refuse, or hand it to a human
    confirm()        the customer's answer; an approved action is checked again and carried out
    run()            a change that needs no question (a support ticket)
    reconcile_once() finds out what became of actions whose result is not known

Rules that keep a refund from being made twice, whatever crashes or times out:

* The action's id is the idempotency key, for the tool and for the payment provider. Every repetition
  of an action, by whoever, uses the same key.
* ``executing`` is committed before the request is sent. A process that dies leaves a row that says so.
* A request that was sent and not answered is ``unknown``, never ``failed``. The customer is told that it
  is being checked. Only a request that never left, or a clear "no", is ``failed``.
* "The provider does not know this key" does not prove that nothing happened: the request may still be
  on its way. So the action is sent again with the same key instead of being given up and asked anew.
* All decisions about one customer are made under one lock, so two confirmations at the same moment
  cannot both pass the limits. A unique index allows one refund per order even without that lock.

What cannot be settled within a few minutes goes to a human, with the key to look for.
"""

import asyncio
import datetime as dt
import json
import logging
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from psycopg import AsyncConnection
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from supportpilot.conversations import ConversationStore
from supportpilot.observability import get_tracer
from supportpilot.policy import Decision
from supportpilot.remote import RemoteError
from supportpilot.tools import TOOLS, ToolGateway, ToolResult

log = logging.getLogger(__name__)

Action = dict[str, Any]  # a row of action_requests
OPEN = ("executing", "unknown")

DECLINED_RESULT = (
    "The customer declined this change at the confirmation step. Nothing was changed. "
    "Do not retry unless the customer asks again."
)
EXPIRED_RESULT = (
    "The confirmation request expired before the customer answered. Nothing was changed. "
    "Tell the customer they can ask again if they still want the change."
)
SUPERSEDED_RESULT = (
    "The customer made a newer request that replaced this one. Nothing was changed by this one."
)
UNKNOWN_RESULT = (
    "The request was sent, but the other system has not confirmed it. It may or may not have been carried "
    "out; the system keeps checking and updates this conversation. Tell the customer exactly that: the "
    "result is being checked and they do not need to ask again. Do not say that it succeeded or failed."
)


@dataclass(frozen=True)
class Outcome:
    """What a tool, or a look at the provider's books, says about an action."""

    status: Literal["succeeded", "failed", "unknown"]
    result: dict[str, Any] | None = None
    code: str | None = None
    message: str | None = None


class Handler(Protocol):
    """What the executor has to know about one kind of change."""

    def target(self, args: dict[str, Any]) -> str: ...

    async def gather(self, user_id: str, args: dict[str, Any]) -> Any:
        """Facts from other systems. Called without any lock or transaction."""
        ...

    async def decide(self, conn: AsyncConnection, action: Action, facts: Any) -> Decision:
        """The policy's decision; reads our own tables under the customer's lock."""
        ...

    def outcome(self, action: Action, result: ToolResult) -> Outcome: ...

    async def look_up(self, action: Action) -> Outcome | None:
        """What the system of record knows about this action; None if nothing. May raise RemoteError."""
        ...

    def question(self, action: Action) -> dict[str, Any]:
        """What the customer is asked to confirm."""
        ...

    def describe(self, action: Action) -> str:
        """The result in words for the customer, e.g. "the refund of $31.98 was made"."""
        ...


@dataclass(frozen=True)
class ExecutorConfig:
    lease_seconds: float = 30.0  # longer than any single tool call (tools.TOOLS)
    poll_seconds: float = 5.0
    first_check_seconds: float = 5.0  # doubles with every check, up to max_check_seconds
    max_check_seconds: float = 300.0
    human_after_seconds: float = 600.0  # still unknown: open a ticket, and keep checking
    resend_within_seconds: float = 86_400.0  # later than this an action is not sent again


class Executor:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        gateway: ToolGateway,
        store: ConversationStore,
        handlers: dict[str, Handler],
        config: ExecutorConfig | None = None,
    ):
        self._pool = pool
        self._gateway = gateway
        self._store = store
        self._handlers = handlers
        self._config = config or ExecutorConfig()
        self._wake = asyncio.Event()
        self._stopping = False

    # -- the state machine --------------------------------------------------------------------------

    async def get(self, action_id: str) -> Action | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM action_requests WHERE id = %s", (action_id,))
            return await cur.fetchone()

    async def current(self, action_id: str) -> Action | None:
        """Like ``get``, but if the result is open, ask the system of record now instead of waiting for
        the next check. Only a clear answer is used."""
        action = await self.get(action_id)
        if action is None or action["status"] not in OPEN:
            return action
        try:
            outcome = await self._handlers[action["tool"]].look_up(action)
        except RemoteError:
            return action
        if outcome is None or outcome.status == "unknown":
            return action
        return await self._settle(action, outcome)

    async def list(self, user_id: str, *, limit: int = 50) -> list[Action]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM action_requests WHERE user_id = %s ORDER BY created_at DESC, id LIMIT %s",
                (user_id, limit),
            )
            return await cur.fetchall()

    async def propose(
        self,
        action_id: str,
        *,
        user_id: str,
        session_id: str,
        turn_id: str,
        tool: str,
        args: dict[str, Any],
        expires_at: dt.datetime | None = None,
    ) -> Action:
        """Record a requested change and decide what to do with it. Repeating it changes nothing."""
        handler = self._handlers[tool]
        if (action := await self.get(action_id)) is None:
            facts = await handler.gather(user_id, args)
            draft = {
                "id": action_id,
                "user_id": user_id,
                "tool": tool,
                "args": args,
                "target": handler.target(args),
            }
            async with self._pool.connection() as conn, conn.transaction():
                await self._lock_customer(conn, user_id)
                decision = await handler.decide(conn, draft, facts)
                cur = await conn.execute(
                    "INSERT INTO action_requests (id, user_id, session_id, turn_id, tool, target, args, "
                    "terms, status, expires_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'proposed', %s) "
                    "ON CONFLICT (id) DO NOTHING",
                    (action_id, user_id, session_id, turn_id, tool, draft["target"], Jsonb(args),
                     Jsonb(decision.terms), expires_at),
                )  # fmt: skip
                if cur.rowcount and decision.verdict == "confirm":
                    # The customer is asked about one version of a change at a time.
                    await conn.execute(
                        "UPDATE action_requests SET status = 'superseded', finished_at = now() "
                        "WHERE user_id = %s AND tool = %s AND target = %s "
                        "AND status = 'pending_confirmation'",
                        (user_id, tool, draft["target"]),
                    )
                    await conn.execute(
                        "UPDATE action_requests SET status = 'pending_confirmation' WHERE id = %s",
                        (action_id,),
                    )
                elif cur.rowcount and decision.verdict in ("deny", "human"):
                    await self._deny(conn, action_id, decision)
            action = await self.get(action_id)
        return await self._with_ticket(action)

    async def confirm(self, action_id: str, *, user_id: str, approve: bool) -> Action:
        """The customer's answer. Only the first answer counts; later ones return the current state."""
        action = await self.get(action_id)
        if action is None or action["user_id"] != user_id:
            raise LookupError(action_id)
        if action["status"] != "pending_confirmation":
            return action
        handler = self._handlers[action["tool"]]
        facts = await handler.gather(user_id, action["args"]) if approve else None
        try:
            async with self._pool.connection() as conn, conn.transaction():
                await self._lock_customer(conn, user_id)
                cur = await conn.execute(
                    "SELECT *, expires_at < now() AS expired FROM action_requests WHERE id = %s FOR UPDATE",
                    (action_id,),
                )
                current = await cur.fetchone()
                if current.pop("expired") and current["status"] == "pending_confirmation":
                    await self._close(conn, action_id, "expired")
                elif current["status"] == "pending_confirmation" and not approve:
                    await self._close(conn, action_id, "rejected")
                elif current["status"] == "pending_confirmation":
                    decision = await handler.decide(conn, current, facts)
                    if decision.verdict == "confirm" and decision.terms != current["terms"]:
                        decision = Decision(
                            "deny",
                            "terms_changed",
                            "The details changed while the customer was deciding, so nothing was done. "
                            "Ask again to see the current details.",
                        )
                    if decision.verdict == "confirm":
                        await self._start(conn, action_id)
                    else:
                        await self._deny(conn, action_id, decision)
        except UniqueViolation:  # the index caught what the checks above should have
            log.error("a second refund of %s was stopped by the database", action["target"])
            async with self._pool.connection() as conn, conn.transaction():
                await self._deny(conn, action_id, Decision("deny", "already_refunded", "Already refunded."))
        action = await self.get(action_id)
        if action["status"] == "executing" and current["status"] == "pending_confirmation":
            action = await self._send(action, first=True)
        return await self._with_ticket(action)

    async def run(
        self, action_id: str, *, user_id: str, session_id: str, turn_id: str, tool: str, args: dict[str, Any]
    ) -> Action:
        """Carry out a change that needs no confirmation."""
        if TOOLS[tool].risk != "write":
            raise ValueError(f"{tool} needs the customer's confirmation")
        action = await self.propose(
            action_id, user_id=user_id, session_id=session_id, turn_id=turn_id, tool=tool, args=args
        )
        if action["status"] != "proposed":
            return action
        async with self._pool.connection() as conn, conn.transaction():
            await self._start(conn, action_id)
        return await self._send(await self.get(action_id), first=True)

    @staticmethod
    async def _lock_customer(conn: AsyncConnection, user_id: str) -> None:
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"actions:{user_id}",))

    async def _start(self, conn: AsyncConnection, action_id: str) -> None:
        """Approve and mark as being sent, in the caller's transaction: committed before anything leaves."""
        await conn.execute("UPDATE action_requests SET status = 'approved' WHERE id = %s", (action_id,))
        await conn.execute(
            "UPDATE action_requests SET status = 'executing', started_at = now(), "
            "lease_until = now() + make_interval(secs => %s) WHERE id = %s",
            (self._config.lease_seconds, action_id),
        )

    @staticmethod
    async def _close(conn: AsyncConnection, action_id: str, status: str) -> None:
        await conn.execute(
            "UPDATE action_requests SET status = %s, finished_at = now() WHERE id = %s", (status, action_id)
        )

    @staticmethod
    async def _deny(conn: AsyncConnection, action_id: str, decision: Decision) -> None:
        await conn.execute(
            "UPDATE action_requests SET status = 'denied', finished_at = now(), code = %s, message = %s, "
            "needs_human = %s WHERE id = %s",
            (decision.code, decision.message, decision.verdict == "human", action_id),
        )

    # -- sending and settling -------------------------------------------------------------------------

    async def _send(self, action: Action, *, first: bool) -> Action:
        """Call the tool. The caller holds the lease."""
        handler = self._handlers[action["tool"]]
        try:
            result = await self._gateway.call(
                action["tool"], action["args"], user_id=action["user_id"], idempotency_key=action["id"]
            )
            outcome = handler.outcome(action, result)
        except Exception:  # noqa: BLE001 - from here on "it broke" does not mean "it did not happen"
            log.warning("action %s broke off", action["id"], exc_info=True)
            outcome = Outcome("unknown", code="no_answer")
        if outcome.code == "not_sent" and not first:
            # This request never left, but an earlier one did and may still arrive.
            outcome = Outcome("unknown", code="provider_unreachable")
        return await self._settle(action, outcome)

    async def _settle(self, action: Action, outcome: Outcome) -> Action:
        """Store what is known now. An action that is already settled stays as it is."""
        summary = None
        if outcome.status != "unknown":
            summary = self._handlers[action["tool"]].describe(
                {**action, "status": outcome.status, "result": outcome.result}
            )
        delay = min(self._config.first_check_seconds * 2 ** action["checks"], self._config.max_check_seconds)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE action_requests SET status = %(status)s, result = COALESCE(%(result)s, result),
                    code = %(code)s, message = %(message)s, summary = %(summary)s, lease_until = NULL,
                    announce = announce OR %(status)s = 'unknown',
                    finished_at = CASE WHEN %(status)s <> 'unknown' THEN now() END,
                    next_check_at = CASE WHEN %(status)s = 'unknown'
                                         THEN now() + make_interval(secs => %(delay)s) END
                WHERE id = %(id)s AND status IN ('executing', 'unknown')
                """,
                {
                    "status": outcome.status,
                    "result": Jsonb(outcome.result) if outcome.result is not None else None,
                    "code": outcome.code,
                    "message": outcome.message,
                    "summary": summary,
                    "delay": delay,
                    "id": action["id"],
                },
            )
        settled = await self.get(action["id"])
        if cur.rowcount and outcome.status == "unknown":
            self._wake.set()
        return settled

    # -- humans ---------------------------------------------------------------------------------------

    async def _with_ticket(self, action: Action) -> Action:
        """Open the ticket an action needs. Its key is derived, so a retry after a crash opens no second."""
        if not action["needs_human"] or action["ticket_id"]:
            return action
        terms = json.dumps(action["terms"]) if action["terms"] else "none"
        ticket = await self.run(
            f"{action['id']}:ticket",
            user_id=action["user_id"],
            session_id=action["session_id"],
            turn_id=action["turn_id"],
            tool="create_ticket",
            args={
                "subject": f"{action['tool']} needs a human decision",
                "description": (
                    f"{action['message']}\nReason: {action['code']}. Action: {action['id']} "
                    f"({action['status']}). Terms: {terms}. Conversation: {action['session_id']}."
                ),
                **({"order_id": action["target"]} if action["target"] else {}),
            },
        )
        ticket_id = (ticket["result"] or {}).get("ticket_id")
        if ticket_id is None:
            log.error("no ticket could be opened for action %s", action["id"])
            return action
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE action_requests SET ticket_id = %s WHERE id = %s", (ticket_id, action["id"])
            )
        return {**action, "ticket_id": ticket_id}

    async def _need_human(self, action: Action, message: str) -> Action:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE action_requests SET needs_human = TRUE, message = %s WHERE id = %s",
                (message, action["id"]),
            )
        return await self._with_ticket(await self.get(action["id"]))

    # -- reconciliation -------------------------------------------------------------------------------

    async def run_forever(self) -> None:
        """Settle open actions until ``stop()``. Any number of instances can do this at the same time."""
        while not self._stopping:
            self._wake.clear()
            try:
                await self.expire_questions()
                await self.finish_handovers()
                while not self._stopping and await self.reconcile_once():
                    pass
            except Exception:  # noqa: BLE001 - e.g. the database is restarting; try again later
                log.warning("reconciliation failed; retrying", exc_info=True)
            if self._stopping:
                break
            try:
                await asyncio.wait_for(self._wake.wait(), self._config.poll_seconds)
            except TimeoutError:
                pass

    def stop(self) -> None:
        self._stopping = True
        self._wake.set()

    async def expire_questions(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE action_requests SET status = 'expired', finished_at = now() "
                "WHERE status = 'pending_confirmation' AND expires_at < now()"
            )

    async def reconcile_once(self) -> bool:
        """Take one open action that nobody is working on and find out what became of it."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE action_requests SET lease_until = now() + make_interval(secs => %s),
                    checks = checks + 1, announce = TRUE
                WHERE id = (
                    SELECT id FROM action_requests
                    WHERE status IN ('executing', 'unknown') AND (lease_until IS NULL OR lease_until < now())
                      AND (next_check_at IS NULL OR next_check_at <= now())
                    ORDER BY next_check_at NULLS FIRST LIMIT 1 FOR UPDATE SKIP LOCKED)
                RETURNING *, extract(epoch FROM now() - started_at) AS age
                """,
                (self._config.lease_seconds,),
            )
            action = await cur.fetchone()
        if action is None:
            await self.announce_results()
            return False
        age = float(action.pop("age"))
        with get_tracer().trace(
            "reconcile", user_id=action["user_id"], session_id=action["session_id"], tags=["actions"],
            metadata={"action": action["id"], "tool": action["tool"], "check": action["checks"]},
        ) as root:  # fmt: skip
            action = await self._reconcile(action, age)
            root.update(output={"status": action["status"], "code": action["code"]})
        await self.announce_results()
        return True

    async def _reconcile(self, action: Action, age: float) -> Action:
        handler = self._handlers[action["tool"]]
        try:
            outcome = await handler.look_up(action)
        except RemoteError as exc:
            log.info("cannot look up action %s: %s", action["id"], exc)
            outcome = Outcome("unknown", code="provider_unreachable")
        if outcome is not None:
            action = await self._settle(action, outcome)
        elif age <= self._config.resend_within_seconds:
            action = await self._send(
                action, first=False
            )  # same key: carried out once, however often it arrives
        else:
            action = await self._settle(
                action,
                Outcome(
                    "failed", code="never_arrived", message="The request never reached the other system."
                ),
            )
            action = await self._need_human(action, action["message"])
        if action["status"] == "unknown" and age > self._config.human_after_seconds:
            action = await self._need_human(
                action,
                f"It is not known whether this was carried out. Look for key {action['id']} at the provider "
                "before doing anything by hand; the system keeps checking as well.",
            )
        return action

    async def announce_results(self) -> None:
        """Results that became known after the customer was told "unknown": correct the conversation, and
        any ticket opened meanwhile. Marked per action, so a crash in between only repeats it."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM action_requests WHERE announce AND status IN ('succeeded', 'failed') LIMIT 20"
            )
            actions = await cur.fetchall()
        for action in actions:
            await self._store.resolve_actions(action["turn_id"])
            async with self._pool.connection() as conn, conn.transaction():
                cur = await conn.execute(
                    "UPDATE action_requests SET announce = FALSE WHERE id = %s AND announce", (action["id"],)
                )
                if cur.rowcount and action["ticket_id"]:
                    await conn.execute(
                        "UPDATE tickets SET description = description || %s WHERE id = %s",
                        (f"\n\n--- Settled by the system: {action['summary']}.", action["ticket_id"]),
                    )

    async def finish_handovers(self) -> None:
        """Open the tickets that a crash left out."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM action_requests WHERE needs_human AND ticket_id IS NULL "
                "AND created_at < now() - make_interval(secs => %s) LIMIT 20",
                (self._config.lease_seconds,),
            )
            actions = await cur.fetchall()
        for action in actions:
            await self._with_ticket(action)

    # -- what the agent is told -----------------------------------------------------------------------

    def tool_result(self, action: Action) -> tuple[str, bool]:
        """(content, is_error) of the tool call that asked for this action."""
        status = action["status"]
        if status == "succeeded":
            return json.dumps(action["result"]), False
        if status in ("approved", *OPEN):
            return json.dumps({"status": "unknown", "explanation": UNKNOWN_RESULT}), False
        text = {
            "rejected": DECLINED_RESULT,
            "expired": EXPIRED_RESULT,
            "superseded": SUPERSEDED_RESULT,
        }.get(status, action["message"] or "This could not be done.")
        if action["ticket_id"]:
            text += (
                f" Nothing was changed. Ticket {action['ticket_id']} is open and a human agent will follow "
                "up; do not open another one."
            )
        return text, True

    def question(self, action: Action) -> dict[str, Any]:
        expires = action["expires_at"]
        return {
            "type": "confirmation_required",
            "tool": action["tool"],
            "action_id": action["id"],
            "expires_at": expires.astimezone(dt.UTC).isoformat(timespec="seconds") if expires else None,
            "order_id": action["target"],
            **self._handlers[action["tool"]].question(action),
        }

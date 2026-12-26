"""The changes the executor can make: a new address, a refund for a lost package, a ticket."""

import json
from dataclasses import dataclass, field
from typing import Any

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from supportpilot.executor import Action, Handler, Outcome
from supportpilot.policy import (
    Decision,
    RefundFacts,
    RefundLimits,
    Shipment,
    decide_address,
    decide_refund,
    money,
)
from supportpilot.remote import RemoteError, RemoteServers
from supportpilot.tools import ToolGateway, ToolResult

ADDRESS_FIELDS = ("street", "city", "state", "postal_code", "country")


def _order_id(args: dict[str, Any]) -> str:
    return str(args.get("order_id") or "").strip().upper()


def _local_outcome(result: ToolResult) -> Outcome:
    """A tool that works on our own database in one transaction. A refusal means that nothing happened;
    after a crash the transaction may still have been committed, and trying again may work."""
    if result.crashed:
        return Outcome("unknown", code="tool_crashed")
    if result.is_error:
        return Outcome("failed", code="refused", message=result.content)
    return Outcome("succeeded", json.loads(result.content))


async def _stored_response(pool: AsyncConnectionPool, action: Action) -> Outcome | None:
    """The tool writes its response in the same transaction as the change."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT response FROM idempotency_keys WHERE user_id = %s AND key = %s",
            (action["user_id"], action["id"]),
        )
        row = await cur.fetchone()
    return Outcome("succeeded", row["response"]) if row else None


@dataclass(frozen=True)
class AddressHandler:
    pool: AsyncConnectionPool
    gateway: ToolGateway

    def target(self, args: dict[str, Any]) -> str:
        return _order_id(args)

    async def gather(self, user_id: str, args: dict[str, Any]) -> ToolResult:
        return await self.gateway.call("get_order", {"order_id": args.get("order_id", "")}, user_id=user_id)

    async def decide(self, conn: AsyncConnection, action: Action, facts: ToolResult) -> Decision:
        if facts.is_error:
            return Decision("deny", "order_unavailable", facts.content)
        cur = await conn.execute(
            "SELECT 1 FROM action_requests WHERE tool = 'update_address' AND target = %s AND id <> %s "
            "AND status IN ('approved', 'executing', 'unknown')",
            (action["target"], action["id"]),
        )
        if await cur.fetchone():
            return Decision(
                "deny",
                "change_in_progress",
                f"An earlier address change of order {action['target']} is still being checked. Nothing "
                "was changed by this request; the customer can ask again in a minute.",
            )
        address = {k: action["args"].get(k) for k in ADDRESS_FIELDS}
        return decide_address(json.loads(facts.content), address)

    def outcome(self, action: Action, result: ToolResult) -> Outcome:
        return _local_outcome(result)

    async def look_up(self, action: Action) -> Outcome | None:
        return await _stored_response(self.pool, action)

    def question(self, action: Action) -> dict[str, Any]:
        return {
            "message": f"Please confirm the new shipping address for order {action['target']}.",
            **action["terms"],
        }

    def describe(self, action: Action) -> str:
        done = action["status"] == "succeeded"
        return f"the shipping address of {action['target']} was {'' if done else 'not '}changed"


@dataclass(frozen=True)
class TicketHandler:
    pool: AsyncConnectionPool

    def target(self, args: dict[str, Any]) -> str:
        return _order_id(args)

    async def gather(self, user_id: str, args: dict[str, Any]) -> None:
        return None

    async def decide(self, conn: AsyncConnection, action: Action, facts: None) -> Decision:
        return Decision("allow")

    def outcome(self, action: Action, result: ToolResult) -> Outcome:
        return _local_outcome(result)

    async def look_up(self, action: Action) -> Outcome | None:
        return await _stored_response(self.pool, action)

    def question(self, action: Action) -> dict[str, Any]:
        return {}

    def describe(self, action: Action) -> str:
        if action["status"] == "succeeded":
            return f"ticket {action['result']['ticket_id']} was opened"
        return "no ticket was opened"


class CaseHandler(TicketHandler):
    """Reporting a missing delivery: like a ticket, a row of our own that needs no question."""

    def describe(self, action: Action) -> str:
        if action["status"] == "succeeded":
            return f"case {action['result']['case_id']} is open"
        return "no case was opened"


@dataclass(frozen=True)
class RefundHandler:
    pool: AsyncConnectionPool
    remote: RemoteServers
    limits: RefundLimits = field(default_factory=RefundLimits)
    # Circuit breaker: after this many refunds in a row without an answer none is started for a while.
    # Then one is let through; its result decides whether the next ones follow.
    breaker_failures: int = 3
    breaker_seconds: float = 300.0

    def target(self, args: dict[str, Any]) -> str:
        return _order_id(args)

    async def gather(self, user_id: str, args: dict[str, Any]) -> dict[str, Any] | Decision:
        order_id = _order_id(args)
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, status, tracking_number FROM orders WHERE id = %s AND customer_id = %s",
                (order_id, user_id),
            )
            order = await cur.fetchone()
        if order is None:
            return Decision(
                "deny", "order_not_found", f"Order {args.get('order_id')} was not found on your account."
            )
        shipment = payment = None
        liable = False
        try:
            if order["tracking_number"]:
                found = await self.remote.carrier.read(
                    "track_package", {"tracking_number": order["tracking_number"]}
                )
                shipment = found["shipment"]
                payment = (await self.remote.payments.read("get_payment", {"order_ref": order_id}))["payment"]
            shipment = Shipment.parse(shipment) if shipment else None
            if shipment and shipment.status == "delivered":
                found = await self.remote.carrier.read(
                    "get_investigation", {"tracking_number": order["tracking_number"]}
                )
                liable = bool(found["investigation"]) and found["investigation"]["carrier_liable"] is True
        except (RemoteError, KeyError, TypeError, ValueError):  # no answer, or none that can be read
            return Decision(
                "deny",
                "facts_unavailable",
                "The carrier or the payment provider cannot be reached, so this cannot be checked right "
                "now. Nothing was done. The customer can try again in a few minutes.",
            )
        return {"order": order, "shipment": shipment, "payment": payment, "carrier_liable": liable}

    async def decide(
        self, conn: AsyncConnection, action: Action, facts: dict[str, Any] | Decision
    ) -> Decision:
        if isinstance(facts, Decision):
            return facts
        cur = await conn.execute(
            """
            SELECT now() AS now,
                (SELECT status FROM action_requests WHERE tool = 'refund_order' AND target = %(order)s
                   AND id <> %(id)s AND status IN ('approved', 'executing', 'unknown', 'succeeded')
                 LIMIT 1) AS earlier,
                (SELECT COALESCE(sum((terms->>'amount_cents')::int), 0) FROM action_requests
                 WHERE tool = 'refund_order' AND user_id = %(user)s AND id <> %(id)s
                   AND status IN ('approved', 'executing', 'unknown', 'succeeded')
                   AND started_at > now() - make_interval(days => %(days)s))::int AS refunded_cents,
                EXISTS (SELECT 1 FROM cases WHERE order_id = %(order)s AND outcome = 'package_found')
                    AS package_found
            """,
            {
                "order": action["target"],
                "id": action["id"],
                "user": action["user_id"],
                "days": self.limits.window_days,
            },
        )
        own = await cur.fetchone()
        return decide_refund(
            RefundFacts(
                order_id=action["target"],
                order_status=facts["order"]["status"],
                shipment=facts["shipment"],
                payment=facts["payment"],
                carrier_liable=facts["carrier_liable"],
                provider_failing=await self._provider_failing(conn),
                **own,
            ),
            self.limits,
        )

    async def _provider_failing(self, conn: AsyncConnection) -> bool:
        if not await self._breaker_open(conn):
            return False
        if await self._breaker_open(conn, after_pause=True):
            return True
        # The pause is over. One at a time from here, so that only one refund is the trial.
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('refund-trial', 0))")
        return await self._breaker_open(conn, after_pause=True)

    async def _breaker_open(self, conn: AsyncConnection, *, after_pause: bool = False) -> bool:
        cur = await conn.execute(
            """
            SELECT count(*) = %(failures)s AND bool_and(bad_at IS NOT NULL) AS failing,
                   max(bad_at) > now() - make_interval(secs => %(pause)s) AS paused,
                   EXISTS (SELECT 1 FROM action_requests
                           WHERE tool = 'refund_order' AND status = 'executing') AS trying
            FROM (
                SELECT (SELECT min(e.created_at) FROM action_events e WHERE e.action_id = a.id
                          AND (e.to_status = 'unknown' OR e.code = 'not_sent')) AS bad_at
                FROM action_requests a
                WHERE a.tool = 'refund_order' AND a.started_at IS NOT NULL AND a.status <> 'executing'
                ORDER BY a.started_at DESC LIMIT %(failures)s) last
            """,
            {"pause": self.breaker_seconds, "failures": self.breaker_failures},
        )
        row = await cur.fetchone()
        return bool(row["failing"] and (not after_pause or row["paused"] or row["trying"]))

    def outcome(self, action: Action, result: ToolResult) -> Outcome:
        if result.is_error:  # our own tool refused or crashed; the provider may have been called
            return Outcome("unknown", code="no_answer")
        answer = json.loads(result.content)
        match answer.get("status"):
            case "succeeded":
                return self._made(action, answer["refund_id"], answer["amount_cents"])
            case "declined":
                return Outcome(
                    "failed",
                    code=answer.get("code", "declined"),
                    message="The payment provider declined the refund. No money was moved.",
                )
            case "not_sent":
                return Outcome(
                    "failed",
                    code="not_sent",
                    message="The payment provider could not be reached. No refund was made; the customer can "
                    "ask again in a few minutes.",
                )
        return Outcome("unknown", code="no_answer")

    @staticmethod
    def _made(action: Action, refund_id: str, amount_cents: int) -> Outcome:
        terms = action["terms"]
        if amount_cents != terms["amount_cents"]:
            return Outcome("unknown", {"refund_id": refund_id}, code="amount_mismatch")
        return Outcome(
            "succeeded",
            {
                "status": "refunded",
                "order_id": action["target"],
                "amount": money(amount_cents),
                "refund_to": terms["refund_to"],
                "refund_id": refund_id,
            },
        )

    async def look_up(self, action: Action) -> Outcome | None:
        found = (await self.remote.payments.read("get_refund", {"idempotency_key": action["id"]}))["refund"]
        return self._made(action, found["id"], found["amount_cents"]) if found else None

    def question(self, action: Action) -> dict[str, Any]:
        terms = action["terms"]
        amount = money(terms["amount_cents"])
        return {
            "message": (
                f"Please confirm the refund of {amount} for order {action['target']} to {terms['refund_to']}."
            ),
            "amount": amount,
            "refund_to": terms["refund_to"],
            "reason": terms.get("reason", "The package is lost."),
        }

    def describe(self, action: Action) -> str:
        amount = money(action["terms"]["amount_cents"])
        if action["status"] == "succeeded":
            return f"the refund of {amount} for {action['target']} to {action['terms']['refund_to']} was made"
        return f"the refund of {amount} for {action['target']} was not made"


def build_handlers(
    pool: AsyncConnectionPool,
    gateway: ToolGateway,
    remote: RemoteServers,
    *,
    limits: RefundLimits | None = None,
    breaker_failures: int = 3,
    breaker_seconds: float = 300.0,
) -> dict[str, Handler]:
    return {
        "update_address": AddressHandler(pool, gateway),
        "create_ticket": TicketHandler(pool),
        "report_missing_delivery": CaseHandler(pool),
        "refund_order": RefundHandler(
            pool,
            remote,
            limits or RefundLimits(),
            breaker_failures=breaker_failures,
            breaker_seconds=breaker_seconds,
        ),
    }

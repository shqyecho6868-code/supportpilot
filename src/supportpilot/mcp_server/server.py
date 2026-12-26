"""MCP server exposing the order tools and the policy knowledge base.

Security model
--------------
No tool accepts a ``user_id`` argument. The caller's identity travels in the
MCP request ``_meta`` under ``USER_ID_META_KEY``, which is set by the trusted
orchestrator from the authenticated session -- never by the model. Every query
is scoped by that id, so the model cannot read or modify another customer's
orders even if it is prompt-injected into asking for them. Orders that exist
but belong to someone else are reported exactly like orders that do not exist,
so the tools cannot be used to probe for valid order numbers. Behind that, every query runs under
row-level security (``db.as_customer``): one that forgot its WHERE would still find only this customer's rows.

Tools that change something take an ``idempotency_key``: the id of the action in ``action_requests``
(``executor.py``), so repeating a call changes nothing twice. ``refund_order`` goes further and refuses
any key that is not an approved refund of this customer, with the amount the customer agreed to.
"""

import datetime as dt
import hashlib
import json
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import Field

from supportpilot.db import as_customer
from supportpilot.guard import redact_secrets
from supportpilot.kb import Retriever
from supportpilot.policy import Shipment, lost_package, money
from supportpilot.remote import RemoteError, RemoteServers

READ = ToolAnnotations(readOnlyHint=True)
CHANGE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True)
ADD = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True)

USER_ID_META_KEY = "supportpilot/user_id"
IDEMPOTENCY_KEY_PARAM = "idempotency_key"

ORDER_NOT_FOUND = "Order {order_id} was not found on your account."

OrderStatus = Literal["pending", "shipped", "delivered", "cancelled"]


_REFUND_STATES = {
    "succeeded": "refunded",
    "executing": "being checked with the payment provider",
    "unknown": "being checked with the payment provider",
    "pending_confirmation": "waiting for the customer to confirm",
}


class ToolInputError(ToolError):
    """An expected failure (not found, wrong status, ...) whose message is shown to the model.

    Any other exception is treated by the MCP SDK as a crash and its text is withheld.
    """


def _current_user(ctx: Context) -> str:
    meta = ctx.request_context.meta or {}
    user_id = meta.get(USER_ID_META_KEY)
    if not isinstance(user_id, str) or not user_id:
        # Fail closed: a call without an authenticated identity is never served.
        raise ToolInputError("Missing authenticated user context.")
    return user_id


def _serialize_order(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "order_id": row["id"],
        "status": row["status"],
        "items": row["items"],
        "total": f"{row['total_cents'] / 100:.2f} {row['currency']}",
        "shipping_address": row["shipping_address"],
        "carrier": row["carrier"],
        "tracking_number": row["tracking_number"],
        "placed_at": row["placed_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


def _request_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def build_mcp_server(
    pool: AsyncConnectionPool, retriever: Retriever | None = None, remote: RemoteServers | None = None
) -> MCPServer:
    """``remote``: the payment provider and the carrier; without them their tools report an error."""
    retriever = retriever or Retriever(pool)
    server = MCPServer(
        "supportpilot",
        instructions=(
            "Order management tools for the authenticated SupportPilot customer, "
            "and search over the store's customer-service policies."
        ),
    )

    @server.tool(annotations=READ)
    async def search_policy(
        query: Annotated[str, Field(description="A standalone search query about store policy.")],
        ctx: Context,
        top_k: Annotated[int | None, Field(ge=1, le=10, description="Number of passages to return.")] = None,
    ) -> dict[str, Any]:
        """Search the store's policies (returns, refunds, shipping, exchanges, warranty, payment,
        Larkspur Plus membership, privacy). Returns the best-matching passages, each with a
        `source` ("<document> § <section>") to cite."""
        _current_user(ctx)  # policy text is not per-customer, but unauthenticated calls are still refused
        config = retriever.config if top_k is None else retriever.config.with_(top_k=top_k)
        hits = await retriever.search(query, config)
        return {"query": query, "results": [h.as_dict() for h in hits]}

    @server.tool(annotations=READ)
    async def get_order(
        order_id: Annotated[str, Field(description="Order number, e.g. ORD-1001.")],
        ctx: Context,
    ) -> dict[str, Any]:
        """Look up one of the customer's orders: status, items, total, shipping address and tracking."""
        user_id = _current_user(ctx)
        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT * FROM orders WHERE id = %s AND customer_id = %s",
                (order_id.strip().upper(), user_id),
            )
            row = await cur.fetchone()
        if row is None:
            raise ToolInputError(ORDER_NOT_FOUND.format(order_id=order_id))
        return _serialize_order(row)

    @server.tool(annotations=READ)
    async def list_my_orders(
        ctx: Context,
        status: Annotated[OrderStatus | None, Field(description="Only return orders in this status.")] = None,
    ) -> dict[str, Any]:
        """List the customer's orders, newest first, optionally filtered by status."""
        user_id = _current_user(ctx)
        sql = "SELECT * FROM orders WHERE customer_id = %s"
        params: list[Any] = [user_id]
        if status:
            sql += " AND status = %s"
            params.append(status)
        sql += " ORDER BY placed_at DESC"
        async with as_customer(pool, user_id) as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return {"orders": [_serialize_order(r) for r in rows]}

    async def _own_order(order_id: str, user_id: str) -> dict[str, Any]:
        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT * FROM orders WHERE id = %s AND customer_id = %s", (order_id.strip().upper(), user_id)
            )
            row = await cur.fetchone()
        if row is None:
            raise ToolInputError(ORDER_NOT_FOUND.format(order_id=order_id))
        return row

    @server.tool(annotations=READ)
    async def track_shipment(
        order_id: Annotated[str, Field(description="Order number, e.g. ORD-1001.")],
        ctx: Context,
    ) -> dict[str, Any]:
        """Where an order's package is right now, from the carrier: last movement, expected delivery,
        whether it counts as lost, and whether a refund is possible. Use it when a customer says that a
        package is late or has not arrived."""
        order = await _own_order(order_id, _current_user(ctx))
        if not order["tracking_number"]:
            raise ToolInputError(f"Order {order['id']} is {order['status']} and has no tracking number.")
        try:
            if remote is None:
                raise ToolInputError("Tracking is not available right now.")
            number = {"tracking_number": order["tracking_number"]}
            found = await remote.carrier.read("track_package", number)
            asked = await remote.carrier.read("get_investigation", number)
        except RemoteError as exc:
            raise ToolInputError(
                "The carrier's tracking is not available right now. Try again later."
            ) from exc
        if found["shipment"] is None:
            raise ToolInputError("The carrier has no information about this package.")
        shipment = found["shipment"]
        liable = bool(asked["investigation"]) and asked["investigation"]["carrier_liable"] is True
        lost = lost_package(Shipment.parse(shipment), dt.datetime.now(dt.UTC), carrier_liable=liable)
        if lost.code == "marked_delivered":
            return {
                "order_id": order["id"],
                "carrier": order["carrier"],
                **shipment,
                "counts_as_lost": False,
                "refund": "only once the carrier accepts liability",
                "explanation": "The carrier marked this package as delivered. If the customer does not have "
                "it, call report_missing_delivery: the carrier is then asked to investigate.",
            }
        return {
            "order_id": order["id"],
            "carrier": order["carrier"],
            **shipment,
            "counts_as_lost": lost.code in ("lost", "claim_too_late"),
            "refund": {
                "confirm": "can be requested with refund_order",
                "human": "a human agent has to decide; refund_order passes the request on",
                "deny": "not possible now",
            }[lost.verdict],
            "explanation": lost.message,
        }

    @server.tool(annotations=READ)
    async def get_refund_status(
        order_id: Annotated[str, Field(description="Order number, e.g. ORD-1001.")],
        ctx: Context,
    ) -> dict[str, Any]:
        """Whether an order was refunded, how much and when, or whether a refund is still being checked.
        Always use it before saying anything about the state of a refund."""
        user_id = _current_user(ctx)
        order = await _own_order(order_id, user_id)
        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT status, terms, message, ticket_id, created_at, finished_at FROM action_requests "
                "WHERE user_id = %s AND tool = 'refund_order' AND target = %s "
                "ORDER BY created_at DESC LIMIT 5",
                (user_id, order["id"]),
            )
            rows = await cur.fetchall()
        requests = [
            {
                "state": _REFUND_STATES.get(r["status"], "not made"),
                "amount": money(r["terms"]["amount_cents"]) if r["terms"] else None,
                "refund_to": r["terms"].get("refund_to"),
                "requested_at": r["created_at"].isoformat(timespec="seconds"),
                "finished_at": r["finished_at"].isoformat(timespec="seconds") if r["finished_at"] else None,
                "reason": r["message"] if r["status"] in ("denied", "failed") else None,
                "ticket_id": r["ticket_id"],
            }
            for r in rows
        ]
        status = {"order_id": order["id"], "refund_requests": requests}
        if order["status"] in ("pending", "cancelled"):
            status["note"] = (
                f"This order is {order['status']} and was never charged: a card is only authorized until the "
                "order ships. There is nothing to refund and nothing for a human to do; the bank releases "
                "the authorization by itself. See the refund policy for how long that takes."
            )
        return status

    @server.tool(annotations=READ)
    async def list_my_charges(ctx: Context) -> dict[str, Any]:
        """Every charge and authorization for the customer's orders, from the payment provider. Use it when
        a customer asks about a charge or thinks that they were charged twice or too much."""
        user_id = _current_user(ctx)
        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute("SELECT id FROM orders WHERE customer_id = %s", (user_id,))
            orders = [r["id"] for r in await cur.fetchall()]
        try:
            if remote is None:
                raise ToolInputError("Charges are not available right now.")
            found = await remote.payments.read("list_charges", {"order_refs": orders})
        except RemoteError as exc:
            raise ToolInputError("The payment provider is not available right now. Try again later.") from exc
        for charge in found["charges"]:
            charge["amount"] = money(charge.pop("amount_cents"))
            if "refunded_cents" in charge:
                charge["refunded"] = money(charge.pop("refunded_cents"))
        return found

    @server.tool(annotations=READ)
    async def list_my_tickets(ctx: Context) -> dict[str, Any]:
        """The customer's support tickets, newest first: number, order, subject, status, age and what a human
        agent answered last. Use it when
        a customer says that they asked before or that nobody answered."""
        user_id = _current_user(ctx)
        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT id AS ticket_id, order_id, subject, status, created_at::date::text AS opened_on, "
                "extract(day FROM now() - created_at)::int AS days_ago, "
                "(SELECT text FROM ticket_replies r WHERE r.ticket_id = tickets.id ORDER BY r.id DESC "
                "LIMIT 1) AS message_from_human_colleague FROM tickets "
                "WHERE customer_id = %s ORDER BY created_at DESC LIMIT 20",
                (user_id,),
            )
            return {"tickets": await cur.fetchall()}

    @server.tool(annotations=CHANGE)
    async def refund_order(
        order_id: Annotated[str, Field(description="Order number, e.g. ORD-1001.")],
        idempotency_key: Annotated[str, Field(description="Id of the approved action.")],
        ctx: Context,
    ) -> dict[str, Any]:
        """Refund an order in full because its package is lost. The system checks the carrier's tracking,
        the amount and the limits, and asks the customer to confirm; you do not need to. If a human has to
        decide, it opens a ticket itself. Not for damaged, unwanted or returned items."""
        user_id = _current_user(ctx)
        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT terms FROM action_requests WHERE id = %s AND user_id = %s AND target = %s "
                "AND tool = 'refund_order' AND status IN ('executing', 'unknown')",
                (idempotency_key, user_id, order_id.strip().upper()),
            )
            action = await cur.fetchone()
        if action is None or remote is None:
            raise ToolInputError("This refund was not approved.")
        terms = action["terms"]
        try:
            answer = await remote.payments.write(
                "create_refund",
                {
                    "payment_id": terms["payment_id"],
                    "amount_cents": terms["amount_cents"],
                    "idempotency_key": idempotency_key,
                },
            )
        except RemoteError as exc:
            return {"status": "unknown" if exc.sent else "not_sent"}
        return answer

    @server.tool(annotations=CHANGE)
    async def update_address(
        order_id: Annotated[str, Field(description="Order number, e.g. ORD-1001.")],
        street: Annotated[str, Field(description="Street address, including unit/apartment.")],
        city: Annotated[str, Field(description="City or town.")],
        state: Annotated[str, Field(description="State or province code, e.g. CA.")],
        postal_code: Annotated[str, Field(description="ZIP or postal code.")],
        country: Annotated[str, Field(description="ISO 3166-1 alpha-2 country code, e.g. US.")],
        idempotency_key: Annotated[
            str, Field(description="Unique key for this change; retries with the same key apply once.")
        ],
        ctx: Context,
    ) -> dict[str, Any]:
        """Change the shipping address of an order. Only orders in `pending` status can be changed."""
        user_id = _current_user(ctx)
        order_id = order_id.strip().upper()
        new_address = {
            "street": street.strip(),
            "city": city.strip(),
            "state": state.strip(),
            "postal_code": postal_code.strip(),
            "country": country.strip().upper(),
        }
        request_hash = _request_hash({"order_id": order_id, "address": new_address})

        async with as_customer(pool, user_id) as conn:
            # Serialize concurrent calls that share a key, then check for a replay.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"{user_id}:{idempotency_key}",)
            )
            cur = await conn.execute(
                "SELECT tool_name, request_hash, response FROM idempotency_keys "
                "WHERE user_id = %s AND key = %s",
                (user_id, idempotency_key),
            )
            existing = await cur.fetchone()
            if existing is not None:
                if existing["tool_name"] != "update_address" or existing["request_hash"] != request_hash:
                    raise ToolInputError("This idempotency key was already used for a different request.")
                return {**existing["response"], "replayed": True}

            cur = await conn.execute(
                "SELECT * FROM orders WHERE id = %s AND customer_id = %s FOR UPDATE",
                (order_id, user_id),
            )
            order = await cur.fetchone()
            if order is None:
                raise ToolInputError(ORDER_NOT_FOUND.format(order_id=order_id))
            if order["status"] != "pending":
                raise ToolInputError(
                    f"Order {order_id} is {order['status']}; the address can only be changed while "
                    "the order is pending."
                )

            await conn.execute(
                "UPDATE orders SET shipping_address = %s, updated_at = now() WHERE id = %s",
                (Jsonb(new_address), order_id),
            )
            await conn.execute(
                "INSERT INTO order_events (order_id, event_type, payload) VALUES (%s, 'address_updated', %s)",
                (
                    order_id,
                    Jsonb({"old": order["shipping_address"], "new": new_address, "key": idempotency_key}),
                ),
            )
            response = {
                "order_id": order_id,
                "status": "updated",
                "old_address": order["shipping_address"],
                "new_address": new_address,
            }
            await conn.execute(
                "INSERT INTO idempotency_keys (user_id, key, tool_name, request_hash, response) "
                "VALUES (%s, %s, 'update_address', %s, %s)",
                (user_id, idempotency_key, request_hash, Jsonb(response)),
            )
        return {**response, "replayed": False}

    @server.tool(annotations=ADD)
    async def create_ticket(
        subject: Annotated[str, Field(description="One-line summary of the issue.")],
        description: Annotated[str, Field(description="Details a human agent needs to pick this up.")],
        idempotency_key: Annotated[
            str, Field(description="Id of the action; repeating it opens one ticket.")
        ],
        ctx: Context,
        order_id: Annotated[str | None, Field(description="Related order number, if any.")] = None,
        priority: Annotated[
            Literal["low", "normal", "high"], Field(description="How urgent it is for the customer.")
        ] = "normal",
    ) -> dict[str, Any]:
        """Open a support ticket for a human agent to follow up on. If one about the same order is still
        open, the details are added to it and its number is returned."""
        user_id = _current_user(ctx)
        if order_id:
            order_id = order_id.strip().upper()
        subject, description = subject.strip(), description.strip()
        async with as_customer(pool, user_id) as conn:
            # One ticket at a time per customer, so that two requests cannot both find none open.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"ticket:{user_id}",)
            )
            cur = await conn.execute(
                "SELECT response FROM idempotency_keys WHERE user_id = %s AND key = %s "
                "AND tool_name = 'create_ticket'",
                (user_id, idempotency_key),
            )
            if done := await cur.fetchone():
                return done["response"]
            if order_id:
                cur = await conn.execute(
                    "SELECT 1 FROM orders WHERE id = %s AND customer_id = %s", (order_id, user_id)
                )
                if await cur.fetchone() is None:
                    raise ToolInputError(ORDER_NOT_FOUND.format(order_id=order_id))
            # Without an order only the same subject on the same day counts as the same matter.
            cur = await conn.execute(
                "SELECT id, status, priority FROM tickets "
                "WHERE customer_id = %(user)s AND status = 'open' AND ("
                "order_id = %(order)s OR (%(order)s::text IS NULL AND order_id IS NULL "
                "AND lower(subject) = lower(%(subject)s) AND created_at > now() - interval '1 day')) "
                "ORDER BY created_at DESC LIMIT 1",
                {"user": user_id, "order": order_id, "subject": subject},
            )
            ticket = await cur.fetchone()
            existing = ticket is not None
            if existing:
                await conn.execute(
                    "UPDATE tickets SET description = description || %s, "
                    "priority = CASE WHEN %s = 'high' THEN 'high' ELSE priority END WHERE id = %s",
                    (f"\n\n--- {subject}\n{description}", priority, ticket["id"]),
                )
            else:
                cur = await conn.execute(
                    "INSERT INTO tickets (id, customer_id, order_id, subject, description, priority) "
                    "VALUES ('TCK-' || nextval('ticket_seq'), %s, %s, %s, %s, %s) "
                    "RETURNING id, status, priority",
                    (user_id, order_id, subject, description, priority),
                )
                ticket = await cur.fetchone()
            response = {"ticket_id": ticket["id"], "status": ticket["status"], "priority": ticket["priority"]}
            if existing:
                response["note"] = "Added to the ticket that is already open for this order."
            await conn.execute(
                "INSERT INTO idempotency_keys (user_id, key, tool_name, request_hash, response) "
                "VALUES (%s, %s, 'create_ticket', '', %s)",
                (user_id, idempotency_key, Jsonb(response)),
            )
        return response

    @server.tool(annotations=ADD)
    async def report_missing_delivery(
        order_id: Annotated[str, Field(description="Order number, e.g. ORD-1001.")],
        information: Annotated[
            str,
            Field(min_length=1, description="What the customer says about it, with every detail they gave."),
        ],
        idempotency_key: Annotated[str, Field(description="Id of the action; repeating it adds it once.")],
        ctx: Context,
    ) -> dict[str, Any]:
        """A package is marked as delivered but the customer does not have it: open a case. The carrier is
        asked to investigate, which takes days; the customer is notified about every step. If a case about
        this order is open, the information is added to it: use the tool for every answer or new detail the
        customer gives, also when the package has turned up. Not for packages that are still on their way."""
        user_id = _current_user(ctx)
        order = await _own_order(order_id, user_id)
        information = redact_secrets(information.strip())

        async with as_customer(pool, user_id) as conn:
            cur = await conn.execute(
                "SELECT 1 FROM cases WHERE order_id = %s AND status = 'open'", (order["id"],)
            )
            known = await cur.fetchone()
        if not known:
            try:
                if remote is None or not order["tracking_number"]:
                    raise ToolInputError(f"There is no tracking information for {order['id']}.")
                found = await remote.carrier.read(
                    "track_package", {"tracking_number": order["tracking_number"]}
                )
            except RemoteError as exc:
                raise ToolInputError("The carrier cannot be reached right now. Try again later.") from exc
            if found["shipment"] is None or found["shipment"]["status"] != "delivered":
                raise ToolInputError(
                    f"The carrier has not marked {order['id']} as delivered. Use track_shipment to see where "
                    "it is and whether it counts as lost."
                )

        async with as_customer(pool, user_id) as conn:
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"case:{order['id']}",)
            )
            cur = await conn.execute(
                "SELECT response FROM idempotency_keys WHERE user_id = %s AND key = %s "
                "AND tool_name = 'report_missing_delivery'",
                (user_id, idempotency_key),
            )
            if done := await cur.fetchone():
                return done["response"]
            cur = await conn.execute(
                "SELECT c.id, c.status, c.ticket_id, t.status = 'open' AS with_human FROM cases c "
                "LEFT JOIN tickets t ON t.id = c.ticket_id "
                "WHERE c.order_id = %s ORDER BY c.created_at DESC LIMIT 1 "
                "FOR UPDATE OF c",  # a worker may be closing it; also keeps the events in order
                (order["id"],),
            )
            case = await cur.fetchone()
            if case and case["status"] == "handed_over" and case["with_human"]:
                raise ToolInputError(
                    f"A human agent is already working on this (ticket {case['ticket_id']}). Pass on "
                    "anything new with create_ticket; it is added to that ticket."
                )
            is_new = case is None or case["status"] != "open"
            if is_new:
                cur = await conn.execute(
                    "INSERT INTO cases (id, user_id, session_id, order_id) VALUES ('CASE-' || "
                    "nextval('case_seq'), %s, COALESCE((SELECT session_id FROM action_requests "
                    "WHERE id = %s), ''), %s) RETURNING id",
                    (user_id, idempotency_key, order["id"]),
                )
                case = await cur.fetchone()
            await conn.execute(
                "INSERT INTO case_events (case_id, source, text) VALUES (%s, 'customer', %s)",
                (case["id"], information),
            )
            await conn.execute("UPDATE cases SET wake_at = now() WHERE id = %s", (case["id"],))
            response = {
                "case_id": case["id"],
                "order_id": order["id"],
                "status": "opened" if is_new else "information added",
                "next": "The carrier is asked to investigate. This usually takes a few days; the customer "
                "gets a notification as soon as there is news and does not have to ask again."
                if is_new
                else "The case goes on with this information; the customer gets a notification.",
            }
            await conn.execute(
                "INSERT INTO idempotency_keys (user_id, key, tool_name, request_hash, response) "
                "VALUES (%s, %s, 'report_missing_delivery', '', %s)",
                (user_id, idempotency_key, Jsonb(response)),
            )
        return response

    return server

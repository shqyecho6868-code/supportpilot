"""What human agents work with: the open tickets, everything known about one, and an answer to the customer.

The handover is put together from what is on record (actions, case, messages), by code. Nobody has to trust a
model's account of what was done, or ask the customer again.
"""

from typing import Any

from psycopg_pool import AsyncConnectionPool

DONE = ("succeeded",)
OPEN = ("pending_confirmation", "approved", "executing", "unknown")


class TicketClosed(Exception):
    pass


class StaffDesk:
    def __init__(self, pool: AsyncConnectionPool):
        self._pool = pool  # not limited to one customer: staff see everybody's tickets

    async def tickets(self, status: str) -> list[dict[str, Any]]:
        return await self._all(
            "SELECT t.id, t.subject, t.priority, t.status, t.order_id, t.created_at, c.name AS customer "
            "FROM tickets t JOIN customers c ON c.id = t.customer_id WHERE t.status = %s "
            "ORDER BY t.priority = 'high' DESC, t.created_at LIMIT 100",
            status,
        )

    async def handover(self, ticket_id: str) -> dict[str, Any] | None:
        found = await self._all(
            """
            SELECT t.id, t.subject, t.description, t.priority, t.status, t.order_id, t.created_at,
                   t.customer_id, c.name AS customer, k.id AS case_id,
                   (SELECT a.session_id FROM action_requests a WHERE a.user_id = t.customer_id
                      AND (a.ticket_id = t.id OR a.result->>'ticket_id' = t.id)
                    ORDER BY a.created_at DESC LIMIT 1) AS session_id
            FROM tickets t JOIN customers c ON c.id = t.customer_id LEFT JOIN cases k ON k.ticket_id = t.id
            WHERE t.id = %s
            """,
            ticket_id,
        )
        if not found:
            return None
        ticket = found[0]
        # About the same order; for a ticket without one, from the same conversation.
        actions = await self._all(
            "SELECT id, tool, target, status, summary, message, staff_note, created_at FROM action_requests "
            "WHERE user_id = %s AND tool <> 'create_ticket' "
            "AND CASE WHEN %s::text IS NULL THEN session_id = %s ELSE target = %s END ORDER BY created_at",
            ticket["customer_id"], ticket["order_id"], ticket["session_id"], ticket["order_id"],
        )  # fmt: skip
        return {
            "ticket": {k: v for k, v in ticket.items() if k not in ("case_id", "session_id")},
            "done": [a for a in actions if a["status"] in DONE],
            "open": [a for a in actions if a["status"] in OPEN],
            "not_done": [a for a in actions if a["status"] not in DONE + OPEN],
            "case": await self._all(
                "SELECT created_at AS at, source, text FROM case_events WHERE case_id = %s ORDER BY id",
                ticket["case_id"],
            ),
            "conversation": await self._all(
                "SELECT * FROM (SELECT id, role, content, created_at FROM messages WHERE session_id = %s "
                "AND user_id = %s ORDER BY turn_seq DESC, role LIMIT 10) m ORDER BY id",
                ticket["session_id"],
                ticket["customer_id"],
            ),
            "replies": await self._all(
                "SELECT r.text, s.name AS staff, r.created_at FROM ticket_replies r "
                "JOIN staff s ON s.id = r.staff_id WHERE r.ticket_id = %s ORDER BY r.id",
                ticket_id,
            ),
        }

    async def reply(self, ticket_id: str, staff_id: str, text: str, *, close: bool) -> bool:
        """Answer the customer: stored with the ticket and sent as a notification. False: no such ticket."""
        async with self._pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT t.customer_id, t.status, (SELECT name FROM staff WHERE id = %s) AS staff, "
                "(SELECT k.id FROM cases k WHERE k.ticket_id = t.id LIMIT 1) AS case_id "
                "FROM tickets t WHERE t.id = %s FOR UPDATE",
                (staff_id, ticket_id),
            )
            ticket = await cur.fetchone()
            if ticket is None:
                return False
            if ticket["status"] != "open":
                raise TicketClosed(ticket_id)
            await conn.execute(
                "INSERT INTO ticket_replies (ticket_id, staff_id, text) VALUES (%s, %s, %s)",
                (ticket_id, staff_id, text),
            )
            await conn.execute(
                "INSERT INTO notifications (user_id, case_id, text) VALUES (%s, %s, %s)",
                (ticket["customer_id"], ticket["case_id"], f"{ticket['staff']} about {ticket_id}: {text}"),
            )
            if close:
                await conn.execute("UPDATE tickets SET status = 'closed' WHERE id = %s", (ticket_id,))
        return True

    async def _all(self, query: str, *params: Any) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            return await (await conn.execute(query, params)).fetchall()

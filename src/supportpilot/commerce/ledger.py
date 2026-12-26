"""The provider's books: captured payments, refunds and tracking events, in SQLite."""

import datetime as dt
import sqlite3
import threading
import uuid
from typing import Any

# (order, amount in cents, method). A card is charged when the order ships, so pending and cancelled
# orders have no payment.
PAYMENTS = [
    ("ORD-1002", 3198, "Visa ending 4242"),
    ("ORD-1003", 4499, "Visa ending 4242"),
    ("ORD-2003", 3897, "PayPal"),
    ("ORD-3001", 11999, "Mastercard ending 5100"),
    ("ORD-4001", 24999, "Visa ending 1881"),
    ("ORD-5001", 3499, "PayPal"),
    ("ORD-6001", 3198, "Visa ending 6011"),
    ("ORD-6002", 24999, "Visa ending 6011"),
    ("ORD-6003", 2499, "Visa ending 6011"),
    ("ORD-7001", 8999, "PayPal"),
    ("ORD-7002", 9499, "PayPal"),
    ("ORD-7003", 4999, "PayPal"),
    ("ORD-7004", 1599, "PayPal"),
    ("ORD-8001", 4500, "Visa ending 8008"),
    ("ORD-8002", 7999, "Visa ending 8008"),
    ("ORD-8003", 9499, "Visa ending 8008"),
    ("ORD-8004", 3499, "Visa ending 8008"),
    ("ORD-8005", 2599, "Visa ending 8008"),
    ("ORD-9001", 4500, "Amex ending 9001"),
    ("ORD-9002", 3999, "Amex ending 9001"),
    ("ORD-9003", 2599, "Amex ending 9001"),
    ("ORD-9004", 3198, "Amex ending 9001"),
    ("ORD-9005", 24999, "Amex ending 9001"),
    ("ORD-9007", 32999, "Amex ending 9001"),
    ("ORD-9008", 1299, "Amex ending 9001"),
    ("ORD-9009", 3499, "Amex ending 9001"),
    ("ORD-9011", 2499, "Amex ending 9001"),
]
# Charges that do not belong to the one payment of an order: (order, cents, status, what it is).
EXTRA_CHARGES = [
    ("ORD-8004", 3499, "captured", "second capture of the same order"),
    ("ORD-9008", 1299, "captured", "second capture of the same order"),
    ("ORD-7003", 4999, "authorized", "authorization, released by the bank; no money was taken"),
]
# tracking number -> (expected delivery in days from now, [(days ago, event, place)]). Relative, so the
# data does not age: a parcel that moves today still moves today next month.
SHIPMENTS: dict[str, tuple[float, list[tuple[float, str, str]]]] = {
    "1Z999AA10123456784": (2, [(4, "picked_up", "Portland, OR"), (0.5, "in_transit", "Eugene, OR")]),
    "9400111899223197428490": (
        -15,
        [(20, "picked_up", "Portland, OR"), (15, "delivered", "Springfield, OR")],
    ),
    "794699999999": (-25, [(30, "picked_up", "Reno, NV"), (25, "delivered", "Mountain View, CA")]),
    "794644444444": (3, [(3, "picked_up", "Newark, NJ"), (1, "in_transit", "New York, NY")]),
    "1Z999AA10987654321": (-40, [(45, "picked_up", "Gary, IN"), (40, "delivered", "Chicago, IL")]),
    "1Z999AA10555555555": (-7, [(12, "picked_up", "Reno, NV"), (7, "delivered", "Santa Monica, CA")]),
    "1Z999AA10600000001": (-5, [(12, "picked_up", "Reno, NV"), (10, "in_transit", "Denver, CO")]),
    "1Z999AA10600000002": (-6, [(13, "picked_up", "Reno, NV"), (11, "in_transit", "Denver, CO")]),
    "1Z999AA10600000003": (1, [(3, "picked_up", "Reno, NV"), (0.3, "in_transit", "Austin, TX")]),
    "794600000701": (-4, [(11, "picked_up", "Newark, NJ"), (9, "in_transit", "Memphis, TN")]),
    "794600000702": (-3, [(11, "picked_up", "Newark, NJ"), (9, "in_transit", "Memphis, TN")]),
    "794600000703": (-3, [(10, "picked_up", "Newark, NJ"), (8, "in_transit", "Memphis, TN")]),
    "1Z999AA10800000001": (-6, [(13, "picked_up", "Reno, NV"), (11, "in_transit", "Denver, CO")]),
    "1Z999AA10800000002": (-5, [(12, "picked_up", "Reno, NV"), (9, "in_transit", "Denver, CO")]),
    "1Z999AA10800000003": (-5, [(12, "picked_up", "Reno, NV"), (9, "in_transit", "Omaha, NE")]),
    "1Z999AA10800000004": (-1, [(5, "picked_up", "Reno, NV"), (1, "delivered", "Seattle, WA")]),
    "1Z999AA10800000005": (1, [(3, "picked_up", "Reno, NV"), (0.3, "in_transit", "Boise, ID")]),
    "794600000900": (-6, [(13, "picked_up", "Reno, NV"), (11, "in_transit", "Denver, CO")]),
    "794600000901": (-5, [(12, "picked_up", "Reno, NV"), (9, "in_transit", "Omaha, NE")]),
    "794600000902": (1, [(3, "picked_up", "Reno, NV"), (0.4, "in_transit", "Pittsburgh, PA")]),
    "794600000903": (-4, [(8, "picked_up", "Reno, NV"), (4, "delivered", "Philadelphia, PA")]),
    "794600000904": (-6, [(14, "picked_up", "Gary, IN"), (10, "in_transit", "Columbus, OH")]),
    "794600000906": (-1, [(5, "picked_up", "Reno, NV"), (1, "delivered", "Philadelphia, PA")]),
    "794600000907": (-14, [(19, "picked_up", "Reno, NV"), (14, "delivered", "Philadelphia, PA")]),
    "794600000908": (-46, [(53, "picked_up", "Newark, NJ"), (51, "in_transit", "Trenton, NJ")]),
    "794600000910": (-4, [(11, "picked_up", "Reno, NV"), (8, "in_transit", "Chicago, IL")]),
    "794600000704": (-45, [(52, "picked_up", "Newark, NJ"), (50, "in_transit", "Memphis, TN")]),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS payments (
    id TEXT PRIMARY KEY, order_ref TEXT NOT NULL UNIQUE, amount_cents INTEGER NOT NULL,
    currency TEXT NOT NULL, method TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS refunds (
    id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE,
    payment_id TEXT NOT NULL REFERENCES payments(id), amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS investigations (
    tracking_number TEXT PRIMARY KEY, status TEXT NOT NULL, liable INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS investigation_messages (
    id TEXT PRIMARY KEY, tracking_number TEXT NOT NULL, sender TEXT NOT NULL,
    text TEXT NOT NULL, key TEXT UNIQUE, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS declined (idempotency_key TEXT PRIMARY KEY, code TEXT NOT NULL);
"""


class Ledger:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._db.executescript(_SCHEMA)
        self._seed()

    def _seed(self) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO payments VALUES (?, ?, ?, 'USD', ?)",
            [(f"pay_{order.lower()}", order, cents, method) for order, cents, method in PAYMENTS],
        )

    def reset(self) -> None:
        with self._lock:
            self._db.executescript(
                "DELETE FROM refunds; DELETE FROM payments; DELETE FROM declined;"
                " DELETE FROM investigations; DELETE FROM investigation_messages;"
            )
            self._seed()

    def payment(self, order_ref: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT p.*, COALESCE((SELECT sum(amount_cents) FROM refunds r "
                "WHERE r.payment_id = p.id), 0) AS refunded_cents FROM payments p WHERE order_ref = ?",
                (order_ref,),
            ).fetchone()
        return dict(row) if row else None

    def write_to_carrier(self, tracking_number: str, text: str, key: str) -> dict[str, Any]:
        """Open an investigation, or add to it. The same key is taken once."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO investigations (tracking_number, status) VALUES (?, 'open')",
                (tracking_number,),
            )
            self._message(tracking_number, "store", text, key)
        return self.investigation(tracking_number)

    def carrier_reply(self, tracking_number: str, text: str, *, final: bool, liable: bool) -> str:
        with self._lock:
            self._db.execute(
                "UPDATE investigations SET status = ?, liable = ? WHERE tracking_number = ?",
                ("closed" if final else "open", int(liable), tracking_number),
            )
            return self._message(tracking_number, "carrier", text, None)

    def _message(self, tracking_number: str, sender: str, text: str, key: str | None) -> str:
        message_id = f"msg_{uuid.uuid4().hex}"
        self._db.execute(
            "INSERT OR IGNORE INTO investigation_messages (id, tracking_number, sender, text, key, at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (message_id, tracking_number, sender, text, key, dt.datetime.now(dt.UTC).isoformat()),
        )
        return message_id

    def investigation(self, tracking_number: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM investigations WHERE tracking_number = ?", (tracking_number,)
            ).fetchone()
            messages = self._db.execute(
                "SELECT id, sender, text, at FROM investigation_messages "
                "WHERE tracking_number = ? ORDER BY rowid",
                (tracking_number,),
            ).fetchall()
        if row is None:
            return None
        return {
            "status": row["status"],
            # Whether the carrier accepts that it lost or misdelivered the package. A field, not a phrase in
            # a message: money depends on it.
            "carrier_liable": bool(row["liable"]),
            "messages": [dict(m) for m in messages],
        }

    def charges(self, order_refs: list[str]) -> list[dict[str, Any]]:
        """Everything that shows up on the customer's statement for these orders."""
        main = [p for ref in order_refs if (p := self.payment(ref))]
        return [
            {"order_id": p["order_ref"], "amount_cents": p["amount_cents"], "status": "captured",
             "method": p["method"], "refunded_cents": p["refunded_cents"]}
            for p in main
        ] + [
            {"order_id": order, "amount_cents": cents, "status": status, "note": note}
            for order, cents, status, note in EXTRA_CHARGES
            if order in order_refs
        ]  # fmt: skip

    def refund(self, idempotency_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM refunds WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
        return dict(row) if row else None

    def refunds(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT r.*, p.order_ref FROM refunds r JOIN payments p ON p.id = r.payment_id "
                "ORDER BY r.created_at, r.id"
            ).fetchall()
        return [dict(r) for r in rows]

    def create_refund(
        self, payment_id: str, amount_cents: int, idempotency_key: str, *, decline: str | None = None
    ) -> dict[str, Any]:
        """Refund once per key. ``{"status": "succeeded" | "declined", ...}``: both are final, so the same
        key gets the same answer again. ``decline``: refuse with this code."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                answer = self._answer(payment_id, amount_cents, idempotency_key, decline)
                self._db.execute("COMMIT")
                return answer
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def _answer(self, payment_id: str, amount_cents: int, key: str, decline: str | None) -> dict[str, Any]:
        row = self._db.execute("SELECT code FROM declined WHERE idempotency_key = ?", (key,)).fetchone()
        if row:
            return {"status": "declined", "code": row["code"]}
        if decline:
            answer = {"status": "declined", "code": decline}
        else:
            answer = self._create(payment_id, amount_cents, key)
        if answer["status"] == "declined" and answer["code"] != "idempotency_key_reused":
            self._db.execute("INSERT INTO declined VALUES (?, ?)", (key, answer["code"]))
        return answer

    def _create(self, payment_id: str, amount_cents: int, key: str) -> dict[str, Any]:
        done = self._db.execute("SELECT * FROM refunds WHERE idempotency_key = ?", (key,)).fetchone()
        if done:
            if (done["payment_id"], done["amount_cents"]) != (payment_id, amount_cents):
                return {"status": "declined", "code": "idempotency_key_reused"}
            return {"status": "succeeded", "refund_id": done["id"], "amount_cents": amount_cents}
        payment = self._db.execute(
            "SELECT p.amount_cents - COALESCE((SELECT sum(amount_cents) FROM refunds r "
            "WHERE r.payment_id = p.id), 0) AS remaining FROM payments p WHERE id = ?",
            (payment_id,),
        ).fetchone()
        if payment is None:
            return {"status": "declined", "code": "payment_not_found"}
        if amount_cents > payment["remaining"]:
            return {"status": "declined", "code": "amount_exceeds_remaining"}
        refund_id = f"re_{uuid.uuid4().hex[:12]}"
        self._db.execute(
            "INSERT INTO refunds VALUES (?, ?, ?, ?, ?)",
            (refund_id, key, payment_id, amount_cents, dt.datetime.now(dt.UTC).isoformat()),
        )
        return {"status": "succeeded", "refund_id": refund_id, "amount_cents": amount_cents}


def track(tracking_number: str, now: dt.datetime | None = None) -> dict[str, Any] | None:
    shipment = SHIPMENTS.get(tracking_number)
    if shipment is None:
        return None
    now = now or dt.datetime.now(dt.UTC)
    expected, events = shipment
    return {
        "tracking_number": tracking_number,
        "status": events[-1][1],
        "expected_delivery": (now + dt.timedelta(days=expected)).isoformat(timespec="seconds"),
        "last_movement_at": (now - dt.timedelta(days=events[-1][0])).isoformat(timespec="seconds"),
        "events": [
            {
                "at": (now - dt.timedelta(days=days)).isoformat(timespec="seconds"),
                "event": event,
                "place": place,
            }
            for days, event, place in events
        ],
    }

"""What the assistant may do on its own: pure functions from facts to a decision.

No I/O and no model here, so every rule can be tested on its own and the same facts always give the same
answer. The model only asks; the amount, the dates and the limits are worked out in code.
"""

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Literal

Verdict = Literal["confirm", "allow", "deny", "human"]

LOST_AFTER_DAYS = 7  # no movement for this long (kb/policies/shipping.md, "Lost packages")
CLAIM_WITHIN_DAYS = 30  # after the expected delivery date


@dataclass(frozen=True)
class Decision:
    """``confirm``: ask the customer, then do it. ``allow``: do it. ``deny``: not possible, and why.
    ``human``: possible, but not for the assistant to decide."""

    verdict: Verdict
    code: str = "ok"
    message: str = ""
    terms: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RefundLimits:
    per_refund_cents: int = 10_000
    per_customer_cents: int = 20_000  # over ``window_days``
    window_days: int = 30


@dataclass(frozen=True)
class Shipment:
    status: str
    last_movement_at: dt.datetime
    expected_delivery: dt.datetime

    @classmethod
    def parse(cls, data: dict[str, Any]) -> "Shipment":
        return cls(
            status=data["status"],
            last_movement_at=dt.datetime.fromisoformat(data["last_movement_at"]),
            expected_delivery=dt.datetime.fromisoformat(data["expected_delivery"]),
        )


@dataclass(frozen=True)
class RefundFacts:
    now: dt.datetime
    order_id: str
    order_status: str
    shipment: Shipment | None
    payment: dict[str, Any] | None  # the provider's record: id, amount_cents, refunded_cents, method
    earlier: str | None = None  # status of another refund of this order that was or may have been made
    refunded_cents: int = 0  # by this customer within the window, results still unknown included
    provider_failing: bool = False  # circuit breaker
    package_found: bool = False  # the customer has told us that they have the package after all
    carrier_liable: bool = False  # the carrier's own system says that it lost or misdelivered the package


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def lost_package(shipment: Shipment, now: dt.datetime, *, carrier_liable: bool = False) -> Decision:
    """The store's rule for lost packages, from the carrier's scans and never from what anyone says."""
    if shipment.status == "delivered" and carrier_liable:
        return Decision("confirm", "carrier_liable", "The carrier accepts that it misdelivered the package.")
    if shipment.status == "delivered":
        return Decision(
            "human",
            "marked_delivered",
            "The carrier marked this package as delivered. If it did not arrive, a human agent has to "
            "look into it with the carrier.",
        )
    quiet = now - shipment.last_movement_at
    if quiet < dt.timedelta(days=LOST_AFTER_DAYS):
        due = shipment.last_movement_at + dt.timedelta(days=LOST_AFTER_DAYS)
        return Decision(
            "deny",
            "not_lost_yet",
            f"The package last moved on {shipment.last_movement_at:%B %-d}. It counts as lost after "
            f"{LOST_AFTER_DAYS} days without movement, so not before {due:%B %-d}.",
        )
    if now > shipment.expected_delivery + dt.timedelta(days=CLAIM_WITHIN_DAYS):
        return Decision(
            "human",
            "claim_too_late",
            f"Lost packages must be reported within {CLAIM_WITHIN_DAYS} days of the expected delivery "
            f"date ({shipment.expected_delivery:%B %-d}); an exception is for a human agent to decide.",
        )
    return Decision(
        "confirm",
        "lost",
        f"No movement since {shipment.last_movement_at:%B %-d}: the package counts as lost.",
    )


def decide_refund(facts: RefundFacts, limits: RefundLimits) -> Decision:
    """Full refund of an order whose package is lost, or was misdelivered as the carrier admits."""
    if facts.earlier == "succeeded":
        return Decision("deny", "already_refunded", f"Order {facts.order_id} was already refunded.")
    if facts.earlier:
        return Decision(
            "deny",
            "refund_in_progress",
            f"A refund of order {facts.order_id} was already requested and its result is being checked. "
            "Do not request it again.",
        )
    if facts.order_status in ("pending", "cancelled"):
        return Decision(
            "deny",
            "not_charged",
            f"Order {facts.order_id} is {facts.order_status}: the customer is only charged when an order "
            "ships, so there is nothing to refund.",
        )
    if facts.shipment is None:
        return Decision("human", "no_tracking", "There is no tracking information for this order.")
    lost = lost_package(facts.shipment, facts.now, carrier_liable=facts.carrier_liable)
    if lost.verdict != "confirm":
        return lost
    if facts.package_found:
        return Decision(
            "human",
            "package_found",
            "The customer told us earlier that this package has turned up, so a human agent has to decide.",
        )
    if facts.payment is None:
        return Decision("human", "no_payment", "No payment was found for this order.")
    if facts.payment["refunded_cents"]:
        # Refunded by someone else, e.g. an agent in the provider's own tools.
        return Decision(
            "human", "refunded_elsewhere", "The payment provider already shows a refund for this order."
        )
    amount = facts.payment["amount_cents"]
    if facts.provider_failing:
        return Decision(
            "human", "provider_failing", "Automatic refunds are paused because of payment provider problems."
        )
    if amount > limits.per_refund_cents:
        return Decision(
            "human",
            "over_refund_limit",
            f"{money(amount)} is over the {money(limits.per_refund_cents)} limit for automatic refunds.",
        )
    if facts.refunded_cents + amount > limits.per_customer_cents:
        return Decision(
            "human",
            "over_customer_limit",
            f"With this one the customer's refunds in {limits.window_days} days would pass the "
            f"{money(limits.per_customer_cents)} limit for automatic refunds.",
        )
    terms = {
        "payment_id": facts.payment["id"],
        "amount_cents": amount,
        "currency": facts.payment["currency"],
        "refund_to": facts.payment["method"],
    }
    if lost.code == "carrier_liable":
        terms["reason"] = lost.message
    return Decision("confirm", lost.code, lost.message, terms)


def decide_address(order: dict[str, Any], address: dict[str, Any]) -> Decision:
    """Change of the shipping address; ``order`` as get_order returns it."""
    if order["status"] != "pending":
        return Decision(
            "deny",
            "not_pending",
            f"Order {order['order_id']} is {order['status']}; "
            "the address can only be changed while the order is pending.",
        )
    if order["shipping_address"] == address:
        return Decision(
            "deny",
            "same_address",
            f"The shipping address of {order['order_id']} is already this address; nothing to change.",
        )
    return Decision("confirm", terms={"current_address": order["shipping_address"], "new_address": address})

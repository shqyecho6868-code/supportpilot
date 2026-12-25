"""The rules for refunds and address changes, as plain functions."""

import datetime as dt
from dataclasses import replace

import pytest

from supportpilot.policy import RefundFacts, RefundLimits, Shipment, decide_address, decide_refund

NOW = dt.datetime(2026, 12, 25, 12, tzinfo=dt.UTC)


def days(n):
    return NOW - dt.timedelta(days=n)


LOST = Shipment("in_transit", last_movement_at=days(10), expected_delivery=days(5))
PAID = {
    "id": "pay_1",
    "amount_cents": 3198,
    "refunded_cents": 0,
    "currency": "USD",
    "method": "Visa ending 1",
}
FACTS = RefundFacts(NOW, "ORD-1", "shipped", LOST, PAID)


def test_lost_package_is_refunded_in_full_after_confirmation():
    decision = decide_refund(FACTS, RefundLimits())
    assert decision.verdict == "confirm"
    assert decision.terms == {
        "payment_id": "pay_1",
        "amount_cents": 3198,
        "currency": "USD",
        "refund_to": "Visa ending 1",
    }


def paid(cents, refunded=0):
    return {"payment": {**PAID, "amount_cents": cents, "refunded_cents": refunded}}


def shipment(**changes):
    return {"shipment": replace(LOST, **changes)}


@pytest.mark.parametrize(
    ("changes", "verdict", "code"),
    [
        # Limits: exactly at the limit is still fine.
        (paid(10_000), "confirm", "lost"),
        (paid(10_001), "human", "over_refund_limit"),
        (paid(5_000) | {"refunded_cents": 15_000}, "confirm", "lost"),
        (paid(5_000) | {"refunded_cents": 15_001}, "human", "over_customer_limit"),
        # Lost means seven full days without a scan, whatever the customer says.
        (shipment(last_movement_at=days(7)), "confirm", "lost"),
        (shipment(last_movement_at=days(7) + dt.timedelta(seconds=1)), "deny", "not_lost_yet"),
        (shipment(last_movement_at=NOW + dt.timedelta(hours=1)), "deny", "not_lost_yet"),  # clocks differ
        (shipment(status="delivered"), "human", "marked_delivered"),
        (shipment(expected_delivery=days(30)), "confirm", "lost"),
        (shipment(expected_delivery=days(31)), "human", "claim_too_late"),
        ({"shipment": None}, "human", "no_tracking"),
        # Nothing was charged, or the money is back already.
        ({"order_status": "pending"}, "deny", "not_charged"),
        ({"order_status": "cancelled"}, "deny", "not_charged"),
        ({"payment": None}, "human", "no_payment"),
        (paid(3198, refunded=3198), "human", "refunded_elsewhere"),
        (paid(3198, refunded=1), "human", "refunded_elsewhere"),
        ({"earlier": "succeeded"}, "deny", "already_refunded"),
        ({"earlier": "unknown"}, "deny", "refund_in_progress"),
        ({"earlier": "executing"}, "deny", "refund_in_progress"),
        ({"provider_failing": True}, "human", "provider_failing"),
        # An earlier refund is reported as such even if the breaker is open or the amount is too high.
        ({"earlier": "unknown", "provider_failing": True} | paid(99_999), "deny", "refund_in_progress"),
    ],
)
def test_refund_rules(changes, verdict, code):
    decision = decide_refund(replace(FACTS, **changes), RefundLimits())
    assert (decision.verdict, decision.code) == (verdict, code)
    assert decision.message
    assert bool(decision.terms) is (verdict == "confirm")


def test_address_rules():
    old, new = {"street": "1 A St"}, {"street": "2 B St"}
    order = {"order_id": "ORD-1", "status": "pending", "shipping_address": old}
    assert decide_address(order, new).terms == {"current_address": old, "new_address": new}
    assert decide_address(order, old).code == "same_address"
    assert decide_address({**order, "status": "shipped"}, new).code == "not_pending"


def test_rules_match_the_published_policy():
    """The numbers the code uses are the ones customers are told."""
    from pathlib import Path

    from supportpilot.policy import CLAIM_WITHIN_DAYS, LOST_AFTER_DAYS

    text = Path("kb/policies/shipping.md").read_text().split("## Lost packages")[1].split("##")[0]
    assert f"no movement for {LOST_AFTER_DAYS} days" in text
    assert f"within {CLAIM_WITHIN_DAYS} days of the expected delivery date" in text


def test_delivered_package_is_refunded_only_if_the_carrier_accepts_liability():
    delivered = replace(LOST, status="delivered")
    decision = decide_refund(replace(FACTS, shipment=delivered, carrier_liable=True), RefundLimits())
    assert (decision.verdict, decision.code) == ("confirm", "carrier_liable")
    assert "misdelivered" in decision.terms["reason"]
    # The limits hold as for any other refund.
    facts = replace(FACTS, shipment=delivered, carrier_liable=True, **paid(10_001))
    assert decide_refund(facts, RefundLimits()).code == "over_refund_limit"

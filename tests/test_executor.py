"""The executor: a refund is made at most once, and what is said about it is true."""

import asyncio
import datetime as dt
import os
import random
import uuid
from types import SimpleNamespace

import psycopg
import pytest

from supportpilot.commerce import servers
from supportpilot.commerce.servers import FAULT_MODES, Fault
from supportpilot.conversations import ConversationStore
from supportpilot.executor import Executor, ExecutorConfig
from supportpilot.handlers import build_handlers
from supportpilot.tools import ToolResult
from tests.conftest import ALICE, BOB, fetch_order, query

FRANK, GRACE = "cust_006", "cust_007"  # their packages are lost
ADDRESS = {"street": "1 Main St", "city": "Austin", "state": "TX", "postal_code": "78701", "country": "US"}


@pytest.fixture
def make_executor(pool, gateway, remote):
    def make(config=None, **handlers):
        config = config or ExecutorConfig(first_check_seconds=0)
        return Executor(
            pool, gateway, ConversationStore(pool), build_handlers(pool, gateway, remote, **handlers), config
        )

    return make


@pytest.fixture
def executor(make_executor):
    return make_executor()


async def _ask(executor, order="ORD-6001", user=FRANK, *, tool="refund_order", ttl=900, **args):
    return await executor.propose(
        f"act_{uuid.uuid4().hex}",
        user_id=user,
        session_id="s",
        turn_id=f"t_{uuid.uuid4().hex}",
        tool=tool,
        args={"order_id": order, **args},
        expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(seconds=ttl),
    )


async def _yes(executor, action):
    return await executor.confirm(action["id"], user_id=action["user_id"], approve=True)


async def _settle(executor, action, rounds=5):
    for _ in range(rounds):
        await query("UPDATE action_requests SET next_check_at = now() WHERE status = 'unknown'")
        await executor.reconcile_once()
    return await executor.get(action["id"])


async def _history(action):
    rows = await query("SELECT to_status FROM action_events WHERE action_id = %s ORDER BY id", action["id"])
    return [r["to_status"] for r in rows]


async def _tickets():
    return await query("SELECT id, order_id, description FROM tickets ORDER BY id")


# --- the normal way ------------------------------------------------------------------------------


async def test_refund_after_confirmation(executor, commerce):
    action = await _ask(executor)
    assert action["status"] == "pending_confirmation" and commerce.ledger.refunds() == []
    question = executor.question(action)
    assert question["amount"] == "$31.98" and question["refund_to"] == "Visa ending 6011"
    action = await _yes(executor, action)
    assert action["status"] == "succeeded" and action["result"]["amount"] == "$31.98"
    [refund] = commerce.ledger.refunds()
    assert (refund["order_ref"], refund["amount_cents"]) == ("ORD-6001", 3198)
    assert refund["idempotency_key"] == action["id"]
    assert await _history(action) == [
        "proposed",
        "pending_confirmation",
        "approved",
        "executing",
        "succeeded",
    ]


async def test_no_means_no(executor, commerce):
    action = await _ask(executor)
    rejected = await executor.confirm(action["id"], user_id=FRANK, approve=False)
    assert rejected["status"] == "rejected"
    assert (await _yes(executor, action))["status"] == "rejected"  # only the first answer counts
    assert commerce.ledger.refunds() == []


async def test_proposing_again_after_a_crash_is_the_same_action(executor):
    args = dict(
        user_id=FRANK, session_id="s", turn_id="t", tool="refund_order", args={"order_id": "ORD-6001"}
    )
    first = await executor.propose("act_1", **args)
    assert await executor.propose("act_1", **args) == first


async def test_other_customers_cannot_confirm_or_ask(executor, commerce):
    action = await _ask(executor)
    with pytest.raises(LookupError):
        await executor.confirm(action["id"], user_id=ALICE, approve=True)
    assert (await _ask(executor, user=ALICE))["code"] == "order_not_found"
    assert (await _ask(executor, order="ORD-9999"))["code"] == "order_not_found"
    assert commerce.ledger.refunds() == []


# --- at most once ----------------------------------------------------------------------------------


async def test_clicking_many_times_refunds_once(executor, commerce):
    action = await _ask(executor)
    results = await asyncio.gather(*(_yes(executor, action) for _ in range(8)))
    assert len(commerce.ledger.refunds()) == 1
    assert {r["status"] for r in results} <= {"succeeded", "executing"}
    assert (await executor.get(action["id"]))["status"] == "succeeded"


async def test_two_conversations_asking_at_once_refund_once(executor, commerce):
    first, second = await asyncio.gather(_ask(executor), _ask(executor))
    statuses = sorted([(await executor.get(a["id"]))["status"] for a in (first, second)])
    assert statuses == ["pending_confirmation", "superseded"]  # one question at a time
    await asyncio.gather(_yes(executor, first), _yes(executor, second))
    assert len(commerce.ledger.refunds()) == 1
    assert (await _ask(executor))["code"] == "already_refunded"


async def test_database_allows_one_refund_per_order(executor):
    """Even if every check in the code were wrong."""
    await _yes(executor, await _ask(executor))
    with pytest.raises(psycopg.errors.UniqueViolation):
        await query(
            "INSERT INTO action_requests (id, user_id, session_id, turn_id, tool, target, args, status) "
            "VALUES ('x', %s, 's', 't', 'refund_order', 'ORD-6001', '{}', 'executing')",
            FRANK,
        )


@pytest.mark.parametrize("mode", ["hang_before", "hang_after", "error_before", "error_after"])
async def test_lost_answer_is_unknown_until_it_is_looked_up(executor, commerce, mode):
    action = await _ask(executor)
    commerce.faults.append(Fault("create_refund", mode))
    action = await _yes(executor, action)
    assert action["status"] == "unknown"
    assert len(commerce.ledger.refunds()) == (1 if mode.endswith("after") else 0)
    content, is_error = executor.tool_result(action)
    assert "being checked" in content and not is_error
    # Asking again does not start a second refund while the first is open.
    assert (await _ask(executor))["code"] == "refund_in_progress"

    action = await _settle(executor, action)
    assert action["status"] == "succeeded" and len(commerce.ledger.refunds()) == 1
    assert (await _ask(executor))["code"] == "already_refunded"


async def test_request_that_arrives_after_it_was_sent_again(executor, commerce):
    """ "The provider does not know it" is no proof: the first request was still on its way."""
    action = await _ask(executor)
    commerce.faults.append(Fault("create_refund", "late", seconds=2))
    assert (await _yes(executor, action))["status"] == "unknown"
    assert commerce.ledger.refunds() == []
    assert (await _settle(executor, action, rounds=1))["status"] == "succeeded"
    await asyncio.sleep(1.8)
    assert commerce.calls.count("create_refund") == 2 and len(commerce.ledger.refunds()) == 1


async def test_process_that_died_after_sending(executor, commerce, monkeypatch):
    class Killed(BaseException):
        pass

    async def dies(*args, **kwargs):
        raise Killed

    action = await _ask(executor)
    with monkeypatch.context() as patch:
        patch.setattr(executor, "_settle", dies)  # sent and carried out, but never written down
        with pytest.raises(Killed):
            await _yes(executor, action)
    assert (await executor.get(action["id"]))["status"] == "executing"
    assert not await executor.reconcile_once()  # the lease: the sender might still be alive
    await query("UPDATE action_requests SET lease_until = now() - interval '1 s'")
    assert (await _settle(executor, action, rounds=1))["status"] == "succeeded"
    assert len(commerce.ledger.refunds()) == 1


async def test_several_instances_check_an_action_once_at_a_time(executor, make_executor, commerce):
    action = await _ask(executor)
    commerce.faults.append(Fault("create_refund", "hang_before"))
    await _yes(executor, action)
    commerce.calls.clear()
    assert sum(await asyncio.gather(*(make_executor().reconcile_once() for _ in range(5)))) == 1
    assert commerce.calls.count("create_refund") == 1


# --- failed is not unknown ---------------------------------------------------------------------------


async def test_clear_no_is_a_failure(executor, commerce):
    action = await _ask(executor)
    commerce.faults.append(Fault("create_refund", "decline"))
    action = await _yes(executor, action)
    assert (action["status"], action["code"]) == ("failed", "declined_by_provider")
    content, is_error = executor.tool_result(action)
    assert is_error and "No money was moved" in content
    assert commerce.ledger.refunds() == []


async def test_request_that_never_left_is_a_failure_and_can_be_repeated(executor, remote, commerce):
    action = await _ask(executor)
    working = remote.payments._target
    facts = executor._handlers["refund_order"].gather

    async def then_down(*args):
        found = await facts(*args)
        remote.payments._target = "http://127.0.0.1:9/mcp"  # nobody listens here
        return found

    object.__setattr__(executor._handlers["refund_order"], "gather", then_down)
    action = await _yes(executor, action)
    assert (action["status"], action["code"]) == ("failed", "not_sent")
    object.__setattr__(executor._handlers["refund_order"], "gather", facts)
    remote.payments._target = working
    again = await _yes(executor, await _ask(executor))
    assert again["status"] == "succeeded" and len(commerce.ledger.refunds()) == 1


async def test_failing_to_send_again_does_not_turn_unknown_into_failed(executor, remote, commerce):
    """The second request never left, but the first one did and may still arrive."""
    action = await _ask(executor)
    commerce.faults.append(Fault("create_refund", "hang_before"))
    await _yes(executor, action)
    real = remote.payments.write

    async def not_sent(*args):
        from supportpilot.remote import RemoteError

        raise RemoteError("payments", "create_refund", sent=False, reason="down")

    remote.payments.write = not_sent
    assert (await _settle(executor, action, rounds=2))["status"] == "unknown"
    remote.payments.write = real
    assert (await _settle(executor, action))["status"] == "succeeded"


async def test_provider_down_before_the_question(executor, remote, commerce):
    remote.carrier._target = "http://127.0.0.1:9/mcp"
    action = await _ask(executor)
    assert (action["status"], action["code"]) == ("denied", "facts_unavailable")
    assert not action["needs_human"] and await _tickets() == []


async def test_slow_sender_does_not_overrule_the_one_who_took_over(make_executor, commerce, monkeypatch):
    """The first sender stalls past its lease, another one sends (and gets no answer), then the first
    cannot connect: "never sent" is true for its own attempt only."""
    slow, other = make_executor(), make_executor()
    action = await _ask(slow)
    stalled, go_on = asyncio.Event(), asyncio.Event()

    async def stalls(*args, **kwargs):
        stalled.set()
        await go_on.wait()
        return ToolResult('{"status": "not_sent"}', False)

    monkeypatch.setattr(slow, "_gateway", SimpleNamespace(call=stalls))
    sending = asyncio.create_task(_yes(slow, action))
    await stalled.wait()
    await query("UPDATE action_requests SET lease_until = now() - interval '1 s'")
    commerce.faults.append(Fault("create_refund", "hang_after"))
    await other.reconcile_once()
    go_on.set()
    assert (await sending)["status"] == "unknown"
    assert (await _settle(other, action))["status"] == "succeeded" and len(commerce.ledger.refunds()) == 1


async def test_thousands_of_checks_later_the_result_is_still_accepted(make_executor, commerce):
    executor = make_executor(ExecutorConfig())  # the real, fractional waiting times
    commerce.faults.append(Fault("create_refund", "hang_after"))
    action = await _yes(executor, await _ask(executor))
    await query("UPDATE action_requests SET checks = 5000")
    assert (await _settle(executor, action, rounds=1))["status"] == "succeeded"


# --- limits and humans --------------------------------------------------------------------------------


async def test_over_the_limit_goes_to_a_human_with_one_ticket(executor, commerce):
    action = await _ask(executor, "ORD-6002")
    assert (action["status"], action["code"]) == ("denied", "over_refund_limit")
    content, is_error = executor.tool_result(action)
    assert is_error and action["ticket_id"] in content and "Nothing was changed" in content
    again = await _ask(executor, "ORD-6002")
    assert again["ticket_id"] == action["ticket_id"] and len(await _tickets()) == 1
    assert "create_refund" not in commerce.calls


async def test_confirming_at_once_cannot_pass_the_customers_limit(executor, commerce):
    """$89.99 + $94.99 + $49.99: any two fit under $200, all three do not."""
    actions = [await _ask(executor, order, GRACE) for order in ("ORD-7001", "ORD-7002", "ORD-7003")]
    assert {a["status"] for a in actions} == {"pending_confirmation"}
    results = await asyncio.gather(*(_yes(executor, a) for a in actions))
    assert sorted(r["status"] for r in results) == ["denied", "succeeded", "succeeded"]
    [denied] = [r for r in results if r["status"] == "denied"]
    assert denied["code"] == "over_customer_limit" and denied["ticket_id"]
    assert sum(r["amount_cents"] for r in commerce.ledger.refunds()) <= 20_000


async def test_refunds_with_unknown_result_count_towards_the_limit(executor, commerce):
    commerce.faults.append(Fault("create_refund", "hang_before", times=2))
    for order in ("ORD-7001", "ORD-7002"):
        assert (await _yes(executor, await _ask(executor, order, GRACE)))["status"] == "unknown"
    assert (await _ask(executor, "ORD-7003", GRACE))["code"] == "over_customer_limit"


async def test_human_refund_in_the_providers_tools_is_noticed(executor, commerce):
    commerce.ledger.create_refund("pay_ord-6001", 3198, "by-hand")
    assert (await _ask(executor))["code"] == "refunded_elsewhere"


async def test_package_that_turns_up_while_the_customer_decides(executor, commerce, monkeypatch):
    action = await _ask(executor)
    real = servers.track
    monkeypatch.setattr(servers, "track", lambda number: {**real(number), "status": "delivered"})
    action = await _yes(executor, action)
    assert (action["status"], action["code"]) == ("denied", "marked_delivered")
    assert action["ticket_id"] and commerce.ledger.refunds() == []


async def test_amount_that_changed_is_asked_again(executor, commerce):
    action = await _ask(executor)
    commerce.ledger._db.execute("UPDATE payments SET amount_cents = 2000 WHERE order_ref = 'ORD-6001'")
    action = await _yes(executor, action)
    assert (action["status"], action["code"]) == ("denied", "terms_changed")
    assert commerce.ledger.refunds() == []
    again = await _ask(executor)
    assert executor.question(again)["amount"] == "$20.00"


async def test_expired_question(executor, commerce):
    action = await _ask(executor, ttl=-1)
    assert (await _yes(executor, action))["status"] == "expired"
    other = await _ask(executor, ttl=-1)
    await executor.expire_questions()
    assert (await executor.get(other["id"]))["status"] == "expired"
    assert commerce.ledger.refunds() == []


async def test_result_that_stays_unknown_reaches_a_human_and_is_settled_later(
    make_executor, commerce, remote
):
    executor = make_executor(ExecutorConfig(first_check_seconds=0, human_after_seconds=0))
    action = await _ask(executor)
    commerce.faults.append(Fault("create_refund", "hang_after"))
    await _yes(executor, action)
    commerce.faults.append(Fault("get_refund", "error_before", times=4))
    action = await _settle(executor, action, rounds=2)
    assert action["status"] == "unknown" and action["ticket_id"]
    [ticket] = await _tickets()
    assert action["id"] in ticket["description"] and "before doing anything by hand" in ticket["description"]
    action = await _settle(executor, action)
    assert action["status"] == "succeeded" and len(commerce.ledger.refunds()) == 1
    [ticket] = await _tickets()
    assert ticket["description"].count("Settled by the system: the refund of $31.98") == 1


async def test_checks_back_off(make_executor, commerce):
    executor = make_executor(ExecutorConfig(first_check_seconds=100))
    commerce.faults.append(Fault("create_refund", "hang_before"))
    action = await _yes(executor, await _ask(executor))
    assert not await executor.reconcile_once()  # not due yet
    commerce.faults.append(Fault("get_refund", "error_before", times=99))
    waits = []
    for _ in range(4):
        await query("UPDATE action_requests SET next_check_at = now()")
        await executor.reconcile_once()
        [row] = await query("SELECT extract(epoch FROM next_check_at - now())::int AS s FROM action_requests")
        waits.append(round(row["s"], -1))
    assert waits == [200, 300, 300, 300]
    assert (await executor.get(action["id"]))["checks"] == 4


async def test_old_action_is_not_sent_again(make_executor, commerce):
    executor = make_executor(ExecutorConfig(first_check_seconds=0, resend_within_seconds=0))
    commerce.faults.append(Fault("create_refund", "hang_before"))
    action = await _yes(executor, await _ask(executor))
    await asyncio.sleep(0.01)
    action = await _settle(executor, action, rounds=1)
    assert (action["status"], action["code"]) == ("failed", "never_arrived") and action["ticket_id"]
    assert commerce.calls.count("create_refund") == 1


async def test_breaker_pauses_refunds_then_tries_one(make_executor, commerce, pool):
    executor = make_executor(breaker_failures=2, breaker_seconds=1)
    commerce.faults.append(Fault("create_refund", "hang_before", times=2))
    for order in ("ORD-7001", "ORD-7003"):
        assert (await _yes(executor, await _ask(executor, order, GRACE)))["status"] == "unknown"
    paused = await _ask(executor)
    assert (paused["code"], bool(paused["ticket_id"])) == ("provider_failing", True)
    assert commerce.calls.count("create_refund") == 2

    await asyncio.sleep(1.1)  # after the pause one is let through; it works, so the way is free again
    assert (await _yes(executor, await _ask(executor)))["status"] == "succeeded"
    async with pool.connection() as conn:
        assert not await executor._handlers["refund_order"]._provider_failing(conn)


# --- the state machine itself ------------------------------------------------------------------------


async def test_what_was_agreed_to_cannot_be_changed(executor):
    action = await _ask(executor)
    for change in (
        "terms = '{\"amount_cents\": 1}'",
        "args = '{}'",
        "target = 'ORD-1'",
        "user_id = 'cust_001'",
    ):
        with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
            await query(f"UPDATE action_requests SET {change} WHERE id = %s", action["id"])


async def test_impossible_transitions_are_refused(executor):
    action = await _ask(executor)
    for status in ("executing", "succeeded", "unknown", "proposed"):
        with pytest.raises(psycopg.errors.RaiseException, match="not allowed"):
            await query("UPDATE action_requests SET status = %s WHERE id = %s", status, action["id"])
    await executor.confirm(action["id"], user_id=FRANK, approve=False)
    with pytest.raises(psycopg.errors.RaiseException, match="not allowed"):
        await query("UPDATE action_requests SET status = 'approved' WHERE id = %s", action["id"])


async def test_address_change_uses_the_same_machine(executor, monkeypatch):
    action = await _ask(executor, "ORD-1001", ALICE, tool="update_address", **ADDRESS)
    assert executor.question(action)["new_address"] == ADDRESS
    assert (await _yes(executor, action))["status"] == "succeeded"
    shipped = await _ask(executor, "ORD-1002", ALICE, tool="update_address", **ADDRESS)
    assert shipped["code"] == "not_pending"
    assert (await _ask(executor, "ORD-1001", BOB, tool="update_address", **ADDRESS))["status"] == "denied"


async def test_order_that_ships_while_the_customer_decides(executor):
    action = await _ask(executor, "ORD-1001", ALICE, tool="update_address", **ADDRESS)
    await query("UPDATE orders SET status = 'shipped' WHERE id = 'ORD-1001'")
    assert (await _yes(executor, action))["code"] == "not_pending"


async def test_crash_before_the_ticket_is_made_up_for(executor, monkeypatch):
    async def no_ticket(action):
        return action

    with monkeypatch.context() as patch:
        patch.setattr(executor, "_with_ticket", no_ticket)
        action = await _ask(executor, "ORD-6002")
    assert action["ticket_id"] is None
    await query("UPDATE action_requests SET finished_at = now() - interval '1 hour'")
    await executor.finish_handovers()
    assert (await executor.get(action["id"]))["ticket_id"] == (await _tickets())[0]["id"]


async def test_crashing_ticket_tool_is_tried_again_until_a_human_knows(executor):
    """Regression: one database error while opening the ticket, and nobody was ever told."""
    await query("ALTER SEQUENCE ticket_seq RENAME TO broken")
    action = await _ask(executor, "ORD-6002")
    content, _ = executor.tool_result(action)
    assert action["ticket_id"] is None and "being passed on to a human agent" in content
    await query("ALTER SEQUENCE broken RENAME TO ticket_seq")
    await query("UPDATE action_requests SET next_check_at = now()")
    await query("UPDATE action_requests SET finished_at = now() - interval '1 hour' WHERE status = 'denied'")
    await executor.reconcile_once()
    await query("UPDATE action_requests SET next_check_at = now() WHERE status = 'denied'")
    await executor.finish_handovers()
    [ticket] = await _tickets()
    assert (await executor.get(action["id"]))["ticket_id"] == ticket["id"]


async def test_opening_the_same_ticket_from_two_places(make_executor, commerce, monkeypatch):
    """Regression: the poller and the request opened it at once, and one of them crashed."""
    here, poller = make_executor(), make_executor()

    async def later(action):
        return action

    with monkeypatch.context() as patch:
        patch.setattr(here, "_with_ticket", later)
        action = await _ask(here, "ORD-6002")
    await query("UPDATE action_requests SET finished_at = now() - interval '1 hour'")
    await asyncio.gather(*(e._with_ticket(action) for e in (here, poller, here, poller)))
    await poller.finish_handovers()
    assert len(await _tickets()) == 1 and (await here.get(action["id"]))["ticket_id"]


async def test_newer_address_waits_for_an_open_one(executor, monkeypatch):
    """Regression: the older change was sent again later and overwrote the newer one."""

    class Killed(BaseException):
        pass

    async def dies(*args, **kwargs):
        raise Killed

    old = await _ask(executor, "ORD-1001", ALICE, tool="update_address", **ADDRESS)
    with monkeypatch.context() as patch:
        patch.setattr(executor, "_send", dies)  # after "executing" was committed, before the tool ran
        with pytest.raises(Killed):
            await _yes(executor, old)
    new = {**ADDRESS, "street": "2 New St"}
    refused = await _ask(executor, "ORD-1001", ALICE, tool="update_address", **new)
    assert refused["code"] == "change_in_progress"
    await query("UPDATE action_requests SET lease_until = now() - interval '1 s' WHERE status = 'executing'")
    await executor.reconcile_once()
    await _yes(executor, await _ask(executor, "ORD-1001", ALICE, tool="update_address", **new))
    assert (await fetch_order("ORD-1001"))["address"]["street"] == "2 New St"


async def test_ticket_is_sent_even_if_the_process_died_right_after_recording_it(executor, monkeypatch):
    class Killed(BaseException):
        pass

    async def dies(*args, **kwargs):
        raise Killed

    args = {"subject": "a", "description": "b"}
    with monkeypatch.context() as patch:
        patch.setattr(executor, "_send", dies)
        with pytest.raises(Killed):
            await executor.run(
                "act_x", user_id=ALICE, session_id="s", turn_id="t", tool="create_ticket", args=args
            )
    await query("UPDATE action_requests SET lease_until = now() - interval '1 s'")
    await executor.reconcile_once()
    assert (await executor.get("act_x"))["status"] == "succeeded" and len(await _tickets()) == 1


async def test_only_one_refund_is_the_trial_after_a_pause(make_executor, commerce):
    executor = make_executor(breaker_failures=2, breaker_seconds=0.3)
    commerce.faults.append(Fault("create_refund", "hang_before", times=2))
    for order in ("ORD-7001", "ORD-7003"):
        await _yes(executor, await _ask(executor, order, GRACE))
    await asyncio.sleep(0.4)
    questions = [await _ask(executor), await _ask(executor, "ORD-7002", GRACE)]
    commerce.faults.append(Fault("create_refund", "hang_before"))
    results = await asyncio.gather(*(_yes(executor, q) for q in questions))
    assert commerce.calls.count("create_refund") == 3
    assert sorted(r["status"] for r in results) == ["denied", "unknown"]


@pytest.mark.parametrize("answer", [{"unexpected": 1}, {"refund": {"id": "re_1"}}, {"refund": "?"}])
async def test_unreadable_answer_still_reaches_a_human(make_executor, commerce, remote, answer):
    """Regression: only connection errors were expected, so the hand-over behind them was never reached."""
    executor = make_executor(ExecutorConfig(first_check_seconds=0, human_after_seconds=0))
    commerce.faults.append(Fault("create_refund", "hang_after"))
    action = await _yes(executor, await _ask(executor))
    real = remote.payments.read

    async def strange(tool, args):
        return answer if tool == "get_refund" else await real(tool, args)

    remote.payments.read = strange
    assert (await executor.current(action["id"]))["status"] == "unknown"
    action = await _settle(executor, action, rounds=1)
    assert action["status"] == "unknown" and action["ticket_id"]
    remote.payments.read = real
    assert (await _settle(executor, action))["status"] == "succeeded"


async def test_late_ticket_about_a_result_that_is_known_by_now(make_executor, commerce):
    """Regression: the ticket could not be opened at first; later it asked a human to look into a refund
    that had long been settled."""
    executor = make_executor(ExecutorConfig(first_check_seconds=0, human_after_seconds=0, lease_seconds=0))
    commerce.faults.append(Fault("create_refund", "hang_after"))
    action = await _yes(executor, await _ask(executor))
    commerce.faults.append(Fault("get_refund", "error_before", times=2))
    await query("ALTER SEQUENCE ticket_seq RENAME TO broken")
    await query("UPDATE action_requests SET next_check_at = now()")
    await executor.reconcile_once()
    await query("ALTER SEQUENCE broken RENAME TO ticket_seq")
    assert (await executor.get(action["id"]))["ticket_id"] is None
    assert (await executor.current(action["id"]))["status"] == "succeeded"
    await executor.finish_handovers()
    # The ticket had been written already; it is opened, and says that there is nothing left to do.
    await query("UPDATE action_requests SET next_check_at = NULL, finished_at = now() - interval '1 hour'")
    await executor.reconcile_once()
    await query("UPDATE action_requests SET next_check_at = NULL")
    await executor.finish_handovers()
    await executor.announce_results()
    [ticket] = await _tickets()
    assert "not known" in ticket["description"]
    assert "Settled by the system: the refund of $31.98" in ticket["description"]


async def test_no_ticket_if_the_result_came_before_anyone_wrote_one(executor, commerce):
    commerce.faults.append(Fault("create_refund", "hang_after"))
    action = await _yes(executor, await _ask(executor))
    await query("UPDATE action_requests SET needs_human = TRUE, staff_note = 'look for it by hand'")
    await executor.current(action["id"])
    await query("UPDATE action_requests SET finished_at = now() - interval '1 hour'")
    await executor.finish_handovers()
    assert await _tickets() == [] and not (await executor.get(action["id"]))["needs_human"]


async def test_unreadable_facts_change_nothing(executor, commerce, remote):
    async def strange(tool, args):
        return {"shipment": {"status": "in_transit"}}

    remote.carrier.read = strange
    action = await _ask(executor)
    assert (action["status"], action["code"]) == ("denied", "facts_unavailable")


async def test_ticket_opened_while_the_result_arrives_says_so(executor, commerce):
    commerce.faults.append(Fault("create_refund", "hang_after"))
    action = await _yes(executor, await _ask(executor))
    await query("UPDATE action_requests SET needs_human = TRUE, staff_note = 'look for it by hand'")
    stale = await executor.get(action["id"])
    await executor.current(action["id"])
    await executor.announce_results()
    await executor._with_ticket(stale)
    await executor.announce_results()
    [ticket] = await _tickets()
    assert "Settled by the system: the refund of $31.98" in ticket["description"]


# --- anything at any time ------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(int(os.getenv("RANDOM_SEEDS", "12"))))
async def test_random_faults_never_break_the_rules(make_executor, commerce, remote, seed):
    """Random requests, answers, faults, crashes and checks, several at the same time."""
    rng = random.Random(seed)
    remote.payments._timeout = remote.carrier._timeout = 0.08
    executors = [make_executor(ExecutorConfig(first_check_seconds=0, lease_seconds=0.3)) for _ in range(2)]
    orders = [("ORD-6001", FRANK), ("ORD-6002", FRANK), ("ORD-7001", GRACE), ("ORD-7002", GRACE),
              ("ORD-7003", GRACE), ("ORD-7004", GRACE)]  # fmt: skip
    asked: list[dict] = []

    async def step():
        executor = rng.choice(executors)
        match rng.choice(
            ["ask", "ask", "ask", "yes", "yes to all", "no", "fault", "check", "check", "crash"]
        ):
            case "ask":
                order, user = rng.choice(orders)
                asked.append(await _ask(executor, order, user))
            case "yes" if asked:
                await _yes(executor, rng.choice(asked))
            case "yes to all":  # as if the customer had a window open for each
                await asyncio.gather(*(_yes(rng.choice(executors), a) for a in asked[-6:]))
            case "no" if asked:
                action = rng.choice(asked)
                await executor.confirm(action["id"], user_id=action["user_id"], approve=False)
            case "fault":
                tool = rng.choice(["create_refund", "create_refund", "get_refund", "get_payment"])
                mode = rng.choice([m for m in FAULT_MODES if m != "slow"])
                commerce.faults.append(Fault(tool, mode, seconds=rng.random() * 0.4))
            case "check":
                await executor.reconcile_once()
            case "crash" if asked:
                task = asyncio.create_task(_yes(executor, rng.choice(asked)))
                await asyncio.sleep(rng.random() * 0.05)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    for _ in range(12):
        await asyncio.gather(*(step() for _ in range(3)))
        _check_books(commerce)

    commerce.faults.clear()
    await asyncio.sleep(0.45)  # late requests arrive and leases run out
    for _ in range(40):
        await query("UPDATE action_requests SET next_check_at = now() WHERE status = 'unknown'")
        if not await executors[0].reconcile_once():
            break
    _check_books(commerce)

    # In the end nothing is open, and our records say exactly what the provider's books say.
    rows = await query("SELECT * FROM action_requests WHERE tool = 'refund_order'")
    assert not [r for r in rows if r["status"] in ("approved", "executing", "unknown")]
    made = {r["id"] for r in rows if r["status"] == "succeeded"}
    assert made == {r["idempotency_key"] for r in commerce.ledger.refunds()}
    agreed = await query(
        "SELECT DISTINCT action_id FROM action_events WHERE from_status = 'pending_confirmation' "
        "AND to_status = 'approved'"
    )
    assert made <= {r["action_id"] for r in agreed}  # nothing without the customer's yes


def _check_books(commerce):
    refunds = commerce.ledger.refunds()
    assert len({r["order_ref"] for r in refunds}) == len(refunds)  # one per order
    assert all(r["amount_cents"] <= 10_000 for r in refunds)
    assert sum(r["amount_cents"] for r in refunds if r["order_ref"].startswith("ORD-7")) <= 20_000

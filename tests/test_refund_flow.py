"""A lost package from the first message to the money back, through the API."""

import asyncio
import datetime as dt
import uuid

import pytest

from supportpilot.actions import UNKNOWN
from supportpilot.commerce.servers import Fault
from supportpilot.llm.base import LLMTurn
from supportpilot.llm.rule_based import RuleBasedLLM
from tests.conftest import ALICE, chat, confirm, query, stored_messages

FRANK = "cust_006"
LINE = "refund_order(order_id=ORD-6001)"


@pytest.fixture
async def api(make_client):
    return await make_client(agent_architecture="single")


async def _refund(client, order="ORD-6001", session="s"):
    return await chat(client, FRANK, f"Please refund ORD-{order[-4:]}", session_id=session)


async def _check_now(app):
    await query("UPDATE action_requests SET next_check_at = now() WHERE status = 'unknown'")
    await app.state.ctx.executor.reconcile_once()


async def test_from_lost_package_to_refund(api, commerce):
    client, _ = api
    turn = await chat(client, FRANK, "ORD-6001 never arrived", session_id="s")
    assert "counts as lost" in turn["reply"] and turn["confirmation"] is None
    turn = await _refund(client)
    question = turn["confirmation"]
    assert (question["tool"], question["order_id"]) == ("refund_order", "ORD-6001")
    assert question["amount"] == "$31.98"
    assert commerce.ledger.refunds() == []
    resp = await confirm(client, FRANK, question["thread_id"], "approve")
    assert "$31.98 was refunded to Visa ending 6011" in resp.json()["reply"]
    assert len(commerce.ledger.refunds()) == 1
    assert (await stored_messages("s"))[-1]["actions"] == [f"{LINE} succeeded"]
    turn = await chat(client, FRANK, "Was my refund for ORD-6001 made?", session_id="s")
    assert "$31.98 refunded" in turn["reply"]


async def test_unknown_result_corrects_the_conversation_later(api, commerce):
    client, app = api
    question = (await _refund(client))["confirmation"]
    commerce.faults.append(Fault("create_refund", "hang_after"))
    resp = await confirm(client, FRANK, question["thread_id"], "approve")
    assert resp.status_code == 200 and "being checked" in resp.json()["reply"]
    [_, reply] = await stored_messages("s")
    assert reply["actions"] == [f"{LINE} {UNKNOWN}"]
    # Nothing is built on the turn while its result is open.
    assert await app.state.ctx.store.turns_between("s", after=0) == []
    turn = await chat(client, FRANK, "Was my refund for ORD-6001 made?", session_id="s2")
    assert "being checked" in turn["reply"]

    await _check_now(app)
    [_, reply] = await stored_messages("s")
    assert reply["actions"] == [f"{LINE} succeeded"]
    assert reply["content"].endswith(
        "[Update: the refund of $31.98 for ORD-6001 to Visa ending 6011 was made.]"
    )
    assert len(commerce.ledger.refunds()) == 1
    [turn] = await app.state.ctx.store.turns_between("s", after=0)
    assert turn.actions == [f"{LINE} succeeded"]
    listed = (await client.get("/actions", headers={"X-User-Id": FRANK})).json()["actions"]
    assert [(a["target"], a["status"]) for a in listed] == [("ORD-6001", "succeeded")]
    assert (await client.get("/actions", headers={"X-User-Id": ALICE})).json() == {"actions": []}


async def test_result_that_arrives_while_the_answer_is_written(make_client, commerce):
    """The answer says "being checked", the result is known before it is stored: no stale record."""
    writing, go_on = asyncio.Event(), asyncio.Event()

    class Slow(RuleBasedLLM):
        async def respond(self, system, messages, *args, **kwargs):
            if '"status": "unknown"' in str(messages[-1]["content"]):
                writing.set()
                await go_on.wait()
            return await super().respond(system, messages, *args, **kwargs)

    client, app = await make_client(llm=Slow(), agent_architecture="single")
    question = (await _refund(client))["confirmation"]
    commerce.faults.append(Fault("create_refund", "hang_after"))
    confirming = asyncio.create_task(confirm(client, FRANK, question["thread_id"], "approve"))
    await writing.wait()
    await _check_now(app)
    go_on.set()
    await confirming
    [_, reply] = await stored_messages("s")
    assert reply["actions"] == [f"{LINE} succeeded"] and "[Update: the refund" in reply["content"]


async def test_over_the_limit_opens_a_ticket_instead_of_asking(api, commerce):
    client, _ = api
    turn = await _refund(client, "ORD-6002")
    assert turn["confirmation"] is None and "TCK-" in turn["reply"] and "$100.00 limit" in turn["reply"]
    assert commerce.ledger.refunds() == []
    [_, reply] = await stored_messages("s")
    assert "FAILED: $249.99 is over" in reply["actions"][0]


async def test_package_that_still_moves_is_not_refunded(api, commerce):
    client, _ = api
    turn = await _refund(client, "ORD-6003")
    assert turn["confirmation"] is None and "counts as lost after 7 days" in turn["reply"]
    assert await query("SELECT 1 FROM tickets") == [] and commerce.ledger.refunds() == []


async def test_newer_question_replaces_the_older_one(api, commerce):
    client, _ = api
    old = (await _refund(client, session="s1"))["confirmation"]
    new = (await _refund(client, session="s2"))["confirmation"]
    resp = await confirm(client, FRANK, old["thread_id"], "approve")
    assert resp.status_code == 409 and resp.json()["detail"]["error"] == "confirmation_superseded"
    assert commerce.ledger.refunds() == []
    assert (await confirm(client, FRANK, new["thread_id"], "approve")).status_code == 200
    assert len(commerce.ledger.refunds()) == 1


async def test_yes_in_the_chat_is_not_a_confirmation(api, commerce):
    client, _ = api
    await _refund(client)
    await chat(client, FRANK, "Yes, go ahead", session_id="s")
    assert commerce.ledger.refunds() == []


async def test_expired_question_is_answered_with_410(make_client, commerce):
    client, _ = await make_client(agent_architecture="single", confirmation_ttl_seconds=0)
    question = (await _refund(client))["confirmation"]
    resp = await confirm(client, FRANK, question["thread_id"], "approve")
    assert resp.status_code == 410 and commerce.ledger.refunds() == []


async def test_provider_down_is_said_plainly(api, remote):
    client, _ = api
    remote.carrier._target = "http://127.0.0.1:9/mcp"
    turn = await _refund(client)
    assert turn["confirmation"] is None and "cannot be reached" in turn["reply"]
    turn = await chat(client, FRANK, "ORD-6001 never arrived", session_id="s")
    assert "not available right now" in turn["reply"]


async def test_routed_agents_can_refund_too(make_client, commerce):
    client, _ = await make_client(agent_architecture="routed")
    question = (await _refund(client))["confirmation"]
    await confirm(client, FRANK, question["thread_id"], "approve")
    assert len(commerce.ledger.refunds()) == 1


class Scripted(RuleBasedLLM):
    """Each step is the text of an answer, or the orders to call refund_order for."""

    def __init__(self, *steps):
        self.steps = list(steps)

    async def respond(self, system, messages, tools, on_text, **kwargs):
        step = self.steps.pop(0)
        if isinstance(step, str):
            on_text(step)
            return LLMTurn(content=[{"type": "text", "text": step}], stop_reason="end_turn")
        calls = [
            {
                "type": "tool_use",
                "id": f"t_{uuid.uuid4().hex}",
                "name": "refund_order",
                "input": {"order_id": o},
            }
            for o in step
        ]
        return LLMTurn(content=calls, stop_reason="tool_use")


GRACE = "cust_007"
TWO = (["ORD-7001", "ORD-7002"], "Both are done.")  # asked about one after the other


async def test_repeated_click_does_not_answer_the_next_question(make_client, commerce):
    """Regression: the second click approved a refund that the customer had not seen."""
    client, _ = await make_client(llm=Scripted(*TWO), agent_architecture="single")
    first = (await chat(client, GRACE, "refund both", session_id="s"))["confirmation"]
    answer = (first["thread_id"], "approve", first["action_id"])
    resp = await confirm(client, GRACE, *answer)
    second = resp.json()["confirmation"]
    assert resp.json()["status"] == "confirmation_required" and second["order_id"] == "ORD-7002"
    repeated = await confirm(client, GRACE, *answer)
    assert repeated.status_code == 409 and repeated.json()["detail"]["error"] == "already_answered"
    assert [r["order_ref"] for r in commerce.ledger.refunds()] == ["ORD-7001"]
    # An answer that does not say which question it is about is refused as well.
    body = {"thread_id": first["thread_id"], "decision": "approve"}
    assert (await client.post("/confirm", json=body, headers={"X-User-Id": GRACE})).status_code == 422
    assert (
        await confirm(client, GRACE, first["thread_id"], "approve", second["action_id"])
    ).status_code == 200
    assert len(commerce.ledger.refunds()) == 2


class Killed(BaseException):
    pass


async def _killed_while_sending(client, app, user, thread_id, monkeypatch):
    """The refund is made, then the process is gone; later another one looks it up."""

    async def dies(*args, **kwargs):
        raise Killed

    executor = app.state.ctx.executor
    with monkeypatch.context() as patch:
        patch.setattr(executor, "_settle", dies)
        with pytest.raises(BaseException):  # noqa: B017, PT011
            await confirm(client, user, thread_id, "approve")
    await query("UPDATE action_requests SET lease_until = now() - interval '1 s' WHERE status = 'executing'")
    await executor.reconcile_once()


@pytest.mark.parametrize("earlier", ["refused by the customer", "carrier was down"])
async def test_crash_when_the_same_call_already_failed_in_the_turn(
    make_client, commerce, monkeypatch, earlier
):
    """Regression: the record kept the first, failed call and never mentioned the refund that was made."""
    if earlier.startswith("refused"):
        # The first question is answered with no; the customer changes their mind in the same turn.
        llm = Scripted(["ORD-7002"], ["ORD-7002"], "Done.")
        client, app = await make_client(llm=llm, agent_architecture="single")
        user, order = GRACE, "ORD-7002"
        question = (await chat(client, user, "refund both", session_id="s"))["confirmation"]
        await confirm(client, user, question["thread_id"], "reject")
    else:
        llm = Scripted(["ORD-6001"], ["ORD-6001"], "Done.")
        client, app = await make_client(llm=llm, agent_architecture="single")
        user, order = FRANK, "ORD-6001"
        commerce.faults.append(Fault("track_package", "error_before", times=2))
        question = (await chat(client, user, "refund", session_id="s"))["confirmation"]
    await _killed_while_sending(client, app, user, question["thread_id"], monkeypatch)
    monkeypatch.setattr("supportpilot.recovery.MAY_BE_RUNNING", dt.timedelta(0))
    [_, reply] = (await client.get("/sessions/s/messages", headers={"X-User-Id": user})).json()["messages"]
    assert reply["actions"][-1] == f"refund_order(order_id={order}) succeeded"
    assert "FAILED" in " ".join(reply["actions"][:-1])
    assert "the order was refunded" in reply["content"] and "try again" not in reply["content"]


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_history_while_the_answer_about_a_no_is_written(make_client, commerce, decision):
    """Regression: it went on asking to confirm a refund that was declined or rejected already."""
    writing, go_on = asyncio.Event(), asyncio.Event()

    class Slow(Scripted):
        async def respond(self, *args, **kwargs):
            if len(self.steps) == 1:
                writing.set()
                await go_on.wait()
            return await super().respond(*args, **kwargs)

    client, _ = await make_client(llm=Slow(["ORD-6001"], "Sorry."), agent_architecture="single")
    question = (await chat(client, FRANK, "refund", session_id="s"))["confirmation"]
    commerce.faults.append(Fault("create_refund", "decline"))
    answering = asyncio.create_task(confirm(client, FRANK, question["thread_id"], decision))
    await writing.wait()
    [_, reply] = (await client.get("/sessions/s/messages", headers={"X-User-Id": FRANK})).json()["messages"]
    go_on.set()
    await answering
    assert "still being written" in reply["content"] and "FAILED" in reply["actions"][0]


async def test_error_after_sending_is_not_recorded_as_a_question(make_client, commerce, monkeypatch):
    """The step breaks after the refund was sent, so the graph still stands at the question."""
    client, app = await make_client(agent_architecture="single")
    question = (await _refund(client))["confirmation"]

    def broken(action):
        raise RuntimeError("bug")

    monkeypatch.setattr(app.state.ctx.executor, "tool_result", broken)
    with pytest.raises(RuntimeError):
        await confirm(client, FRANK, question["thread_id"], "approve")
    [_, reply] = await stored_messages("s")
    assert reply["actions"] == [f"{LINE} succeeded"] and "the order was refunded" in reply["content"]


async def test_no_memory_is_built_before_the_text_is_corrected(api, commerce):
    client, app = api
    question = (await _refund(client))["confirmation"]
    commerce.faults.append(Fault("create_refund", "hang_after"))
    await confirm(client, FRANK, question["thread_id"], "approve")
    ctx = app.state.ctx
    await ctx.executor.current(question["action_id"])  # known now, but the conversation still says "unknown"
    assert await ctx.store.turns_between("s", after=0) == []
    await ctx.executor.announce_results()
    [turn] = await ctx.store.turns_between("s", after=0)
    assert turn.actions == [f"{LINE} succeeded"]


async def test_summary_made_meanwhile_is_corrected(api, commerce):
    client, app = api
    question = (await _refund(client))["confirmation"]
    commerce.faults.append(Fault("create_refund", "hang_after"))
    await confirm(client, FRANK, question["thread_id"], "approve")
    await query("UPDATE action_requests SET created_at = now() - interval '2 hours'")
    store = app.state.ctx.store
    [turn] = await store.turns_between("s", after=0)  # after an hour it goes on without the result
    await store.save_summary("s", "Refund of ORD-6001: being checked.", expected=0, through=turn.seq)
    await _check_now(app)
    summary = (await store.window("s")).summary
    assert summary.startswith("Refund of ORD-6001: being checked.")
    assert "[Update: the refund of $31.98 for ORD-6001" in summary


async def test_order_that_was_never_charged_needs_no_refund(api, gateway):
    result = await gateway.call("get_refund_status", {"order_id": "ORD-2002"}, user_id="cust_002")
    assert "never charged" in result.content
    result = await gateway.call("get_refund_status", {"order_id": "ORD-6001"}, user_id=FRANK)
    assert "note" not in result.content


async def test_agent_is_told_that_the_customer_confirmed(make_client):
    seen = []

    class Spy(RuleBasedLLM):
        async def respond(self, system, messages, *args, **kwargs):
            seen.append(str(messages[-1]["content"]))
            return await super().respond(system, messages, *args, **kwargs)

    client, _ = await make_client(llm=Spy(), agent_architecture="single")
    question = (await _refund(client))["confirmation"]
    await confirm(client, FRANK, question["thread_id"], "approve")
    assert "confirmed_by" in seen[-1]


@pytest.mark.parametrize(("first", "then", "refunds"), [("approve", "reject", 0), ("reject", "approve", 1)])
@pytest.mark.parametrize("breaks", ["before the decision is stored", "lost database connection"])
async def test_changing_ones_mind_after_an_error(
    make_client, commerce, monkeypatch, first, then, refunds, breaks
):
    """Regression: LangGraph keeps the value a failed step was resumed with and returned the old answer, so
    the refund was made although the customer had said no."""
    client, app = await make_client(agent_architecture="single")
    question = (await _refund(client))["confirmation"]
    answer = (client, FRANK, question["thread_id"])
    executor = app.state.ctx.executor
    if breaks.startswith("before"):

        async def broken(*args):
            raise RuntimeError("database is restarting")

        with monkeypatch.context() as patch:
            patch.setattr(executor, "_lock_customer", broken)
            with pytest.raises(RuntimeError):
                await confirm(*answer, first)
    else:
        async with app.state.ctx.pool.connection() as other, other.transaction():
            await executor._lock_customer(other, FRANK)
            waiting = asyncio.create_task(confirm(*answer, first))
            killed = []
            while not killed:
                await asyncio.sleep(0.05)
                killed = await query(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                    "AND datname = current_database() AND query LIKE '%%pg_advisory_xact_lock%%'"
                )
            with pytest.raises(Exception):  # noqa: B017, PT011
                await waiting
    [_, reply] = await stored_messages("s")
    assert reply["status"] == "awaiting_confirmation"  # still open: the first answer was not taken
    resp = await confirm(*answer, then)
    assert resp.status_code == 200
    assert len(commerce.ledger.refunds()) == refunds
    assert (await executor.get(question["action_id"]))["status"] == ("succeeded" if refunds else "rejected")


async def test_internal_notes_are_not_shown_to_the_customer(api, commerce):
    client, app = api
    question = (await _refund(client))["confirmation"]
    commerce.faults.append(Fault("create_refund", "hang_before"))
    await confirm(client, FRANK, question["thread_id"], "approve")
    commerce.faults.append(Fault("get_refund", "error_before", times=9))
    await query("UPDATE action_requests SET started_at = now() - interval '1 hour'")
    await _check_now(app)
    actions = (await client.get("/actions", headers={"X-User-Id": FRANK})).json()["actions"]
    [action] = [a for a in actions if a["tool"] == "refund_order"]
    assert action["status"] == "unknown" and action["ticket_id"]
    assert "by hand" not in str(actions)
    [ticket] = await query("SELECT description FROM tickets")
    assert question["action_id"] in ticket["description"] and "by hand" in ticket["description"]


async def test_second_click_while_the_first_is_being_sent_and_redis_lost_the_lock(api, commerce):
    """Regression: the second request answered "being checked", and nobody corrected that later."""
    client, app = api
    question = (await _refund(client))["confirmation"]
    commerce.faults.append(Fault("create_refund", "slow", seconds=0.35))
    first = asyncio.create_task(confirm(client, FRANK, question["thread_id"], "approve"))
    for _ in range(100):
        if (await app.state.ctx.executor.get(question["action_id"]))["status"] == "executing":
            break
        await asyncio.sleep(0.01)
    await app.state.ctx.redis.flushdb()  # Redis was restarted
    await confirm(client, FRANK, question["thread_id"], "approve")
    await first
    await app.state.ctx.executor.announce_results()
    [_, reply] = await stored_messages("s")
    assert reply["actions"] == [f"{LINE} succeeded"] and len(commerce.ledger.refunds()) == 1

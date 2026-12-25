"""A lost package from the first message to the money back, through the API."""

import asyncio

import pytest

from supportpilot.actions import UNKNOWN
from supportpilot.commerce.servers import Fault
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

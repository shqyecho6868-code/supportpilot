"""Turns that were paused for confirmation by the version before the executor existed."""

import pytest
from psycopg.types.json import Jsonb

from supportpilot.actions import AWAITING, NEVER_CONFIRMED
from tests.conftest import ALICE, bearer, chat, fetch_order, query, stored_messages

CHANGE_1001 = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"
MOVED = "update_address(ORD-1001 -> 500 Market St, San Francisco, CA, 94105, US)"


async def _paused_by_the_old_version(make_client):
    """Today's paused turn, rewritten to what the old version stored."""
    client, app = await make_client()
    thread_id = (await chat(client, ALICE, CHANGE_1001, session_id="s"))["confirmation"]["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}
    graph = app.state.ctx.graph
    pending = (await graph.aget_state(config)).values["pending_action"]
    old = {k: v for k, v in pending.items() if k not in ("action_id", "question")}
    old["idempotency_key"] = "old-key"
    await graph.aupdate_state(config, {"pending_action": old}, as_node="propose")
    await query("DELETE FROM action_requests")
    return client, lambda: graph.ainvoke(None, config)  # what an answer does: run confirm from the top


async def _history(client):
    return (await client.get("/sessions/s/messages", headers=bearer(ALICE))).json()["messages"][1]


async def _applied():
    response = {
        "order_id": "ORD-1001",
        "status": "updated",
        "new_address": {"street": "500 Market St", "city": "San Francisco", "state": "CA",
                        "postal_code": "94105", "country": "US"},
    }  # fmt: skip
    await query(
        "INSERT INTO idempotency_keys (user_id, key, tool_name, request_hash, response) "
        "VALUES (%s, 'old-key', 'update_address', '', %s)",
        ALICE,
        Jsonb(response),
    )


@pytest.mark.parametrize("applied", [False, True])
async def test_record_of_an_old_paused_turn_is_true(make_client, applied):
    client, _ = await _paused_by_the_old_version(make_client)
    if applied:
        await _applied()
        assert (await _history(client))["actions"] == [f"{MOVED} succeeded"]
        return
    assert (await _history(client))["actions"] == [f"{MOVED} {AWAITING}"]
    await query("UPDATE messages SET updated_at = now() - interval '1 hour'")
    assert (await _history(client))["actions"] == [f"{MOVED} {NEVER_CONFIRMED}"]


@pytest.mark.parametrize("applied", [False, True])
async def test_answering_an_old_question(make_client, applied):
    """It cannot be carried out any more, but what the old version did is reported as done."""
    client, answer = await _paused_by_the_old_version(make_client)
    if applied:
        await _applied()
    await answer()
    [_, reply] = await stored_messages("s")
    assert reply["status"] == "completed"
    assert ("succeeded" in reply["actions"][-1]) is applied
    assert ("expired" in reply["actions"][-1]) is not applied
    assert (await fetch_order("ORD-1001"))["address_events"] == 0

"""A process that dies in the middle of a turn: the stored record must say what was really done."""

import asyncio
import datetime as dt

import pytest

from supportpilot.actions import FAILED_REPLY, UNKNOWN
from supportpilot.conversations import ConversationStore
from supportpilot.extraction import IdleExtractor
from supportpilot.llm.rule_based import RuleBasedLLM
from supportpilot.tools import ToolGateway
from tests.conftest import ALICE, BOB, bearer, chat, confirm, fetch_order, query, stored_messages
from tests.test_long_term_memory import FakeLongTermMemory

CHANGE_1001 = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"
MOVED = "update_address(ORD-1001 -> 500 Market St, San Francisco, CA, 94105, US)"


class Killed(BaseException):
    """Not an Exception, so nothing in the app handles it: like a process that is gone."""


class DiesAfterTheChange(RuleBasedLLM):
    async def respond(self, system, messages, *args, **kwargs):
        if "replayed" in str(messages[-1]["content"]):  # only the result of a change says that
            raise Killed
        return await super().respond(system, messages, *args, **kwargs)


async def _paused(client):
    turn = await chat(client, ALICE, CHANGE_1001, session_id="s")
    return turn["confirmation"]["thread_id"]


async def _die_before_checkpoint(client, thread_id, monkeypatch):
    """The change is committed, but the confirm step is never saved."""
    real = ToolGateway.call

    async def call(self, name, *args, **kwargs):
        result = await real(self, name, *args, **kwargs)
        if name == "update_address":
            raise Killed
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ToolGateway, "call", call)
        with pytest.raises(BaseException):  # noqa: B017, PT011
            await confirm(client, ALICE, thread_id, "approve")
    assert (await fetch_order("ORD-1001"))["address_events"] == 1


async def _age():
    await query(
        "UPDATE messages SET created_at = created_at - interval '1 hour', "
        "updated_at = updated_at - interval '1 hour'"
    )


async def _history(client, user=ALICE):
    return (await client.get("/sessions/s/messages", headers=bearer(user))).json()["messages"]


async def test_crash_while_the_answer_is_written(make_client, monkeypatch):
    client, app = await make_client(llm=DiesAfterTheChange())
    thread_id = await _paused(client)
    with pytest.raises(BaseException):  # noqa: B017, PT011
        await confirm(client, ALICE, thread_id, "approve")
    assert (await stored_messages("s"))[1]["status"] == "awaiting_confirmation"  # what the crash left

    # The next message in the conversation already sees the truth, and so does the memory.
    await chat(client, ALICE, "List my orders", session_id="s")
    [_, reply, *_] = await stored_messages("s")
    assert reply["actions"][-1] == f"{MOVED} succeeded"
    assert reply["content"].startswith("The shipping address was changed.")
    # The process might still be writing the answer, so nothing is built on the turn yet.
    assert await app.state.ctx.store.turns_between("s", after=0) == []

    await query("UPDATE messages SET updated_at = now() - interval '1 hour' WHERE status <> 'completed'")
    monkeypatch.setattr("supportpilot.recovery.MAY_BE_RUNNING", dt.timedelta(0))
    [turn, _] = await app.state.ctx.store.turns_between("s", after=0)
    assert turn.actions[-1] == f"{MOVED} succeeded"
    assert "the shipping address was changed" in turn.reply and "try again" not in turn.reply
    assert (await stored_messages("s"))[1]["status"] == "failed"


async def test_looking_at_the_history_while_the_answer_is_written(make_client):
    """Regression: for a moment the customer was told that something went wrong."""
    writing, go_on = asyncio.Event(), asyncio.Event()

    class Slow(RuleBasedLLM):
        async def respond(self, system, messages, *args, **kwargs):
            if "replayed" in str(messages[-1]["content"]):
                writing.set()
                await go_on.wait()
            return await super().respond(system, messages, *args, **kwargs)

    client, _ = await make_client(llm=Slow())
    thread_id = await _paused(client)
    confirming = asyncio.create_task(confirm(client, ALICE, thread_id, "approve"))
    await writing.wait()
    for _ in range(2):
        [_, reply] = await _history(client)
        assert reply["status"] == "awaiting_confirmation" and "wrong" not in reply["content"]
        assert reply["content"].startswith("The shipping address was changed.")
        assert reply["actions"][-1] == f"{MOVED} succeeded"
    go_on.set()
    assert (await confirming).json()["status"] == "completed"
    [_, reply] = await _history(client)
    assert reply["status"] == "completed" and "still being written" not in reply["content"]


async def test_crash_between_the_change_and_the_checkpoint(make_client, monkeypatch):
    client, app = await make_client()
    thread_id = await _paused(client)
    await _die_before_checkpoint(client, thread_id, monkeypatch)
    [_, reply] = await _history(client)
    assert reply["actions"][-1] == f"{MOVED} {UNKNOWN}"  # the sender may still be alive
    await query("UPDATE action_requests SET lease_until = now() - interval '1 s'")
    await app.state.ctx.executor.reconcile_once()
    [_, reply] = await _history(client)
    assert reply["actions"][-1] == f"{MOVED} succeeded" and "was changed.]" in reply["content"]

    # Approving again finishes the turn; it used to say that there was nothing to change.
    resp = await confirm(client, ALICE, thread_id, "approve")
    assert resp.status_code == 200 and resp.json()["status"] == "completed"
    [_, reply] = await _history(client)
    assert reply["status"] == "completed" and reply["actions"][-1] == f"{MOVED} succeeded"
    assert (await fetch_order("ORD-1001"))["address_events"] == 1


async def test_change_that_was_made_is_not_reported_as_expired(make_client, monkeypatch):
    client, _ = await make_client(confirmation_ttl_seconds=1)
    thread_id = await _paused(client)
    await _die_before_checkpoint(client, thread_id, monkeypatch)
    await asyncio.sleep(1.5)
    resp = await confirm(client, ALICE, thread_id, "approve")
    assert resp.status_code == 200, resp.text  # was 410: "Nothing was changed"


async def test_confirmation_that_was_never_answered(make_client):
    client, app = await make_client()
    await _paused(client)
    before = await _history(client)
    assert before[1]["status"] == "awaiting_confirmation"
    assert await app.state.ctx.store.turns_between("s", after=0) == []
    await _age()
    [turn] = await app.state.ctx.store.turns_between("s", after=0)
    assert turn.actions[-1].startswith(MOVED) and "NOT been applied" in turn.actions[-1]
    after = await _history(client)
    assert after[1]["status"] == "failed" and after[1]["content"] == before[1]["content"]


async def test_message_without_any_reply(pool):
    """Left alone while the turn may be running; afterwards it gets a record, once."""
    store = ConversationStore(pool)
    await store.begin_turn("s", ALICE, "t1", "hello")
    assert await store.turns_between("s", after=0) == []
    await _age()
    active = await query("SELECT last_active_at, extract_after FROM conversations")
    [turn] = await store.turns_between("s", after=0)
    assert (turn.reply, turn.actions) == (FAILED_REPLY, [])
    assert len(await stored_messages("s")) == 2
    assert await query("SELECT last_active_at, extract_after FROM conversations") == active


async def test_finished_answer_that_was_not_recorded_is_restored(make_client, monkeypatch):
    client, app = await make_client()
    await chat(client, ALICE, "What is the status of ORD-1002?", session_id="s")
    [_, reply] = await stored_messages("s")
    await query("DELETE FROM messages WHERE role = 'assistant'")  # the crash came just before the write
    await _age()
    [_, restored] = await _history(client)
    assert (restored["content"], restored["status"]) == (reply["content"], "completed")


async def test_unreadable_checkpoint_keeps_the_turn_open(make_client, monkeypatch):
    """Unknown is not the same as "nothing was done": no memory is built on it."""
    client, app = await make_client()
    await _paused(client)
    await _age()

    async def broken(*args):
        raise RuntimeError("cannot read")

    store = app.state.ctx.store
    with monkeypatch.context() as patch:
        patch.setattr(store._recovery, "_checkpoint", broken)
        assert await store.turns_between("s", after=0) == []
    assert len(await store.turns_between("s", after=0)) == 1


async def test_only_the_owner_learns_about_an_interrupted_change(make_client):
    client, _ = await make_client(llm=DiesAfterTheChange())
    thread_id = await _paused(client)
    with pytest.raises(BaseException):  # noqa: B017, PT011
        await confirm(client, ALICE, thread_id, "approve")
    assert (await confirm(client, BOB, thread_id, "approve")).status_code == 404
    again = await confirm(client, ALICE, thread_id, "approve")
    assert again.status_code == 200 and "the shipping address was changed" in again.json()["reply"]


async def test_answer_that_fails_after_the_change_does_not_ask_to_try_again(make_client):
    class ModelDown(DiesAfterTheChange):
        async def respond(self, *args, **kwargs):
            try:
                return await super().respond(*args, **kwargs)
            except Killed:
                raise RuntimeError("model is down") from None

    client, _ = await make_client(llm=ModelDown())
    thread_id = await _paused(client)
    with pytest.raises(RuntimeError):
        await confirm(client, ALICE, thread_id, "approve")
    [_, reply] = await stored_messages("s")
    assert reply["status"] == "failed" and "was changed" in reply["content"]
    assert "try again" not in reply["content"]


async def test_late_extraction_is_dated_when_it_was_said(pool):
    """Regression: a stale address extracted late looked newer than the current one."""
    memory = FakeLongTermMemory({})
    store = ConversationStore(pool, extract_idle_seconds=0)
    for turn, days in (("t1", 4), ("t2", 4), ("t3", 2)):
        await store.begin_turn("s", ALICE, turn, turn)
        await store.record_reply("s", turn, "ok", [], "completed")
        await query(
            "UPDATE messages SET created_at = created_at - make_interval(days => %s) WHERE turn_id = %s",
            days,
            turn,
        )
    extractor = IdleExtractor(pool, store, memory)
    while await extractor.run_once():
        pass
    said = await query(
        "SELECT turn_id, created_at::date::text AS day FROM messages WHERE role = 'user' ORDER BY id"
    )
    dates = [metadata["created_at"][:10] for _, _, metadata in memory.remembered]
    assert dates == [said[0]["day"], said[2]["day"]]  # one batch per day
    assert [len(messages) for _, messages, _ in memory.remembered] == [4, 2]


async def test_switching_from_per_turn_to_idle_extraction_repeats_nothing(make_client):
    memory = FakeLongTermMemory({})
    client, app = await make_client(long_term=memory, long_term_memory_trigger="turn")
    await chat(client, ALICE, "I live in Toronto", session_id="s")
    await app.state.ctx.background.drain()
    client, app = await make_client(long_term=memory, session_idle_seconds=0)
    await chat(client, ALICE, "I have a dog", session_id="s")
    while await app.state.ctx.extractor.run_once():
        pass
    said = [m["content"] for _, messages, _ in memory.remembered for m in messages if m["role"] == "user"]
    assert said == ["I live in Toronto", "I have a dog"]

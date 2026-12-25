"""Long-term memory extraction after a conversation goes idle: once per turn, nothing missed."""

import asyncio
import signal
import subprocess
import sys

import pytest

from supportpilot.conversations import ConversationStore
from supportpilot.extraction import IdleExtractor
from supportpilot.profile import CustomerProfiles
from tests.conftest import ALICE, BOB, TEST_DATABASE_URL, chat, confirm, query
from tests.test_long_term_memory import FakeLongTermMemory

CHANGE_1001 = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"


def _extractor(pool, memory, *, idle=0.0, **kwargs):
    store = ConversationStore(pool, extract_idle_seconds=idle)
    return store, IdleExtractor(pool, store, memory, **kwargs)


async def _say(store, session, *texts, user=ALICE):
    for text in texts:
        turn_id = f"{session}:{text}"
        await store.begin_turn(session, user, turn_id, text)
        await store.record_reply(session, turn_id, "ok", [], "completed")


async def _drain(extractor):
    n = 0
    while await extractor.run_once():
        n += 1
    return n


def _texts(memory):
    return [m["content"] for _, messages, _ in memory.remembered for m in messages if m["role"] == "user"]


async def test_waits_until_the_conversation_is_idle(pool):
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory, idle=1800)
    await _say(store, "s", "a", "b")
    assert not await extractor.run_once()
    await query("UPDATE conversations SET extract_after = now()")
    assert await _drain(extractor) == 1
    [(user, messages, metadata)] = memory.remembered
    assert user == ALICE and _texts(memory) == ["a", "b"]  # one call for the whole conversation
    assert metadata["session_id"] == "s"


async def test_only_new_turns_are_extracted_the_next_time(pool):
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a", "b")
    await _drain(extractor)
    assert not await extractor.run_once()
    await _say(store, "s", "c")
    await _drain(extractor)
    assert _texts(memory) == ["a", "b", "c"]


async def test_long_conversations_are_extracted_in_batches(pool):
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory, max_turns=2)
    await _say(store, "s", *"abcde")
    assert await _drain(extractor) == 3
    assert _texts(memory) == list("abcde")


async def test_several_workers_never_extract_the_same_turns(pool):
    class Slow(FakeLongTermMemory):
        async def remember(self, *args):
            await asyncio.sleep(0.05)
            await super().remember(*args)

    memory = Slow({})
    store, _ = _extractor(pool, memory)
    for i in range(6):
        await _say(store, f"s{i}", f"m{i}")
    workers = [_extractor(pool, memory)[1] for _ in range(4)]
    await asyncio.gather(*(_drain(w) for w in workers))
    assert sorted(_texts(memory)) == [f"m{i}" for i in range(6)]


async def test_customer_can_keep_chatting_during_extraction(pool):
    """No lock is held while the model reads, and the new message is picked up afterwards."""
    started, release = asyncio.Event(), asyncio.Event()

    class Blocking(FakeLongTermMemory):
        async def remember(self, *args):
            started.set()
            await release.wait()
            await super().remember(*args)

    memory = Blocking({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    running = asyncio.create_task(extractor.run_once())
    await started.wait()
    await asyncio.wait_for(_say(store, "s", "b"), timeout=2)
    release.set()
    await running
    await _drain(extractor)
    assert _texts(memory) == ["a", "b"]


async def test_failure_is_retried_later_and_not_lost(pool):
    class Flaky(FakeLongTermMemory):
        failures = 1

        async def remember(self, *args):
            if self.failures:
                self.failures -= 1
                raise RuntimeError("model is down")
            await super().remember(*args)

    memory = Flaky({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    assert await _drain(extractor) == 1  # backs off instead of looping
    assert _texts(memory) == []
    [row] = await query("SELECT extract_after > now() + interval '50 s' AS later, extraction_attempts AS n "
                        "FROM conversations")  # fmt: skip
    assert row == {"later": True, "n": 1}
    await query("UPDATE conversations SET extract_after = now()")
    await _drain(extractor)
    assert _texts(memory) == ["a"]


async def test_crash_after_the_memories_were_written_does_not_write_them_twice(pool):
    class DiesAfterWriting(FakeLongTermMemory):
        async def remember(self, *args):
            await super().remember(*args)
            raise asyncio.CancelledError  # the process goes away before the position is saved

    memory = DiesAfterWriting({})
    store, extractor = _extractor(pool, memory, lease_seconds=0.2)
    await _say(store, "s", "a")
    with pytest.raises(asyncio.CancelledError):
        await extractor.run_once()
    await _say(store, "s", "b")  # more arrives before the retry: the pinned batch stays the same
    healthy = FakeLongTermMemory({})
    healthy.remembered = memory.remembered
    _, other = _extractor(pool, healthy)
    assert not await other.run_once()  # still leased
    await asyncio.sleep(0.3)
    await _drain(other)
    assert _texts(healthy) == ["a", "b"]


WORKER = """
import asyncio, sys
from supportpilot.conversations import ConversationStore
from supportpilot.db import create_pool
from supportpilot.extraction import IdleExtractor
class Hangs:
    async def has_batch(self, *a): return False
    async def remember(self, *a):
        print("working", flush=True)
        await asyncio.sleep(60)
async def main():
    pool = create_pool(sys.argv[1]); await pool.open()
    await IdleExtractor(pool, ConversationStore(pool), Hangs(), lease_seconds=1).run()
asyncio.run(main())
"""


async def test_killed_worker_is_replaced(pool):
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    proc = subprocess.Popen(  # noqa: ASYNC220
        [sys.executable, "-c", WORKER, TEST_DATABASE_URL], stdout=subprocess.PIPE, text=True
    )
    try:
        assert await asyncio.to_thread(proc.stdout.readline) == "working\n"
    finally:
        proc.send_signal(signal.SIGKILL)
        await asyncio.to_thread(proc.wait)
    await asyncio.sleep(1.1)
    await _drain(extractor)
    assert _texts(memory) == ["a"]


async def test_open_confirmation_is_extracted_with_its_real_outcome(make_client):
    memory = FakeLongTermMemory({})
    client, app = await make_client(long_term=memory, session_idle_seconds=0)
    extractor = app.state.ctx.extractor
    turn = await chat(client, ALICE, CHANGE_1001, session_id="s-open")
    await _drain(extractor)
    assert memory.remembered == []
    await confirm(client, ALICE, turn["confirmation"]["thread_id"], "approve")
    await query("UPDATE conversations SET extract_after = now()")
    await _drain(extractor)
    [(_, messages, _)] = memory.remembered
    assert "update_address(ORD-1001 -> 500 Market St" in messages[1]["content"]
    assert "succeeded" in messages[1]["content"]


async def test_opening_a_new_conversation_extracts_the_previous_one(make_client):
    memory = FakeLongTermMemory({})
    client, _ = await make_client(long_term=memory)
    await chat(client, ALICE, "hello, I live in Toronto", session_id="s1")
    await chat(client, BOB, "hello from Bob", session_id="s-bob")
    await asyncio.sleep(0.2)
    assert memory.remembered == []  # neither is idle, and Bob's visit says nothing about Alice's
    await chat(client, ALICE, "hello again", session_id="s2")
    for _ in range(50):
        if memory.remembered:
            break
        await asyncio.sleep(0.05)
    assert _texts(memory) == ["hello, I live in Toronto"]


async def test_rule_gate_skips_conversations_without_durable_facts(pool):
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory, gate="rules")
    await _say(store, "s1", "How long do refunds take?")
    await _say(store, "s2", "I live in Toronto")
    assert await _drain(extractor) == 2
    assert _texts(memory) == ["I live in Toronto"]


async def test_memory_deleted_during_extraction_stays_deleted(pool):
    profiles = CustomerProfiles(pool)

    class DeletedMeanwhile(FakeLongTermMemory):
        async def remember(self, *args):
            await profiles.clear(ALICE, self)
            await super().remember(*args)

    memory = DeletedMeanwhile({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    await _drain(extractor)
    assert memory.remembered == []


async def test_nothing_is_scheduled_when_long_term_memory_is_off(client):
    await chat(client, ALICE, "hello", session_id="s-off")
    assert await query("SELECT extract_after FROM conversations") == [{"extract_after": None}]


async def test_mem0_batches_can_be_found_listed_and_forgotten(pool, tmp_path):
    """The real mem0 on pgvector; only its model is replaced."""
    import json
    import uuid

    from supportpilot.config import Settings
    from supportpilot.longterm import Mem0LongTermMemory

    collection = f"mem0_test_{uuid.uuid4().hex[:8]}"
    memory = Mem0LongTermMemory(
        database_url=TEST_DATABASE_URL,
        model="claude-haiku-5-5",
        api_key="unused",
        embedding_model=Settings(_env_file=None).embedding_model,
        collection=collection,
        history_db=str(tmp_path / "history.db"),
    )

    class StubLLM:
        def generate_response(self, messages, **kwargs):
            if self.fail:
                raise RuntimeError("model is down")
            return json.dumps({"memory": [{"text": self.text}]})

    llm = StubLLM()
    memory._memory.llm = llm
    try:
        for user, batch, text in [(ALICE, "s:1", "Lives in Toronto"), (ALICE, "s:2", "Has a dog"),
                                  (BOB, "b:1", "Lives in Boston")]:  # fmt: skip
            llm.fail, llm.text = False, text
            await memory.remember(user, [{"role": "user", "content": text}], {"batch_id": batch})
        assert await memory.has_batch(ALICE, "s:1")
        assert not await memory.has_batch(ALICE, "b:1")
        [first, *_] = await memory.recall(ALICE, "where does the customer live")
        assert first.startswith("Lives in Toronto (noted 20")

        llm.fail = True
        with pytest.raises(Exception, match="model is down"):
            await memory.remember(ALICE, [{"role": "user", "content": "x"}], {"batch_id": "s:3"})

        await memory.forget(ALICE, "s:1")
        assert [m["text"] for m in await memory.list_all(ALICE)] == ["Has a dog"]
        await memory.forget(ALICE)
        assert await memory.list_all(ALICE) == []
        assert [m["text"] for m in await memory.list_all(BOB)] == ["Lives in Boston"]
        rows = memory._memory.db.connection.execute(
            "SELECT new_memory FROM history UNION ALL SELECT content FROM messages"
        ).fetchall()
        assert {r[0] for r in rows} == {"Lives in Boston"}  # nothing of Alice left in mem0's own log
    finally:
        await query(f"DROP TABLE IF EXISTS {collection}, {collection}_entities")

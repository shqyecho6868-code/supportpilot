"""Long-term memory extraction after a conversation goes idle: once per turn, nothing missed."""

import asyncio
import signal
import subprocess
import sys

import pytest

from supportpilot.conversations import ConversationStore
from supportpilot.extraction import MAX_UNUSABLE, IdleExtractor
from supportpilot.longterm import UnusableExtraction, check_extraction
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


async def test_crash_loop_backs_off(pool):
    """Regression: a worker that dies every time made one paid call per lease, forever."""

    class Dies(FakeLongTermMemory):
        async def remember(self, *args):
            raise asyncio.CancelledError

    store, extractor = _extractor(pool, Dies({}), lease_seconds=100)
    await _say(store, "s", "a")
    leases = []
    for _ in range(4):
        with pytest.raises(asyncio.CancelledError):
            await extractor.run_once()
        [row] = await query("SELECT extract(epoch FROM lease_until - now())::int AS s FROM conversations")
        leases.append(round(row["s"], -2))
        await query("UPDATE conversations SET lease_until = now() - interval '1 s'")
    assert leases == [100, 200, 400, 800]


async def _force(extractor, rounds):
    """Run the extractor without waiting for its backoff. Returns the number of attempts."""
    done = 0
    for _ in range(rounds):
        await query("UPDATE conversations SET extract_after = now() WHERE extract_after IS NOT NULL")
        done += await _drain(extractor)
    return done


async def test_outage_is_retried_for_as_long_as_it_takes(pool):
    memory = FailsWith({}, [RuntimeError("503")] * 20)
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    assert await _force(extractor, 20) == 20
    assert _texts(memory) == []
    await _force(extractor, 1)
    assert _texts(memory) == ["a"]


class FailsWith(FakeLongTermMemory):
    """Raises the given errors first; always answers unusably when a message says "poison"."""

    def __init__(self, memories, errors=()):
        super().__init__(memories)
        self.errors = list(errors)
        self.calls = 0

    async def remember(self, user_id, messages, metadata):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        if any("poison" in m["content"] for m in messages):
            wrapped = RuntimeError("mem0 wraps it")
            wrapped.__cause__ = UnusableExtraction("refusal")
            raise wrapped
        await super().remember(user_id, messages, metadata)


async def test_unusable_answer_costs_one_turn_not_the_conversation(pool):
    """Regression: the pinned batch failed forever and nothing said later was extracted."""
    memory = FailsWith({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", *"abc", "poison", *"def")
    await _force(extractor, 40)
    assert _texts(memory) == list("abcdef")
    [row] = await query("SELECT extract_after, batch_through, unusable_answers FROM conversations")
    assert row == {"extract_after": None, "batch_through": None, "unusable_answers": 0}


async def test_new_messages_do_not_buy_more_attempts_on_an_unusable_turn(pool):
    memory = FailsWith({})
    store, extractor = _extractor(pool, memory, max_turns=1)
    await _say(store, "s", "poison")
    for i in range(MAX_UNUSABLE):
        await _force(extractor, 1)
        await _say(store, "s", f"good {i}")
    await _force(extractor, 10)
    assert _texts(memory) == [f"good {i}" for i in range(MAX_UNUSABLE)]
    assert memory.calls == 2 * MAX_UNUSABLE


async def test_outages_do_not_count_as_unusable_answers(pool):
    """Regression: one cut-off answer after an outage was enough to give up."""
    memory = FailsWith({}, [RuntimeError("503")] * MAX_UNUSABLE + [UnusableExtraction("max_tokens")])
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    await _force(extractor, MAX_UNUSABLE + 2)
    assert _texts(memory) == ["a"]


async def test_turn_that_arrives_while_the_position_is_saved_stays_due(pool):
    """Regression: the check for newer turns used a snapshot from before the row lock."""
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    claim = await extractor._claim()
    [turn] = await store.turns_between("s", after=0)
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SELECT 1 FROM conversations WHERE id = 's' FOR UPDATE")
        finishing = asyncio.create_task(extractor._finish(claim, turn.seq))
        await asyncio.sleep(0.2)
        await conn.execute(
            "INSERT INTO messages (session_id, user_id, turn_id, turn_seq, role, content, status) "
            "VALUES ('s', %s, 'late', %s, 'user', 'b', 'received')",
            (ALICE, turn.seq + 1000),
        )
    await finishing
    assert await query("SELECT extract_after IS NOT NULL AS due FROM conversations") == [{"due": True}]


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


async def test_memory_deleted_during_a_failing_extraction_stays_deleted(pool):
    """Regression: mem0 stored the memories, then raised; the clean-up was skipped."""
    profiles = CustomerProfiles(pool)

    class HalfWay(FakeLongTermMemory):
        async def remember(self, *args):
            await profiles.clear(ALICE, self)
            await super().remember(*args)
            raise RuntimeError("after the insert")

    memory = HalfWay({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    await _drain(extractor)
    assert memory.remembered == []


async def test_deletion_does_not_deadlock_with_other_writers(pool):
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory, idle=1800)
    profiles = CustomerProfiles(pool)
    for i in range(40):
        await _say(store, f"s{i}", "a")
    for r in range(15):
        # Rewrite some rows, so that their physical order differs from the id order.
        for i in range(0, 40, 7):
            await store.begin_turn(f"s{(i * 13 + r) % 40}", ALICE, f"r{r}-{i}", "x")
        await query("UPDATE conversations SET extract_after = now() + interval '1 h'")
        await asyncio.gather(  # raises DeadlockDetected if the lock order is inconsistent
            profiles.clear(ALICE, memory),
            extractor.end_other_sessions(ALICE, "s0"),
            profiles.clear(ALICE, memory),
            extractor.end_other_sessions(ALICE, "s1"),
            store.record_reply(f"s{r % 40}", f"r{r}-0", "x", [], "completed"),
        )


async def test_message_from_before_the_deletion_is_never_extracted(pool):
    """Even if the deletion missed it when it moved the positions."""
    memory = FakeLongTermMemory({})
    store, extractor = _extractor(pool, memory)
    await _say(store, "s", "a")
    await CustomerProfiles(pool).clear(ALICE, memory)
    await query("UPDATE conversations SET extracted_through = 0, extract_after = now()")
    await _say(store, "s", "b")
    await _drain(extractor)
    assert _texts(memory) == ["b"]


async def test_per_turn_extraction_is_undone_by_a_deletion_too(make_client):
    release = asyncio.Event()

    class Slow(FakeLongTermMemory):
        async def remember(self, *args):
            await release.wait()
            await super().remember(*args)

    memory = Slow({})
    client, app = await make_client(long_term=memory, long_term_memory_trigger="turn")
    await chat(client, ALICE, "hello, I live in Toronto", session_id="s")
    await client.delete("/memory", headers={"X-User-Id": ALICE})
    release.set()
    await app.state.ctx.background.drain()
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


@pytest.mark.parametrize(
    ("text", "stop_reason"),
    [
        ("", "end_turn"),
        ("I can't help with that.", "end_turn"),
        ('{"memory": [{"text": "Lives in Tor', "max_tokens"),
        ('{"memory": [{"text": "Lives in Toronto"}]}', "refusal"),
        ('{"facts": []}', "end_turn"),
        ("[]", "end_turn"),
        ('{"memory": {}}', "end_turn"),
        ('{"memory": ["Lives in Toronto"]}', "end_turn"),
        ('{"memory": [{"fact": "Lives in Toronto"}]}', "end_turn"),
    ],
)
def test_unusable_extraction_is_an_error(text, stop_reason):
    """Regression: mem0 logs these and reports success, so the whole batch was lost silently."""
    with pytest.raises(UnusableExtraction):
        check_extraction(text, stop_reason)


def test_usable_extraction_passes():
    for text in ('{"memory": []}', '```json\n{"memory": [{"text": "x"}]}\n```', 'Here: {"memory": []}'):
        check_extraction(text, "end_turn")


async def test_unusable_answer_from_the_model_reaches_the_caller(pool, tmp_path):
    """Through the real mem0 and our metered client; only the HTTP call is replaced."""
    import uuid
    from types import SimpleNamespace

    from supportpilot.config import Settings
    from supportpilot.extraction import _unusable
    from supportpilot.longterm import Mem0LongTermMemory

    collection = f"mem0_test_{uuid.uuid4().hex[:8]}"
    memory = Mem0LongTermMemory(
        database_url=TEST_DATABASE_URL,
        model="claude-haiku-5-5",
        api_key="unused",
        embedding_model=Settings(_env_file=None).embedding_model,
        collection=collection,
        history_db=str(tmp_path / "history.db"),
        keep_recent_messages=False,
    )
    answer = {}

    def create(**params):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=answer["text"])],
            stop_reason=answer["stop"],
            usage=None,
        )

    memory._memory.llm.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    message = [{"role": "user", "content": "I live in Toronto"}]
    try:
        answer.update(text='{"memory": [{"text": "Lives in', stop="max_tokens")
        with pytest.raises(Exception) as failure:
            await memory.remember(ALICE, message, {"batch_id": "s:1"})
        assert _unusable(failure.value)
        answer.update(text='{"memory": [{"text": "Lives in Toronto"}]}', stop="end_turn")
        await memory.remember(ALICE, message, {"batch_id": "s:1"})
        assert await memory.has_batch(ALICE, "s:1")
        # Without recent messages nothing about the customer is written to the local file.
        db = memory._memory.db.connection
        assert db.execute("SELECT count(*) FROM history").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (0,)
        await memory.forget(ALICE)
        assert await memory.list_all(ALICE) == []
    finally:
        await query(f"DROP TABLE IF EXISTS {collection}, {collection}_entities")

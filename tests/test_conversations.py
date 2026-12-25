"""Conversations in Postgres: nothing the customer wrote is lost, one reply per turn, own data only."""

import asyncio

import pytest
from redis.asyncio import Redis

from supportpilot.actions import FAILED_REPLY
from supportpilot.conversations import NO_REPLY, ConversationStore, SessionOwnershipError
from supportpilot.db import ensure_conversation_schema
from supportpilot.llm.rule_based import RuleBasedLLM
from supportpilot.memory import ConversationMemory
from tests.conftest import (
    ALICE,
    BOB,
    TEST_REDIS_URL,
    chat,
    confirm,
    fetch_order,
    query,
    stored_messages,
)

CHANGE_1001 = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"


class SpyLLM(RuleBasedLLM):
    """Records what the agent was given; ``fail_when`` makes a call raise."""

    def __init__(self, fail_when=lambda messages: False):
        self.fail_when = fail_when
        self.calls = []
        self.suffixes = []

    async def respond(self, system, messages, tools, on_text, *, system_suffix=None, name="respond"):
        self.calls.append(messages)
        self.suffixes.append(system_suffix)
        if self.fail_when(messages):
            raise RuntimeError("model is down")
        return await super().respond(system, messages, tools, on_text, system_suffix=system_suffix, name=name)


async def _flush_redis():
    redis = Redis.from_url(TEST_REDIS_URL)
    await redis.flushdb()
    await redis.aclose()


def _get(client, user, path, **params):
    return client.get(path, params=params, headers={"X-User-Id": user})


# --- Nothing is lost -----------------------------------------------------------------------------


async def test_customer_message_is_kept_when_the_model_fails(make_client):
    client, _ = await make_client(llm=SpyLLM(fail_when=lambda m: True))
    turn = await chat(client, ALICE, "Where is ORD-1002?", session_id="s-fail")
    assert turn["error"]
    [user, reply] = await stored_messages("s-fail")
    assert (user["content"], user["status"]) == ("Where is ORD-1002?", "received")
    assert (reply["content"], reply["status"]) == (FAILED_REPLY, "failed")


async def test_message_is_stored_before_the_model_is_called(make_client):
    """A crash during the call can therefore not lose it."""
    seen = []

    class Peek(RuleBasedLLM):
        async def classify_intent(self, system, messages):
            seen.append(await stored_messages("s-peek"))
            return await super().classify_intent(system, messages)

    client, _ = await make_client(llm=Peek())
    await chat(client, ALICE, "List my orders", session_id="s-peek")
    assert [(m["role"], m["content"]) for m in seen[0]] == [("user", "List my orders")]


async def test_change_that_was_applied_is_recorded_even_if_the_reply_fails(make_client):
    """The address was changed, then the model failed: history must not say it was not applied."""

    def after_the_change(messages):
        last = messages[-1]["content"]
        return isinstance(last, list) and any("new_address" in str(b.get("content")) for b in last)

    llm = SpyLLM(fail_when=after_the_change)
    client, _ = await make_client(llm=llm)
    turn = await chat(client, ALICE, CHANGE_1001, session_id="s-half")
    with pytest.raises(RuntimeError):
        await confirm(client, ALICE, turn["confirmation"]["thread_id"], "approve")
    assert (await fetch_order("ORD-1001"))["address_events"] == 1
    [_, reply] = await stored_messages("s-half")
    assert reply["status"] == "failed"
    assert any(a.startswith("update_address(") and a.endswith("succeeded") for a in reply["actions"])


@pytest.mark.parametrize(
    ("decision", "ttl", "http", "logged"),
    [
        ("approve", 900, 200, "succeeded"),
        ("reject", 900, 200, "The customer declined"),
        ("approve", 0, 410, "expired"),
    ],
)
async def test_every_ending_leaves_one_reply(make_client, decision, ttl, http, logged):
    client, _ = await make_client(confirmation_ttl_seconds=ttl)
    turn = await chat(client, ALICE, CHANGE_1001, session_id="s-end")
    assert [m["status"] for m in await stored_messages("s-end")] == ["received", "awaiting_confirmation"]
    resp = await confirm(client, ALICE, turn["confirmation"]["thread_id"], decision)
    assert resp.status_code == http
    messages = await stored_messages("s-end")
    assert [m["status"] for m in messages] == ["received", "completed"]
    assert any(logged in a for a in messages[1]["actions"])


async def test_a_failure_never_replaces_a_completed_reply(pool):
    store = ConversationStore(pool)
    await store.begin_turn("s", ALICE, "t1", "hi")
    await store.record_reply("s", "t1", "Hello!", [], "completed")
    await store.record_reply("s", "t1", FAILED_REPLY, [], "failed")
    assert [m["content"] for m in await stored_messages("s")] == ["hi", "Hello!"]


# --- The window: Postgres is the truth, Redis a copy ---------------------------------------------


async def test_conversation_continues_after_redis_is_flushed(make_client):
    llm = SpyLLM()
    client, _ = await make_client(llm=llm)
    await chat(client, ALICE, "What is the status of ORD-1002?", session_id="s-flush")
    await _flush_redis()
    await chat(client, ALICE, "List my orders", session_id="s-flush")
    second_turn = next(m for m in llm.calls if m[-1]["content"] == "List my orders")
    assert second_turn[0]["content"] == "What is the status of ORD-1002?"
    assert "Order ORD-1002 is shipped" in second_turn[1]["content"]


async def test_session_cannot_be_taken_over_after_redis_is_flushed(client):
    await chat(client, ALICE, "List my orders", session_id="s-own")
    await _flush_redis()
    resp = await client.post(
        "/chat", json={"message": "hi", "session_id": "s-own"}, headers={"X-User-Id": BOB}
    )
    assert resp.status_code == 403
    assert len(await stored_messages("s-own")) == 2


async def test_stale_or_broken_cache_is_not_used(pool):
    redis = Redis.from_url(TEST_REDIS_URL)
    store = ConversationStore(pool)
    memory = ConversationMemory(redis, store, ttl_seconds=60)
    await memory.begin_turn("s", ALICE, "t1", "one")
    await memory.record_reply("s", "t1", "first")
    await store.begin_turn("s", ALICE, "t2", "two")  # another instance writes; our copy is now old
    await store.record_reply("s", "t2", "second", [], "completed")
    window = await memory.begin_turn("s", ALICE, "t3", "three")
    assert [m["content"] for m in window.messages] == ["one", "first", "two", "second"]
    await memory.record_reply("s", "t3", "third")
    await redis.set("sp:session:s:window", "not json")
    window = await memory.begin_turn("s", ALICE, "t4", "four")
    assert [m["content"] for m in window.messages][-2:] == ["three", "third"]
    await redis.aclose()


async def test_up_to_date_cache_is_used(pool, monkeypatch):
    redis = Redis.from_url(TEST_REDIS_URL)
    memory = ConversationMemory(redis, ConversationStore(pool), ttl_seconds=60)
    await memory.begin_turn("s", ALICE, "t1", "one")
    await memory.record_reply("s", "t1", "first")

    async def no_database(*args, **kwargs):
        raise AssertionError("the window should come from Redis")

    monkeypatch.setattr(memory.store, "window", no_database)
    window = await memory.begin_turn("s", ALICE, "t2", "two")
    assert [m["content"] for m in window.messages] == ["one", "first"]
    await redis.aclose()


async def test_unanswered_message_is_shown_as_such(pool):
    store = ConversationStore(pool)
    await store.begin_turn("s", ALICE, "t1", "one")  # the process died here
    seq = (await store.begin_turn("s", ALICE, "t2", "two")).seq
    window = await store.window("s", before=seq)
    assert [m["content"] for m in window.messages] == ["one", NO_REPLY]


async def test_concurrent_messages_in_one_session_are_all_stored(pool):
    store = ConversationStore(pool)

    async def turn(i):
        await store.begin_turn("s", ALICE, f"t{i}", f"q{i}")
        await store.record_reply("s", f"t{i}", f"a{i}", [], "completed")

    await asyncio.gather(*(turn(i) for i in range(12)))
    messages = await stored_messages("s")
    assert len(messages) == 24
    assert all(
        u["content"][1:] == a["content"][1:] for u, a in zip(messages[::2], messages[1::2], strict=True)
    )


async def test_two_customers_racing_for_a_new_session_id(pool):
    store = ConversationStore(pool)
    results = await asyncio.gather(
        *(store.begin_turn("s", u, f"t-{u}", "hi") for u in (ALICE, BOB)), return_exceptions=True
    )
    assert sorted(isinstance(r, SessionOwnershipError) for r in results) == [False, True]


async def test_tables_are_added_to_an_existing_database(settings, clean_state):
    """A data volume from before this change has no conversation tables; the API creates them."""
    from supportpilot.api.app import create_app

    await query("DROP TABLE conversation_summaries, messages, conversations CASCADE")
    for _ in range(2):  # and starting again is harmless
        app = create_app(settings, llm=RuleBasedLLM())
        async with app.router.lifespan_context(app):
            pass
    assert await query("SELECT count(*) AS n FROM messages") == [{"n": 0}]


# --- History API -----------------------------------------------------------------------------------


async def test_history_can_be_paged_through(client):
    for i in range(5):
        await chat(client, ALICE, f"hello number {i}", session_id="s-page")
    page = (await _get(client, ALICE, "/sessions/s-page/messages", turns=2)).json()
    assert [m["content"] for m in page["messages"][::2]] == ["hello number 3", "hello number 4"]
    seen = []
    cursor = None
    while True:
        params = {"turns": 2} | ({"before": cursor} if cursor else {})
        page = (await _get(client, ALICE, "/sessions/s-page/messages", **params)).json()
        seen = [m["content"] for m in page["messages"] if m["role"] == "user"] + seen
        if (cursor := page["next_cursor"]) is None:
            break
    assert seen == [f"hello number {i}" for i in range(5)]


async def test_sessions_are_listed_most_recent_first(client):
    for i in range(3):
        await chat(client, ALICE, f"hello {i}", session_id=f"s-{i}")
    await chat(client, BOB, "hello from bob", session_id="s-bob")
    first = (await _get(client, ALICE, "/sessions", limit=2)).json()
    rest = (await _get(client, ALICE, "/sessions", limit=2, cursor=first["next_cursor"])).json()
    assert [s["session_id"] for s in first["sessions"] + rest["sessions"]] == ["s-2", "s-1", "s-0"]
    assert first["sessions"][0]["title"] == "hello 2" and first["sessions"][0]["message_count"] == 2
    assert rest["next_cursor"] is None
    assert (await _get(client, ALICE, "/sessions", cursor="garbage")).status_code == 422


async def test_search_finds_only_own_messages(client):
    await chat(client, ALICE, "hello, my headphones are broken", session_id="s-a")
    await chat(client, BOB, "hello, my headphones are great", session_id="s-b")
    hits = (await _get(client, ALICE, "/sessions/search", q="headphone")).json()["hits"]
    assert [(h["session_id"], h["content"]) for h in hits] == [("s-a", "hello, my headphones are broken")]


async def test_other_customers_conversations_are_invisible(client):
    await chat(client, ALICE, "List my orders", session_id="s-private")
    foreign = await _get(client, BOB, "/sessions/s-private/messages")
    missing = await _get(client, BOB, "/sessions/nope/messages")
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()  # does not even reveal that it exists
    assert (await _get(client, BOB, "/sessions")).json()["sessions"] == []
    assert (await client.get("/sessions")).status_code == 401


async def test_a_message_cannot_belong_to_someone_elses_conversation(pool):
    import psycopg

    await ConversationStore(pool).begin_turn("s", ALICE, "t1", "hi")
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        await query(
            "INSERT INTO messages (session_id, user_id, turn_id, turn_seq, role, content, status) "
            "VALUES ('s', %s, 't2', 99, 'user', 'x', 'received')",
            BOB,
        )


async def test_conversation_goes_on_while_redis_is_down(make_client):
    from redis.exceptions import ConnectionError as RedisDown

    client, app = await make_client()

    def down(*args, **kwargs):
        raise RedisDown("down")

    redis = app.state.ctx.redis
    await chat(client, ALICE, "hello", session_id="s-down")
    redis.execute_command = redis.pipeline = down
    turn = await chat(client, ALICE, "List my orders", session_id="s-down")
    assert turn["error"] is None and "ORD-1001" in turn["reply"]
    assert [m["status"] for m in await stored_messages("s-down")] == ["received", "completed"] * 2


async def test_confirmation_while_redis_is_down(make_client):
    from redis.exceptions import ConnectionError as RedisDown

    client, app = await make_client()
    thread_id = (await chat(client, ALICE, CHANGE_1001, session_id="s"))["confirmation"]["thread_id"]

    async def down(*args, **kwargs):
        raise RedisDown("down")

    redis = app.state.ctx.redis
    lock, redis.set = redis.set, down
    refused = await confirm(client, ALICE, thread_id, "approve")
    assert refused.status_code == 503 and "Nothing was changed" in refused.text
    assert (await fetch_order("ORD-1001"))["address_events"] == 0
    # Redis goes away while the change is being made: the customer still hears that it was made.
    redis.set, redis.delete = lock, down
    assert (await confirm(client, ALICE, thread_id, "approve")).status_code == 200
    assert (await fetch_order("ORD-1001"))["address_events"] == 1


async def test_table_from_an_earlier_version_gets_the_new_columns(pool):
    """Regression: CREATE TABLE IF NOT EXISTS left them out, and summaries silently stopped."""
    new = "summary_retry_turns, unusable_answers"
    await query("ALTER TABLE conversations DROP COLUMN summary_retry_turns, DROP COLUMN unusable_answers")
    await ensure_conversation_schema(pool)
    await ensure_conversation_schema(pool)
    await ConversationStore(pool).begin_turn("s", ALICE, "t", "hello")
    assert await query(f"SELECT {new} FROM conversations") == [
        {"summary_retry_turns": 0, "unusable_answers": 0}
    ]


async def test_nul_in_a_path_or_cursor_is_a_client_error(client):
    import base64

    assert (await _get(client, ALICE, "/sessions/a%00b/messages")).status_code == 404
    cursor = base64.urlsafe_b64encode(b"2026-01-01T00:00:00+00:00|a\x00b").decode()
    assert (await _get(client, ALICE, "/sessions", cursor=cursor)).status_code == 422


async def test_nul_characters_do_not_break_storage(client):
    turn = await chat(client, ALICE, "hello\x00 there", session_id="s-nul")
    assert turn["error"] is None
    assert (await stored_messages("s-nul"))[0]["content"] == "hello there"

"""Too many messages, two messages at once, and what happens to the locks after a crash."""

import asyncio

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisDown

from supportpilot.limits import Busy, Lock
from supportpilot.llm.rule_based import RuleBasedLLM
from tests.conftest import (
    ALICE,
    BOB,
    TEST_REDIS_URL,
    bearer,
    chat,
    confirm,
    fetch_order,
    query,
    stored_messages,
)

CHANGE_1001 = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"


class Counting(RuleBasedLLM):
    calls = 0

    async def respond(self, *args, **kwargs):
        self.calls += 1
        return await super().respond(*args, **kwargs)


async def _post(client, message, user=ALICE, session="s"):
    return await client.post("/chat", json={"message": message, "session_id": session}, headers=bearer(user))


async def test_too_many_messages_are_refused_before_any_model_call(make_client, monkeypatch):
    monkeypatch.setattr("supportpilot.limits.time.time", lambda: 1_800_000_010.0)  # stay within a minute
    llm = Counting()
    client, _ = await make_client(llm=llm, rate_limit_per_minute=3)
    question = (await chat(client, ALICE, CHANGE_1001, session_id="s0"))["confirmation"]
    for i in (1, 2):
        await chat(client, ALICE, "List my orders", session_id=f"s{i}")  # a new conversation does not help
    before = llm.calls
    refused = await _post(client, "List my orders", session="s3")
    assert refused.status_code == 429 and 0 < int(refused.headers["Retry-After"]) <= 60
    assert llm.calls == before and await stored_messages("s3") == []
    # Others are not affected, and what was already asked can still be answered and read.
    assert (await _post(client, "List my orders", user=BOB, session="b")).status_code == 200
    assert (await confirm(client, ALICE, question["thread_id"], "approve")).status_code == 200
    assert (await fetch_order("ORD-1001"))["address_events"] == 1
    assert (await client.get("/sessions", headers=bearer(ALICE))).status_code == 200

    monkeypatch.setattr("supportpilot.limits.time.time", lambda: 1_800_000_070.0)
    assert (await _post(client, "List my orders")).status_code == 200


async def test_second_message_waits_for_the_first(make_client):
    answering, go_on = asyncio.Event(), asyncio.Event()

    class Slow(RuleBasedLLM):
        async def respond(self, *args, **kwargs):
            answering.set()
            await go_on.wait()
            return await super().respond(*args, **kwargs)

    client, _ = await make_client(llm=Slow(), agent_architecture="single")
    first = asyncio.create_task(chat(client, ALICE, "List my orders", session_id="s"))
    await answering.wait()
    second = await _post(client, "And ORD-1002?")
    assert second.status_code == 409 and "still being answered" in second.text
    assert len(await stored_messages("s")) == 1  # not stored: the customer sends it again
    go_on.set()
    assert (await first)["reply"]
    assert (await _post(client, "And ORD-1002?")).status_code == 200


async def test_failed_turn_frees_the_conversation(make_client):
    class Broken(RuleBasedLLM):
        async def respond(self, *args, **kwargs):
            raise RuntimeError("model is down")

    client, _ = await make_client(llm=Broken(), agent_architecture="single")
    for _ in range(2):
        assert (await chat(client, ALICE, "List my orders", session_id="s"))["error"]


async def test_someone_elses_conversation_stays_usable(make_client):
    client, _ = await make_client()
    await chat(client, ALICE, "List my orders", session_id="s")
    assert (await _post(client, "hi", user=BOB)).status_code == 403
    assert (await _post(client, "List my orders")).status_code == 200


async def test_without_redis_chatting_goes_on(make_client):
    client, app = await make_client(rate_limit_per_minute=1)

    def down(*args, **kwargs):
        raise RedisDown("down")

    redis = app.state.ctx.redis
    redis.execute_command = redis.pipeline = down
    for _ in range(3):
        assert (await chat(client, ALICE, "List my orders", session_id="s"))["error"] is None


async def test_lock_is_renewed_while_held_and_expires_after_a_crash():
    async with Redis.from_url(TEST_REDIS_URL) as redis:
        await redis.delete("k")
        lock = await Lock.take(redis, "k", ttl_seconds=0.3)
        await asyncio.sleep(0.6)
        for _ in range(2):
            try:
                await Lock.take(redis, "k")
                raise AssertionError("taken twice")
            except Busy:
                pass
        lock._renewing.cancel()  # the holder dies
        await asyncio.sleep(0.4)
        other = await Lock.take(redis, "k")
        await lock.release()  # too late: it must not free the lock of the new holder
        assert await redis.exists("k")
        await other.release()
        assert not await redis.exists("k")


async def test_two_first_messages_at_once(make_client):
    client, _ = await make_client()
    results = await asyncio.gather(*(_post(client, f"hello {i}", session="new") for i in range(4)))
    assert sorted({r.status_code for r in results}) in ([200], [200, 409])
    assert await query("SELECT count(*) AS n FROM conversations") == [{"n": 1}]

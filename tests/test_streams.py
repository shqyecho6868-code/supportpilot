"""A connection that breaks in the middle of an answer: the client reconnects and misses nothing."""

import asyncio

from supportpilot.llm.rule_based import RuleBasedLLM
from tests.conftest import ALICE, BOB, bearer, chat, parse_sse, query

QUESTION = "Where is ORD-1002?"


class Pausing(RuleBasedLLM):
    """Stops after the first words of the answer until ``go_on`` is set."""

    def __init__(self):
        self.started, self.go_on = asyncio.Event(), asyncio.Event()

    async def respond(self, system, messages, tools, on_text, **kwargs):
        if isinstance(messages[-1]["content"], str):
            return await super().respond(system, messages, tools, on_text, **kwargs)
        words = []
        turn = await super().respond(system, messages, tools, words.append, **kwargs)
        on_text(words[0])
        self.started.set()
        await self.go_on.wait()
        for word in words[1:]:
            on_text(word)
        return turn


async def _resume(client, thread, after="0", user=ALICE):
    headers = {**bearer(user), "Last-Event-ID": after}
    return await client.get(f"/chat/{thread}/events", headers=headers)


def _ids(text):
    return [line[3:].strip() for line in text.splitlines() if line.startswith("id:")]


def _tokens(text):
    return "".join(d["text"] for n, d in parse_sse(text) if n == "token")


async def test_every_break_point_gives_the_same_answer(client):
    body = {"message": QUESTION, "session_id": "s"}
    full = (await client.post("/chat", json=body, headers=bearer(ALICE))).text
    thread = parse_sse(full)[0][1]["thread_id"]
    ids, events = _ids(full), parse_sse(full)
    assert len(ids) == len(events) > 5 and events[-1][0] == "done"
    for seen in range(len(events) - 1):
        rest = parse_sse((await _resume(client, thread, ids[seen])).text)
        assert events[: seen + 1] + rest == events


async def test_reconnecting_while_the_answer_is_still_being_written(make_client):
    llm = Pausing()
    client, _ = await make_client(llm=llm, agent_architecture="single")
    sending = asyncio.create_task(chat(client, ALICE, QUESTION, session_id="s"))
    await llm.started.wait()
    [row] = await query("SELECT turn_id FROM messages WHERE role = 'user'")
    resuming = asyncio.create_task(_resume(client, row["turn_id"]))
    await asyncio.sleep(1.5)  # longer than one wait for news
    assert not resuming.done()
    llm.go_on.set()
    original, resumed = await sending, (await resuming).text
    assert _tokens(resumed) == original["tokens"] and parse_sse(resumed)[-1][0] == "done"


async def test_expired_stream_is_answered_from_postgres(client):
    turn = await chat(client, ALICE, QUESTION, session_id="s")
    from redis.asyncio import Redis

    from tests.conftest import TEST_REDIS_URL

    redis = Redis.from_url(TEST_REDIS_URL)
    await redis.flushdb()
    await redis.aclose()
    events = parse_sse((await _resume(client, turn["meta"]["thread_id"], "5-0")).text)
    assert events[0][0] == "final" and events[0][1]["reply"] == turn["reply"]
    assert [n for n, _ in events] == ["final", "done"]


async def test_process_that_died_is_reported_and_not_waited_for(client, monkeypatch):
    monkeypatch.setattr("supportpilot.api.app.RENEW_SECONDS", 0)
    turn = await chat(client, ALICE, QUESTION, session_id="s")
    thread = turn["meta"]["thread_id"]
    await query("DELETE FROM messages WHERE role = 'assistant'")  # it never got to store an answer
    last = _ids((await _resume(client, thread)).text)[-1]
    events = parse_sse((await _resume(client, thread, last)).text)
    assert [n for n, _ in events] == ["error", "done"]


async def test_running_turn_is_not_reported_as_failed_when_redis_was_emptied(make_client):
    llm = Pausing()
    client, app = await make_client(llm=llm, agent_architecture="single")
    sending = asyncio.create_task(chat(client, ALICE, QUESTION, session_id="s"))
    await llm.started.wait()
    await app.state.ctx.redis.flushdb()
    [row] = await query("SELECT turn_id FROM messages WHERE role = 'user'")
    events = parse_sse((await _resume(client, row["turn_id"])).text)
    assert events[-2][0] == "error" and "Still being answered" in events[-2][1]["message"]
    assert await query("SELECT 1 FROM messages WHERE role = 'assistant'") == []
    llm.go_on.set()
    turn = await sending
    events = parse_sse((await _resume(client, row["turn_id"], "9999999999999-0")).text)
    assert events[0] == ("final", {"thread_id": row["turn_id"], "reply": turn["reply"]})


async def test_question_is_repeated_after_a_break(client):
    change = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"
    turn = await chat(client, ALICE, change, session_id="s")
    events = parse_sse((await _resume(client, turn["meta"]["thread_id"], "9999999999999-0")).text)
    assert events[0][0] == "confirmation_required"
    assert events[0][1]["action_id"] == turn["confirmation"]["action_id"]


async def test_nobody_else_can_listen(client):
    thread = (await chat(client, ALICE, QUESTION, session_id="s"))["meta"]["thread_id"]
    assert (await _resume(client, thread, user=BOB)).status_code == 404
    assert (await _resume(client, "s:unknown")).status_code == 404
    assert (await _resume(client, thread, "$")).status_code == 422
    assert (await client.get(f"/chat/{thread}/events")).status_code == 401

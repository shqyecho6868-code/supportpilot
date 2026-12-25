"""Speech in and out, against a stand-in for the provider that speaks its protocol."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
import websockets

from supportpilot.api.app import BadRecording
from supportpilot.api.app import _recording as _recording_of
from supportpilot.speech import Speech, SpeechError, Transcript, spoken_sentences
from tests.conftest import ALICE, BOB, bearer, chat, confirm, parse_sse
from tests.test_restart import Server, _free_port

FRANK = "cust_006"


class Provider:
    """ "Hears" audio that is really text, and "speaks" by sending the text back as bytes."""

    def __init__(self):
        self.mode = "ok"  # or: refuse, drop, silent
        self.open = 0
        self.keys: list[str] = []

    async def handle(self, ws):
        self.open += 1
        self.keys.append(ws.request.headers["Authorization"])
        try:
            await self._task(ws)
        except websockets.ConnectionClosed:
            pass
        finally:
            self.open -= 1

    async def _task(self, ws):
        async def event(name, **more):
            header = {"event": name, **more.pop("header", {})}
            await ws.send(json.dumps({"header": header, "payload": more}))

        heard = ""
        async for raw in ws:
            if isinstance(raw, bytes):
                if self.mode == "drop":
                    return await ws.close(1011)
                heard += raw.decode()
                sentence = {"sentence_id": 1, "text": heard, "sentence_end": False}
                await event("result-generated", output={"sentence": sentence})
                continue
            message = json.loads(raw)
            match message["header"]["action"]:
                case "run-task" if self.mode == "refuse":
                    return await event("task-failed", header={"error_code": "Q", "error_message": "used up"})
                case "run-task":
                    await event("task-started")
                case "continue-task":
                    await ws.send(message["payload"]["input"]["text"].encode())
                case "finish-task" if self.mode != "silent":
                    await event("task-finished")


@pytest.fixture
async def provider():
    provider = Provider()
    async with websockets.serve(provider.handle, "127.0.0.1", 0) as server:
        provider.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        yield provider


@pytest.fixture
def speech(provider):
    return Speech(
        "secret", url=provider.url, recognition_model="r", synthesis_model="s", voice="v", answer_seconds=0.3
    )


async def _items(*items, then=None):
    for item in items:
        yield item
    if then:
        await then.wait()


async def _all(stream):
    return [item async for item in stream]


# --- the provider -------------------------------------------------------------------------------------


async def test_text_appears_while_the_customer_is_still_speaking(speech, provider):
    still_speaking = asyncio.Event()
    heard = speech.transcribe(_items(b"Where is ", b"ORD6001?", then=still_speaking))
    assert await anext(heard) == Transcript("Where is")
    assert await anext(heard) == Transcript("Where is ORD-6001?")
    still_speaking.set()
    assert await _all(heard) == [Transcript("Where is ORD-6001?", final=True)]
    assert provider.keys == ["Bearer secret"]


async def test_first_sentence_is_heard_before_the_second_is_written(speech):
    not_finished = asyncio.Event()
    audio = speech.speak(_items("One.", then=not_finished))
    assert await anext(audio) == b"One."
    not_finished.set()
    assert await _all(audio) == []
    assert await _all(speech.speak(_items())) == []  # nothing to say: no call


@pytest.mark.parametrize("mode", ["refuse", "drop", "silent"])
async def test_provider_that_fails_is_reported_and_never_waited_for(speech, provider, mode):
    provider.mode = mode
    async with asyncio.timeout(3):
        with pytest.raises(SpeechError):
            await _all(speech.transcribe(_items(b"hello")))
        if mode != "drop":
            with pytest.raises(SpeechError):
                await _all(speech.speak(_items("Hello.")))
        await _until(lambda: provider.open == 0)


async def test_no_provider_at_all():
    speech = Speech("k", url="ws://127.0.0.1:1", recognition_model="r", synthesis_model="s", voice="v")
    with pytest.raises(SpeechError):
        await _all(speech.speak(_items("Hello.")))


async def _until(check):
    for _ in range(150):
        if check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it did not happen")


# --- what is read aloud ---------------------------------------------------------------------------------


async def _spoken(*events):
    return await _all(spoken_sentences(_items(*({"event": e, "data": json.dumps(d)} for e, d in events))))


async def test_replies_are_spoken_sentence_by_sentence():
    tokens = ["Let me ", "check. It is ", "in Denver.\n\nReturns take 30 days ", "[Returns Policy § Window]."]
    events = [("token", {"text": t}) for t in tokens]
    assert await _spoken(*events, ("final", {"reply": "all of it"}), ("done", {})) == [
        "Let me check.",
        "It is in Denver.",
        "Returns take 30 days.",
    ]
    assert await _spoken(("final", {"reply": "From Postgres."})) == ["From Postgres."]
    assert await _spoken(("error", {"message": "Something went wrong."})) == ["Something went wrong."]
    [question] = await _spoken(("confirmation_required", {"message": "Confirm the refund of $31.98."}))
    assert question.endswith("Please answer on the screen.")


# --- the API --------------------------------------------------------------------------------------------


async def test_reply_as_audio(make_client, provider):
    client, _ = await make_client(dashscope_api_key="k", speech_url=provider.url)
    turn = await chat(client, ALICE, "Where is ORD-1002?", session_id="s")
    url = f"/chat/{turn['meta']['thread_id']}/speech"
    resp = await client.get(url, headers=bearer(ALICE))
    assert resp.headers["content-type"] == "audio/mpeg" and resp.text == turn["reply"]
    assert (await client.get(url, headers=bearer(BOB))).status_code == 404
    provider.mode = "refuse"
    failed = await client.get(url, headers=bearer(ALICE))
    assert failed.status_code == 502 and "used up" not in failed.text


async def test_answered_question_is_not_read_aloud_again(make_client, provider):
    client, _ = await make_client(dashscope_api_key="k", speech_url=provider.url, agent_architecture="single")
    question = (await chat(client, FRANK, "Please refund ORD-6001", session_id="s"))["confirmation"]
    url = f"/chat/{question['thread_id']}"
    assert "Please confirm" in (await client.get(f"{url}/speech", headers=bearer(FRANK))).text
    reply = (await confirm(client, FRANK, question["thread_id"], "approve")).json()["reply"]
    assert (await client.get(f"{url}/speech", headers=bearer(FRANK))).text == reply
    events = parse_sse((await client.get(f"{url}/events", headers=bearer(FRANK))).text)
    assert "confirmation_required" not in [n for n, _ in events]


async def test_reading_aloud_is_limited(make_client, provider):
    client, _ = await make_client(
        dashscope_api_key="k",
        speech_url=provider.url,
        rate_limit_per_minute=1000,
        agent_architecture="single",
    )
    turn = await chat(client, ALICE, "Where is ORD-1002?", session_id="s")
    client._transport.app.state.ctx.settings.rate_limit_per_minute = 1
    url = f"/chat/{turn['meta']['thread_id']}/speech"
    codes = [(await client.get(url, headers=bearer(ALICE))).status_code for _ in range(3)]
    assert codes.count(429) >= 1 and codes[0] == 200


async def test_audio_that_trickles_in_is_cut_off(monkeypatch):
    class Socket:
        async def receive(self):
            clock[0] += 5
            return {"type": "websocket.receive", "bytes": b"x"}

    clock = [0.0]
    monkeypatch.setattr("supportpilot.api.app.time.monotonic", lambda: clock[0])
    with pytest.raises(BadRecording):
        await _all(_recording_of(Socket(), 2))


async def test_without_a_key_there_is_no_speech(client):
    turn = await chat(client, ALICE, "Where is ORD-1002?", session_id="s")
    resp = await client.get(f"/chat/{turn['meta']['thread_id']}/speech", headers=bearer(ALICE))
    assert resp.status_code == 503


@asynccontextmanager
async def _recording(server, user=ALICE):
    async with websockets.connect(f"ws://127.0.0.1:{server.port}/speech/transcribe") as ws:
        await ws.send(json.dumps({"token": bearer(user)["Authorization"].removeprefix("Bearer ")}))
        assert json.loads(await ws.recv()) == {"type": "ready"}
        yield ws


async def test_speaking_into_the_api(clean_state, provider):
    server = Server(_free_port())
    server.env = {"DASHSCOPE_API_KEY": "k", "SPEECH_URL": provider.url, "SPEECH_MAX_SECONDS": "1"}
    stop = json.dumps({"type": "stop"})
    try:
        await asyncio.to_thread(server.start)
        async with _recording(server) as ws:
            await ws.send(b"Where is ORD6001?")
            assert json.loads(await ws.recv()) == {"type": "partial", "text": "Where is ORD-6001?"}
            await ws.send(stop)
            assert json.loads(await ws.recv()) == {"type": "transcript", "text": "Where is ORD-6001?"}
        async with _recording(server) as ws:
            await ws.send(stop)
            assert json.loads(await ws.recv())["code"] == "no_speech"
        async with _recording(server) as ws:
            await ws.send(b"x" * 32_001)
            assert json.loads(await ws.recv())["code"] == "bad_recording"
        async with _recording(server) as ws:  # hangs up in the middle: the provider is let go as well
            await ws.send(b"Hello")
            await ws.recv()
            assert provider.open == 1
        await _until(lambda: provider.open == 0)
        provider.mode = "refuse"
        async with _recording(server) as ws:
            refused = json.loads(await ws.recv())
            assert refused["code"] == "unavailable" and "used up" not in refused["message"]
        for first in ('{"token": "x"}', "{}", "[]", "nonsense"):
            async with websockets.connect(f"ws://127.0.0.1:{server.port}/speech/transcribe") as ws:
                await ws.send(first)
                assert json.loads(await ws.recv())["code"] == "unauthorized"
    finally:
        server.kill()

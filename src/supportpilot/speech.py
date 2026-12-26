"""Speech around the chat: spoken words to text, and replies to spoken words. The agent only ever sees text.

Claude has no speech, so this is a second provider (Alibaba Cloud Model Studio, Singapore), reached over one
WebSocket protocol for both directions: run-task, then data in both directions at once, then finish-task.

* Recognition runs while the customer is still speaking. What it returns is shown to them, and they send it
  like a typed message: a word that was misheard is seen before anything happens.
* Synthesis starts with the first finished sentence of a reply, not with the finished reply.
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import websockets

from supportpilot.observability import get_tracer

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000  # PCM, 16 bit, mono
BYTES_PER_SECOND = SAMPLE_RATE * 2

_ORDER = re.compile(r"\bORD[\s-]?(\d{4})\b", re.I)
_CITATION = re.compile(r"\s*\[[^\]]*§[^\]]*\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


class SpeechError(Exception):
    """The provider failed. ``task_id`` finds the call in its logs."""

    def __init__(self, reason: str, task_id: str):
        super().__init__(f"{reason} (task {task_id})")
        self.task_id = task_id


@dataclass(frozen=True)
class Transcript:
    text: str  # everything heard so far
    final: bool = False


class Speech:
    def __init__(
        self,
        api_key: str,
        *,
        url: str,
        recognition_model: str,
        synthesis_model: str,
        voice: str,
        answer_seconds: float = 15.0,  # the provider has to say something within this time
    ):
        self._key, self._url, self._wait = api_key, url, answer_seconds
        self._recognition, self._synthesis, self._voice = recognition_model, synthesis_model, voice

    async def transcribe(self, audio: AsyncIterator[bytes]) -> AsyncIterator[Transcript]:
        """Text while ``audio`` (PCM) is still coming in; the last one is final, and empty if nobody spoke."""
        parameters = {
            "format": "pcm",
            "sample_rate": SAMPLE_RATE,
            "language_hints": ["en"],
            "vad_model": "near_meeting_16k",  # somebody close to a microphone
        }
        sentences: dict[int, str] = {}
        async with self._task("asr", "recognition", self._recognition, parameters) as task:

            async def send() -> None:
                async for chunk in audio:
                    await task.ws.send(chunk)
                await task.command("finish-task")

            async for message in task.exchange(send()):
                sentence = message["payload"]["output"]["sentence"]
                if sentence.get("heartbeat") or not sentence.get("text"):
                    continue
                sentences[sentence["sentence_id"]] = sentence["text"].strip()
                yield Transcript(_written(sentences))
        yield Transcript(_written(sentences), final=True)

    async def speak(self, sentences: AsyncIterator[str]) -> AsyncIterator[bytes]:
        """MP3 for sentences that may still be in the making. Nothing is opened before there is one."""
        first = await anext(sentences, None)
        if first is None:
            return
        parameters = {"text_type": "PlainText", "voice": self._voice, "format": "mp3", "sample_rate": 24_000}
        async with self._task("tts", "SpeechSynthesizer", self._synthesis, parameters) as task:

            async def send() -> None:
                await task.command("continue-task", {"text": first})
                async for sentence in sentences:
                    await task.command("continue-task", {"text": f" {sentence}"})
                await task.command("finish-task")

            async for message in task.exchange(send()):
                if isinstance(message, bytes):
                    yield message

    @asynccontextmanager
    async def _task(self, kind: str, function: str, model: str, parameters: dict[str, Any]):
        task_id, started, task, level = str(uuid.uuid4()), time.monotonic(), None, "ERROR"
        try:
            async with websockets.connect(
                self._url,
                additional_headers={"Authorization": f"Bearer {self._key}"},
                open_timeout=5,
                close_timeout=0.1,  # everything has arrived by then; nobody should wait for the goodbye
            ) as ws:
                task = _Task(ws, task_id, self._wait)
                await task.command(
                    "run-task",
                    {},
                    task_group="audio",
                    task=kind,
                    function=function,
                    model=model,
                    parameters=parameters,
                )
                await task.started()
                yield task
                level = None
        except (OSError, TimeoutError, KeyError, ValueError, websockets.WebSocketException) as exc:
            raise SpeechError(type(exc).__name__, task_id) from exc
        finally:
            # Recorded at the end and not as a span around it: a generator may be finished in another context
            # than it was started in.
            with get_tracer().span(f"speech:{kind}", as_type="tool") as obs:
                usage = task.usage if task else None
                seconds = round(time.monotonic() - started, 3)
                obs.update(
                    level=level,
                    metadata={"model": model, "task_id": task_id, "usage": usage, "seconds": seconds},
                )


class _Task:
    """One recognition or synthesis on an open connection."""

    def __init__(self, ws: websockets.ClientConnection, task_id: str, wait: float):
        self.ws, self._id, self._wait = ws, task_id, wait
        self.usage: dict[str, Any] | None = None

    async def command(self, action: str, given: dict[str, Any] | None = None, **payload: Any) -> None:
        header = {"action": action, "task_id": self._id, "streaming": "duplex"}
        await self.ws.send(json.dumps({"header": header, "payload": {**payload, "input": given or {}}}))

    async def started(self) -> None:
        message = await self._next()
        if message["header"]["event"] != "task-started":
            raise SpeechError("the task did not start", self._id)

    async def exchange(self, sending: Any) -> AsyncIterator[Any]:
        """Results while ``sending`` is still going on. The time limit starts when everything is sent: until
        then a silent provider may just have heard, or been given, nothing yet."""
        sender = asyncio.create_task(sending)
        receiver: asyncio.Task | None = None
        try:
            while True:
                receiver = receiver or asyncio.create_task(self._next(limited=False))
                waiting = {receiver} if sender.done() else {receiver, sender}
                done, _ = await asyncio.wait(
                    waiting,
                    timeout=self._wait if sender.done() else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if sender.done():
                    sender.result()  # what went wrong at the source is not the provider's fault
                if not done:
                    raise TimeoutError
                if receiver not in done:
                    continue
                message, receiver = receiver.result(), None
                if isinstance(message, bytes):
                    yield message
                    continue
                if message["header"]["event"] == "task-finished":
                    return
                self.usage = message["payload"].get("usage") or self.usage
                yield message
        finally:
            for task in (sender, receiver):
                if task:
                    task.cancel()

    async def _next(self, *, limited: bool = True) -> Any:
        async with asyncio.timeout(self._wait if limited else None):
            raw = await self.ws.recv()
        if isinstance(raw, bytes):
            return raw
        message = json.loads(raw)
        if message["header"]["event"] == "task-failed":
            why = message["header"]
            raise SpeechError(f"{why.get('error_code')}: {why.get('error_message')}", self._id)
        return message


def _written(sentences: dict[int, str]) -> str:
    """As a customer would have typed it: "ORD6001" is what the recognition makes of an order number."""
    text = " ".join(sentences[i] for i in sorted(sentences))
    return _ORDER.sub(lambda m: f"ORD-{m[1]}", text)


async def spoken_sentences(events: AsyncIterator[dict[str, str]]) -> AsyncIterator[str]:
    """The sentences of a reply, each as soon as it is finished, from the events of its turn."""
    rest, spoken = "", False
    async for event in events:
        data = json.loads(event["data"])
        if event["event"] == "token":
            *finished, rest = _SENTENCE_END.split(rest + data["text"])
            for sentence in finished:
                if text := _speakable(sentence):
                    spoken = True
                    yield text
            continue
        if text := _speakable(rest):  # the model stops here to use a tool, or is done
            spoken = True
            yield text
        rest = ""
        if event["event"] == "confirmation_required":
            yield f"{data['message']} Please answer on the screen."
        elif event["event"] == "error" or (event["event"] == "final" and not spoken):
            yield data.get("message") or data["reply"]


def _speakable(text: str) -> str:
    return _CITATION.sub("", text).replace("*", "").strip(" -")

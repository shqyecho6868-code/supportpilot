"""Talk to the assistant: a recording goes in, and the spoken reply comes out.

    uv run python scripts/voice.py question.wav --user cust_006
    uv run python scripts/voice.py --say "My order ORD-6001 never arrived." --user cust_006   # macOS

The recording is sent at the speed at which it was spoken, as a microphone would. Its text appears while it is
"spoken" and is sent like a typed message; the reply is written and, at the same time, saved as audio
(reply.mp3; --play plays it on macOS). Anything but 16 kHz mono WAV is converted with afconvert (macOS).
"""

import argparse
import asyncio
import json
import subprocess
import tempfile
import time
import uuid
import wave
from pathlib import Path

import httpx
import websockets

CHUNK_SECONDS = 0.1


def read_audio(path: Path) -> bytes:
    try:
        with wave.open(str(path)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2):
                return w.readframes(w.getnframes())
    except wave.Error:
        pass
    converted = Path(tempfile.mkdtemp()) / "audio.wav"
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(path), str(converted)], check=True
    )
    return read_audio(converted)


async def transcribe(url: str, token: str, audio: bytes) -> str | None:
    size = int(CHUNK_SECONDS * 32_000)
    async with websockets.connect(f"{url.replace('http', 'ws', 1)}/speech/transcribe") as ws:
        await ws.send(json.dumps({"token": token}))

        async def speak() -> float:
            for i in range(0, len(audio), size):
                await ws.send(audio[i : i + size])
                await asyncio.sleep(CHUNK_SECONDS)
            await ws.send(json.dumps({"type": "stop"}))
            return time.monotonic()

        speaking = None
        async for raw in ws:
            message = json.loads(raw)
            if message["type"] == "ready":
                speaking = asyncio.create_task(speak())
            elif message["type"] == "partial":
                print(f"\r... {message['text']}", end="", flush=True)
            elif message["type"] == "transcript":
                waited = time.monotonic() - await speaking
                print(f"\ryou> {message['text']}   [{waited:.1f} s after the last word]")
                return message["text"]
            else:
                print(f"\n[{message['code']}] {message['message']}")
                return None


async def ask(client: httpx.AsyncClient, text: str, session: str, out: Path) -> None:
    started = time.monotonic()
    speaking = None

    async def save_speech(thread: str) -> None:
        async with client.stream("GET", f"/chat/{thread}/speech") as resp:
            if resp.status_code != 200:
                await resp.aread()
                print(f"\n[no speech: {resp.text}]")
                return
            with out.open("wb") as f:
                async for chunk in resp.aiter_bytes():
                    if f.tell() == 0:
                        print(f"\n[first sound after {time.monotonic() - started:.1f} s]", flush=True)
                    f.write(chunk)

    print("bot> ", end="", flush=True)
    async with client.stream("POST", "/chat", json={"message": text, "session_id": session}) as resp:
        event = ""
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "meta":
                    speaking = asyncio.create_task(save_speech(data["thread_id"]))
                elif event == "token":
                    print(data["text"], end="", flush=True)
                elif event == "confirmation_required":
                    ids = f"{data['thread_id']} {data['action_id']}"
                    print(f"\n[confirmation required] {data['message']}")
                    print(f"  Speaking does not confirm it. In scripts/chat.py: /confirm {ids} approve")
                elif event == "error":
                    print(f"\n[error] {data['message']}")
    print(f"\n[reply complete after {time.monotonic() - started:.1f} s]")
    if speaking:
        try:
            await speaking
        except httpx.HTTPError:
            print("[the speech broke off; the text above is complete]")


async def talk(url: str, user: str, session: str, audio: bytes, out: Path) -> None:
    async with httpx.AsyncClient(base_url=url, timeout=120) as client:
        login = await client.post("/auth/login", json={"user_id": user})
        token = login.raise_for_status().json()["access_token"]
        client.headers["Authorization"] = f"Bearer {token}"
        if text := await transcribe(url, token, audio):
            await ask(client, text, session, out)


def main() -> None:
    formatter = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    parser.add_argument("audio", nargs="?", type=Path)
    parser.add_argument("--say", help="let macOS speak this text instead of a recording")
    parser.add_argument("--user", default="cust_006")
    parser.add_argument("--session", default=uuid.uuid4().hex[:12])
    parser.add_argument("--out", type=Path, default=Path("reply.mp3"))
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    if args.say:
        args.audio = Path(tempfile.mkdtemp()) / "say.aiff"
        subprocess.run(["say", "-v", "Samantha", "-o", str(args.audio), args.say], check=True)
    if not args.audio:
        parser.error("a recording or --say is needed")
    asyncio.run(talk(args.url, args.user, args.session, read_audio(args.audio), args.out))
    if args.play and args.out.exists():
        subprocess.run(["afplay", str(args.out)], check=False)


if __name__ == "__main__":
    main()

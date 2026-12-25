# Speech: talking instead of typing

Spoken words become text, and replies become spoken words. **The agent only ever sees text**, so nothing about
tools, refunds or cases had to change. This is dictation and reading aloud, as in a chat app. It is not a phone
line: nobody can interrupt the assistant, and the customer says when they are done.

```mermaid
flowchart LR
    mic["Microphone"] -->|"PCM while speaking"| ws["WS /speech/transcribe"]
    ws -->|"text while speaking"| see["The customer sees the text"]
    see -->|"POST /chat, as if typed"| agent["Agent"]
    agent --> events[("Events of the turn: Redis stream")]
    events --> text["Text on the screen"]
    events -->|"sentence by sentence"| tts["GET /chat/{thread_id}/speech: MP3"]
```

## Decisions

- **Two small endpoints next to the chat, not a voice chat of their own.** Recognition returns text; the client
  sends it like a typed message. Reading aloud follows the events of a turn, which were already there for
  reconnecting ([engineering.md](engineering.md)), so it works for every reply and checks the same ownership.
- **Recognition runs while the customer speaks.** Uploading a finished recording is simpler, but then the wait
  starts when they stop talking.
- **Synthesis starts with the first finished sentence**, not with the finished reply. Citations are not read out.
- **Saying "yes" confirms nothing.** A refund or a new address needs the button. A misheard word must not move
  money, and the text is seen before it is sent.
- **A second provider** (Alibaba Cloud Model Studio), because Claude has no speech. It is behind one class,
  `Speech` in `speech.py`, and off without a key.
- **The customer's order numbers are not sent as hints.** Tried on five spoken sentences: all four order numbers
  were right without them too. So the provider does not get them.

## What can go wrong

| Situation | Answer |
|---|---|
| Nobody spoke, or nothing was understood | "Please try again"; nothing is sent |
| No audio for 10 seconds, or a recording over 60 seconds | the recording ends with a reason |
| The customer hangs up | the provider's connection is closed as well |
| The provider refuses, breaks off or stays silent | an error within 15 seconds with an id for its logs; its own message is only logged. The text reply is not affected |
| Speech breaks off in the middle of a reply | the audio ends; the text is complete |

## Measured

Real services, Haiku 5.5, a synthetic voice (macOS) in a quiet "room", three turns, 2026-12-25:

| From | To | Time |
|---|---|---|
| start of speaking | first words on the screen | about 0.75 s |
| last word | final text | 0.5–0.6 s |
| message sent | first sound of the reply | 2.6–2.9 s (the text was complete after 1.1–1.6 s) |

## Limits

- Tested with synthetic voices only. Accents, noise and bad microphones are not.
- If Redis loses part of a reply's events while it is read aloud, the audio stops early without saying so. A
  source whose name contains a full stop may be read out. The text is right in both cases.
- English only. The voice is one of the few that work in the Singapore region.
- Recordings go to Alibaba Cloud. A real shop would have to tell its customers.
- No page: a browser would need a few lines for the microphone. `scripts/voice.py` shows both directions.

```bash
uv run python scripts/voice.py --say "My order ORD-6001 never arrived." --user cust_006 --play   # macOS
uv run python scripts/voice.py recording.m4a --user cust_006
```

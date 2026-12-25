# Cases that take days: an agent that sleeps and wakes up

A chat turn lasts seconds. Some problems last days: **the carrier says "delivered", the customer has
nothing.** Somebody has to ask the carrier, wait, understand its answer, ask the customer, wait again. This
page describes how the agent follows such a case to the end without a process running all that time.

## The story

```mermaid
sequenceDiagram
    participant C as Customer
    participant A as Chat agent
    participant W as Case worker (Claude decides the next step)
    participant K as Carrier (another process)
    C->>A: "ORD-9004 says delivered, I have nothing"
    A->>W: report_missing_delivery: a row in Postgres
    W->>K: please investigate
    Note over W: asleep, only a row
    K-->>W: webhook: "there is news"
    W->>K: what is it? "Signed for by a J. Lee"
    W-->>C: notification: do you know a J. Lee?
    C->>A: "Nobody of that name works here"
    A->>W: added to the case
    W->>K: they do not know them, please check again
    K-->>W: "Our mistake", liability accepted
    W-->>C: notification: confirm the refund of $31.98
    C->>W: approve: the executor pays once (actions.md)
```

If the carrier refuses, nobody answers for three days, or something stays broken, a human gets a ticket with
everything that happened, and the customer does not have to tell the story again.

## The loop

```
wake up (message or timer) -> claim the case -> fetch what is new -> decide one step -> store the decision
                           -> do it -> store the result, let go, sleep
```

| Part | Where | What it does |
|---|---|---|
| State | `cases`, `case_events` (`db/init/07_cases.sql`) | the only memory between two steps; the events are the timeline |
| Worker | `CaseWorker` in `cases.py` | runs in the API process; any number of instances share the work |
| Start and answers | tool `report_missing_delivery` | opens a case, or adds what the customer says to the open one |
| Bell | `POST /webhooks/carrier` | signed (HMAC); only makes the case due |
| Out | `notifications`, `GET /notifications/stream` | stored first, then pushed over SSE to a page that is open |
| Answer to a refund | `POST /actions/{id}/confirm` | through the executor, like every refund |

**What Claude decides, and what it does not.** Claude reads free text ("signed for by a J. Lee") and picks
one of six steps: ask the customer, write to the carrier, wait, request the refund, hand over, close. When to
wake up, remind and give up is code. So is money: `decide_refund` allows a refund for a delivered package only
if the carrier's *system* says that it accepts liability. A message that claims it is not enough, whatever the
model makes of it.

## What can go wrong

| Problem | Answer |
|---|---|
| The process dies during a step | The decision was stored before it was carried out. After the lease another worker does the same step, with the same key, without asking the model again |
| Two workers take the same case | `FOR UPDATE SKIP LOCKED` and a lease; a worker that was too slow cannot store anything |
| A webhook arrives twice, late or in the wrong order | It carries no content. The worker fetches the real state; each message of the carrier counts once |
| A webhook gets lost | A timer asks the carrier every hour; after a restart all open cases are looked at once |
| News arrives while a step is running | The case is due again right after the step |
| Somebody forges a webhook | Without the secret: 401. With it: we look at the case once more |
| The customer does not answer | One reminder after a day, a human after three |
| The customer has the package after all | The refund they were asked about is withdrawn, and the case remembers why it was closed: a later request for the money goes to a human, although the carrier still accepts liability |
| The customer asks for the refund in the chat meanwhile | The newer question replaces the one in the notification; the case follows it |
| The case goes round in circles | At most 12 steps, then a human |

## How can a server push to a customer?

It cannot open a connection to a browser. The page opens one (`GET /notifications/stream`) and keeps it; the
server writes into it. Without an open page the notification waits in the table and is delivered on the next
visit; the browser sends the last id it saw, so nothing is missed. Email or app push would be further readers
of the same table. They are not built.

## Try it

```bash
docker compose up -d --build --wait
uv run python scripts/chat.py --user cust_009
```

Say "ORD-9004 is marked as delivered but I do not have it", wait 20 seconds for the carrier, and answer the
notification. `/cases` lists the cases, `/cases CASE-1001` shows the timeline. Kill the API in between: the
case goes on when it is back.

Measured once with real processes and Haiku 5.5: the API was killed with SIGKILL while the carrier was
working, both webhook calls were missed, and a new process finished the case: one refund, three model calls in
the case (the first step and the last need none), about $0.002 for the whole story including the chat. A
second run, in which the carrier refuses, ended with a ticket and no refund.

## Limits

- One kind of case. A second one would need its own prompt and steps; the loop would stay.
- The worker looks for due cases every two seconds and an open page asks for notifications every second. With
  many instances or pages, `LISTEN/NOTIFY` or Redis would replace the asking.
- A question asked in the chat expires after 15 minutes. If it replaced the one in the notification and is not
  answered, a human takes over. The same happens if the carrier cannot be reached at the moment of the yes.
- The carrier gets the customer's report as the chat agent wrote it down. Card numbers are removed, names and
  phone numbers are not.
- The carrier is a mock with a fixed script. The wording of its answers was written by us.
- No evaluation of the decisions: a handful of real runs, not a measured success rate.

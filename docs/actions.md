# Making changes safely: the action executor

Looking something up can be repeated. Moving money cannot. This page describes how SupportPilot refunds a
lost package at most once, whatever times out or crashes, and never says more than it knows.

One business flow is built all the way through: **a customer says that a package never arrived, and gets
the money back**. Address changes and support tickets go through the same executor.

## The flow

```mermaid
sequenceDiagram
    participant C as Customer
    participant A as Agent (Claude)
    participant E as Executor + policy
    participant P as Payment provider (MCP over HTTP)
    C->>A: "ORD-6001 never arrived, refund me"
    A->>E: refund_order(ORD-6001)
    E->>P: tracking and payment (read only)
    E->>E: policy: lost? amount? limits?
    E-->>C: Confirm $31.98 to Visa 6011?
    C->>E: approve
    E->>E: check again, commit "executing"
    E->>P: create_refund(key = action id)
    P--xE: no answer
    E-->>C: "sent, the result is being checked"
    E->>P: get_refund(key)
    P-->>E: made
    E-->>C: conversation corrected: refund made
```

| Part | File | What it decides |
|---|---|---|
| Tool registry | `tools.py` | which tools exist, their risk (`read`, `write`, `confirm`) and time limit; anything unregistered is refused |
| Policy | `policy.py` | pure functions: is the package lost, how much is refunded, who may decide |
| Executor | `executor.py` | the state machine, sending, looking up, handing over to a human |
| Handlers | `handlers.py` | what is specific to a refund, an address change, a ticket |
| Remote calls | `remote.py` | time limits, retries for reads only, and whether a failed call may have been received |
| Mock providers | `commerce/` | a payment provider and a carrier with their own books and injectable faults |

The model chooses the tool and the order number. It never supplies an amount or works out a date.

## States

```mermaid
stateDiagram-v2
    [*] --> proposed
    proposed --> denied: not allowed, or a human decides
    proposed --> pending_confirmation
    proposed --> approved: no question needed (ticket)
    pending_confirmation --> approved: customer says yes, checked again
    pending_confirmation --> rejected
    pending_confirmation --> expired
    pending_confirmation --> superseded: newer request
    pending_confirmation --> denied: situation changed
    approved --> executing: committed before anything is sent
    executing --> succeeded
    executing --> failed: a clear no, or never sent
    executing --> unknown: sent, no answer
    unknown --> succeeded: found by reconciliation
    unknown --> failed
```

A trigger in Postgres (`db/init/06_actions.sql`) refuses every other transition, writes the history to
`action_events`, and refuses changes to what the customer agreed to.

## Why a refund cannot be made twice

1. **One key.** The id of the action is the idempotency key for the tool and for the provider. Whoever
   repeats the action repeats the key.
2. **Written down first.** `executing` is committed before the request leaves. After a crash the row says
   that something may have been sent; when its lease runs out, another process looks it up.
3. **Unknown is not failed.** No answer after sending means `unknown`. Only a clear "no", or a connection
   that was never established, is `failed`.
4. **"Not found" is no proof either.** The first request may still be on its way. So the action is sent
   again *with the same key*, instead of being declared failed and requested anew with another one.
5. **One lock per customer** for all decisions, so two confirmations in the same second cannot both pass
   the limits.
6. **A unique index** allows one refund per order that was made or may have been made. It holds even if
   the code above it is wrong.
7. **An answer names its question.** `/confirm` carries the `action_id` of the request it answers. A
   repeated click cannot approve the next question of the same turn, which the customer has not seen. The
   answer is stored by the executor before the graph goes on, and never travels through LangGraph: it keeps
   the value a failed step was resumed with and returns it again, so a "yes" that failed would have beaten
   the "no" that followed.
8. **"Never sent" only counts from whoever holds the lease.** A process that was too slow cannot overrule
   the one that took over and may have sent the request.

A second address change of an order waits until the first is settled, so an old one that is sent again
cannot overwrite a newer one.

## Rules for refunds

| Situation | Decision |
|---|---|
| No movement for 7 days, up to $100, up to $200 per customer in 30 days | ask the customer, then refund |
| Marked as delivered, and the carrier's system says that it accepts liability ([cases.md](cases.md)) | the same |
| Over a limit; marked as delivered otherwise; reported more than 30 days late; already refunded by someone else | ticket for a human |
| Still moving; not charged yet; already refunded; refund in progress | no, with the reason |
| Three refunds in a row without an answer from the provider | pause (circuit breaker), then let one through |
| Provider or carrier not reachable before the question | nothing is done; try again later |

The limits are settings (`REFUND_LIMIT_CENTS`, `REFUND_CUSTOMER_LIMIT_CENTS`). Unknown refunds count
towards them. Everything is checked twice: before the question and after the answer.

## See it happen

```bash
docker compose up -d --build --wait
uv run python scripts/reset_db.py               # deletes the conversations in the dev database
curl -X POST localhost:8100/reset
uv run python scripts/chat.py --user cust_006
```

Say `My mugs from ORD-6001 never arrived`, then `Please refund them`. Before approving, make the provider
lose its answer (in another terminal):

```bash
curl -X POST localhost:8100/faults -d '{"tool": "create_refund", "mode": "hang_after"}'
```

Approve: the assistant says that the result is being checked. Kill the API at any point and start it again:

```bash
docker kill supportpilot-api && docker compose up -d --wait api
```

`/actions` and `/history` in the client show the result, and the provider's books show one refund:

```bash
curl localhost:8100/refunds
```

Other faults: `error_before`, `error_after`, `hang_before`, `late`, `slow`, `decline`.

## Tests

`tests/test_executor.py` covers each rule above, and a random test mixes requests, answers, crashes, faults
and checks from two instances, then compares our records with the provider's books: one refund per order,
no limit exceeded, nothing without a yes, nothing left open. `RANDOM_SEEDS=80` runs more of it.
`tests/test_restart.py` kills the real API process with SIGKILL during a refund. `tests/test_refund_flow.py`
goes through the API: two refunds in one turn, repeated clicks, crashes, and what the history says meanwhile.

## Known limits

* The providers are mocks. A real one has its own rules for how long it remembers a key (often 24 hours),
  which is why an action older than that is never sent again but handed to a human.
* An `unknown` result waits up to five minutes between checks; there is no webhook yet.
* Summaries, daily notes and long-term memory wait up to an hour for an unknown result. If it arrives later,
  the conversation and its summary are corrected, but a daily note or a mem0 memory written meanwhile is not.
  The agent always asks `get_refund_status` before it says anything about a refund.
* Only full refunds, only for lost packages. Everything else is a ticket.

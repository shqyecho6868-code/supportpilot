# The agent team: many problems in one message

Most messages need one agent. Some customers send a list: three packages missing, one item broken, a double
charge, an order that was cancelled. Such a message goes to a team.

```mermaid
flowchart TD
    A["Customer message"] --> B["Injection guard, memory"]
    B --> C{"Jev: many separate problems?"}
    C -->|"no, not sure, or no answer"| D["Single agent"]
    C -->|yes| E["Plan: list of problems, one specialist each"]
    E --> F["Logistics"]
    E --> G["Billing"]
    E --> H["After-sales"]
    F --> I["Lead agent: one answer, requests the changes"]
    G --> I
    H --> I
    I --> J["Confirmation per change, then the executor"]
    J --> K["Check: is every problem on the list dealt with?"]
```

| Part | File |
|---|---|
| Decision and final check by Jev | `llm/jev.py` |
| Plan, specialists, reports | `graph/team.py` |
| Flow, queue of confirmations | `graph/builder.py` |

## Decisions

* **Specialists only read.** They see `refund_order`, but theirs records a proposal. The lead requests the
  change, the policy checks it, the customer confirms it, and the executor makes it ([actions.md](actions.md)).
  Several agents that write at once would get in each other's way.
* **They work at the same time, each in its own context**, on the small model. The lead gets short reports
  instead of every raw lookup.
* **A failure stays local.** If billing cannot be checked, the rest is still answered, and code adds what is
  open. That does not depend on the lead admitting it.
* **Nothing is dropped silently.** Jev checks the reply against the list of problems.
* **Jev is optional.** 3 s per try, one retry, 7 s in all. No key, no answer or a doubt means the single
  agent. It chooses a path, never a permission. Card numbers are removed from what it is sent.
* **Several changes in one step** are asked about one after the other. A no to one does not affect the next.

## Is it worth it? The evidence

`scripts/team_bench.py`, 2026-12-25: eleven made-up complaints, each run twice, Claude Haiku 5.5 everywhere.
The single agent runs its lookups in parallel too and may take 16 steps. Refunds are compared with the
provider's books; each problem is graded by Haiku against a reference.

| Problems in the message | Agent | Settled | Right refunds | Seconds (median) | Cost |
|---|---|---|---|---|---|
| 3 | single | 16/18 | 6/6 | 8.5 | $0.0013 |
| 3 | team | 16/18 | 6/6 | 15.9 | $0.0032 |
| 5 to 6 | single | 26/32 | 6/6 | 9.2 | $0.0017 |
| 5 to 6 | team | 26/32 | 6/6 | 17.5 | $0.0037 |
| **10 to 11** | single | 35/42 | 4/4 | 16.3 | $0.0038 |
| **10 to 11** | team | **38/42** | 4/4 | 26.2 | $0.0061 |

* Up to six problems the team is no better, takes twice as long and costs more than twice as much.
* Around ten it settles slightly more (90% against 83%), and its extra time and cost shrink from about 2x to
  1.6x. Three problems more out of 42 is a hint, not proof: the grader varies by as much.
* So the threshold is "eight or more problems", not "complex". Jev separates that cleanly: 1.0 for both
  long complaints, at most 0.14 for the 129 golden messages and the nine shorter complaints.
* **Different models save a little.** One long complaint with Sonnet: alone $0.055, as lead with Haiku
  specialists $0.043, the same 9 of 10 settled. One run only.
* **The team was never faster.** One agent that asks for ten lookups at once is hard to beat. The team adds a
  plan and a hand-over. It would gain where each problem needs many dependent steps or a lot of reading.

An earlier version was worse: the lead looked everything up again. It is now told to use the reports.

## Try it

`cust_009` is an office with eleven orders. With `TYPESAFE_API_KEY` set and the providers running, send in
`scripts/chat.py --user cust_009` the message of case `c10-b` in `evals/complaints.jsonl`.

## Known limits

* The complaints are made up by the author of the system, and there are only two long ones.
* A specialist that fails is not tried again within the turn.
* While a second change waits for the customer's answer, the reply of the turn, and with it the news that the
  first one was made, is still to come. `GET /actions` shows it at once.
* The team keeps no state between turns: a follow-up question goes to the single agent, which sees the
  answer in the conversation.

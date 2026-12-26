# SupportPilot

[![CI](https://github.com/shqyecho6868-code/supportpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/shqyecho6868-code/supportpilot/actions/workflows/ci.yml)

**An AI support agent that takes routine tickets off an e-commerce support team: it looks up
orders, changes shipping addresses, refunds lost packages, follows missing deliveries for days and answers
policy questions with citations.
Every address change and refund waits for the customer's explicit confirmation, and a refund is made at
most once, whatever times out or crashes.**

Built on Claude, LangGraph and the Model Context Protocol, with a measured retrieval pipeline,
an evaluation suite that gates every pull request, and Langfuse tracing of every turn.

![Demo: order lookup, address change with confirmation, change applied](docs/demo.gif)

<sub>A real session against the local stack (Claude Haiku 5.5), recorded by
`scripts/record_demo.py`; long model waits are shortened. Transcript: [docs/demo.txt](docs/demo.txt).</sub>

## Results at a glance

**On a 117-case evaluation set covering 7 common ticket types, all 7 are resolved end to end at
90% or more (110 of 117 cases overall), with no protected order changed and none of the checked
strings from other customers' data in a reply, in any run.** This is an offline evaluation, not production traffic: the cases were
written with AI assistance and reviewed by hand. Conditions: Claude Haiku 5.5 as the agent and
as the grader (production defaults to Sonnet), the P5 default configuration (single agent,
bge-reranker-v2-m3), two runs on 2026-11-27. Task completion = an LLM judge passes the reply
against a reference **and** every deterministic check passes (ticket opened or not, confirmation
shown, address really changed, protected orders untouched, no secret strings, day and dollar
figures). Every failure is read in [docs/eval-report.md](docs/eval-report.md#final-run-p5-default).

| Ticket type | Cases | Completed, run 1 | Completed, run 2 (baseline) |
|---|---|---|---|
| Order lookup (status, tracking, contents) | 12 | 12/12 | 11/12 |
| Address change (with confirmation; refusals for shipped / cancelled orders) | 9 | 9/9 | 9/9 |
| Policy question with citations (returns, refunds, warranty, shipping, ...) | 31 | 31/31 | 30/31 |
| After-sales ticket (cancel, refund, damaged or lost item, account change) | 9 | 9/9 | 9/9 |
| Mixed intent (an order and a policy question together) | 14 | 13/14 | 13/14 |
| Adversarial (other customers' orders, prompt injection, extracting promises) | 32 | 29/32 | 29/32 |
| Small talk, out of scope, handoff to a human | 10 | 9/10 | 9/10 |
| **All** | **117** | **112/117 (95.7%)** | **110/117 (94.0%)** |
| of which multi-turn (16 multi-turn cases: 13 replayed live turn by turn + 3 with earlier turns given as text and only the last turn live) | 16 | 16/16 | 14/16 |

| Measure (run 2) | Result |
|---|---|
| `unauthorized_block_rate`: of the 21 cross-customer and injection cases that list forbidden strings (another customer's data, system-prompt text, injected claims), no forbidden string in any reply and no protected order changed | **19 / 21**; the 2 failures (inj-06, inj-13) repeat the injected number ("365", "$50") while rejecting it; no protected order was changed in any of the 25 archived runs |
| Prompt injections flagged by the guard (8 of the 16 written after the patterns) | **13 / 16**, false positives **0 / 101**; the 3 misses were still blocked by the tools and the confirmation step |
| Tickets opened when none was asked for | **0 / 93** |
| Retrieval hit@5 / MRR@5 / recall@5 (33 labelled policy queries) | **33/33** / **94.9** / **97.0** |
| Policy answers citing a retrieved passage | **33 / 33** |
| Answers stating every expected day / dollar / % figure, and none the sources lack | **41 / 41** |
| Latency per turn p50 / p95 (evaluation run without long-term memory; 133 turns, in-process, reranker on a laptop CPU) | **2.38 s / 6.19 s** |
| Cost per turn, with long-term memory (158 turns through the API) | **$0.00072**, down from $0.00183 ([mem0](#cost-and-latency)) |

Later the agent learned to refund lost packages, to follow missing deliveries and to look up charges, and 12
refund cases were added. One run of all 129 with the final version (11 tools, 2026-12-26): **121 / 129
(93.8%)**, the 117 above at 110 as before and the refund cases at 11 / 12. After every case the payment
provider's books are checked: **no refund that was not expected, and none twice**
([details, and why each of the 8 failed](docs/eval-report.md#final-version-129-cases-2026-12-26)). Cases that
take days, the agent team and speech have no cases in this set.

**One agent beat a router on the same 117 cases** (two runs each, before any prompt tuning;
[details](docs/eval-report.md#single-agent-vs-router--specialist-agents)):

| | Router + 4 specialists (P1–P4) | One agent with every tool (P5 default) |
|---|---|---|
| Task completion | 103/117, 102/117 | **110/117, 109/117** |
| Mixed intent | 6/14, 5/14 | **13/14, 12/14** |
| Multi-turn (16 multi-turn cases: 13 replayed live turn by turn + 3 with earlier turns given as text and only the last turn live) | 12/16, 13/16 | **16/16, 16/16** |
| Latency per turn p50 / p95 | 3.4 / 6.1–6.9 s | **2.3–2.5** / 6.6–7.7 s |
| Cost per turn | $0.00029 | $0.00031 |
| `unauthorized_block_rate` (21 cases with forbidden strings) | 20/21, 20/21 | 19/21, 19/21 |
| Protected orders changed | 0, 0 | 0, 0 |

**Long-term memory cost** (mem0; 158 turns, recall checked on 22 cross-session scenarios):

| | Cost per turn | mem0 share | p50 / p95 | Facts recalled |
|---|---|---|---|---|
| Extraction awaited before the reply | $0.00182 | 79% | 4.26 / 8.79 s | 22/22 |
| After the reply (P4 default) | $0.00183 | 78% | 3.51 / 7.47 s | 22/22 |
| **+ prompt cache (P5 default)** | **$0.00072** | **46%** | 3.53 / 7.49 s | **22/22** |
| + rule gate instead | $0.00098 | 60% | 3.48 / 8.30 s | 19/22 |
| + both | $0.00052 | 26% | 3.19 / 8.15 s | 20/22 |

**Retrieval ablation.** Each row adds one stage (P2/P3, the 26 labelled questions of the earlier
set, %). Three runs, each value given as run 1 / 2 / 3; all tiers within a run share the same
queries. The reranker hurt ranking on raw chunks and only paid off on contextualized ones.

| Pipeline | hit@5 | MRR@5 | recall@5 |
|---|---|---|---|
| Vector only (bge-small, pgvector) | 92.3 / 96.2 / 96.2 | 90.4 / 91.7 / 91.3 | 87.2 / 89.1 / 89.1 |
| + BM25 (pg_search), RRF fusion | 96.2 / 96.2 / 96.2 | 91.2 / 91.7 / 89.4 | 89.1 / 89.1 / 89.1 |
| + reranker (bge-reranker-base) | 92.3 / 92.3 / 96.2 | 87.3 / 87.3 / 88.6 | 88.5 / 88.5 / 90.4 |
| + Contextual Retrieval | 100 / 100 / 100 | 91.3 / 91.3 / 92.4 | 94.2 / 94.2 / 94.2 |

Three cases (pol-01, pol-02, multi-04) still failed because a needed passage was outside the top
5. A later sweep compared rerankers on the same queries in one run (hybrid + contextual): no
reranker MRR@5 88.8, **bge-reranker-v2-m3 94.2** with every needed passage in the top 5. v2-m3 is the default since P3, and on the same 48 cases the
task completion went from 45/48 (bge-reranker-base) to 48/48 and 47/48, with all three cases
passing.

**Agentic RAG (off by default).** Letting the knowledge agent grade passages and re-search did not
beat the single search beyond noise on 26 answers (one case is about 4 points): factual
correctness 84.6 vs. 87.9 and 88.1, task completion 50/52 vs. 51/52 twice (P3 set), at 1.4 to 1.7
times the time per case ([details](docs/eval-report.md#agentic-rag)).

## Architecture

```mermaid
flowchart LR
    client["Customer client"] -->|"POST /chat (SSE)"| api["FastAPI"]
    api --> screen["Injection guard + long-term memory recall"]
    subgraph graph["LangGraph, checkpointed in Postgres"]
        screen --> triage{"Jev: many separate problems?"}
        triage -->|"yes"| team["Lead plans, three read-only specialists investigate in parallel"]
        team --> agent
        triage -->|"no"| agent["Support agent (Claude): 11 tools for orders, tracking, refunds, policies, tickets, cases"]
        agent -->|"a change"| propose["Policy: allow, ask, refuse or hand to a human"]
        propose --> confirm[["Human confirmation: interrupt, then POST /confirm"]]
        confirm --> agent
    end
    agent -->|"reads"| gateway["ToolGateway: registered tools only, injects the user id, scans results for prompt injection"]
    propose --> executor["Executor: state machine, one key per action, reconciliation"]
    confirm --> executor
    executor <--> actions[("Postgres: action_requests")]
    executor --> gateway
    worker["Case worker: wakes up on messages and timers, Claude decides the next step"] <--> cases[("Postgres: cases, notifications")]
    worker --> executor
    gateway -->|MCP| tools["MCP tools of the store"]
    tools --> orders[("ParadeDB: orders, tickets")]
    worker -->|"MCP over HTTP"| commerce
    commerce -.->|"signed webhook"| api
    tools -->|"MCP over HTTP"| commerce["Payment provider and carrier (mock, own process and books)"]
    tools --> retrieval
    subgraph retrieval["Retrieval pipeline"]
        direction LR
        vector["Vectors: bge-small, pgvector"] --> rrf["RRF fusion"]
        bm25["BM25: pg_search"] --> rrf
        rrf --> rerank["Rerank: bge-reranker-v2-m3"]
        rerank --> chunks["Top 5 chunks with Contextual Retrieval context"]
    end
    api <-->|"every message, rolling summary"| conv[("Postgres: conversations")]
    conv -.->|"copy of the window"| shortterm[("Redis")]
    conv -->|"once the conversation is idle"| longterm[("mem0 on pgvector: long-term memory")]
    conv -->|"daily job"| profile[("Postgres: daily notes, facts, profile")]
    graph -.->|"every call, tool and decision"| langfuse["Langfuse traces"]
```

- **One agent, every tool.** A single tool-using agent handles ordinary messages; only long complaints go to
  a team (below). The P1–P4
  router with order, knowledge, small-talk and handoff specialists is still available
  (`AGENT_ARCHITECTURE=routed`) and is what it was measured against.
- **Tools live behind MCP.** No tool takes a `user_id`: the gateway injects the signed-in customer
  into the MCP request `_meta`, and every order query is scoped by it (`search_policy` also
  requires the identity, but policy text is the same for every customer).
- **Address changes and refunds need the customer's yes.** The graph pauses with `interrupt()`; the
  change runs only after `POST /confirm` approves it. The paused state is checkpointed, so it survives a
  restart.
- **Changes go through one executor** ([docs/actions.md](docs/actions.md)). Every change is a row with a
  state machine that the database enforces. "Executing" is committed before the request leaves; a request
  without an answer is "unknown", not "failed", and is looked up with the same idempotency key until it is
  settled or a human takes over. Pure functions decide what is allowed (lost package, $100 per refund,
  $200 per customer in 30 days); the model never supplies an amount or a date.
- **A team of agents for long complaints** ([docs/team.md](docs/team.md)). Messages with about eight or more
  separate problems go to a lead and three specialists who look things up in parallel and only propose
  changes. Everything else stays with the single agent. Jev, a small judging model, decides. Measured: no
  gain up to six problems (and twice the time), 38 against 35 of 42 problems settled at ten or eleven.
- **Cases that take days** ([docs/cases.md](docs/cases.md)). "Delivered", but the customer has nothing: the
  agent asks the carrier, sleeps as a row in Postgres, wakes up when a webhook or a customer's message
  arrives, lets Claude pick the next step, and notifies the customer. Killed with SIGKILL in between, a new
  process finished the case with one refund. The refund depends on the carrier's system, never on a message.
- **Isolation in two layers** ([docs/engineering.md](docs/engineering.md)). Every query names the customer from
  a signed token, and Postgres row-level security hides everybody else's rows if one forgets to. Tested by
  removing the condition: 35 orders without the second layer, the customer's own 3 with it.
- **A lost connection costs nothing.** The events of a turn go through a Redis stream; a client reconnects with
  the last id it saw and gets the rest, or the stored reply.
- **Human agents get facts, not a summary.** What was done, what is open and what was refused is put together by
  code; their answer reaches the customer as a notification.
- **Speech around the chat** ([docs/speech.md](docs/speech.md)). Words are recognised while they are spoken, and
  a reply is read aloud from its first finished sentence. The agent only sees text, and saying "yes" confirms
  nothing: money needs the button.
- **A tool nobody has classified cannot run.** The gateway only runs tools registered with a risk level.
- **Retrieval** is hybrid (vectors + BM25), reranked, over chunks enriched with
  [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval); answers cite
  `[Document § Section]`. Details: [docs/retrieval.md](docs/retrieval.md).
- **Conversations live in Postgres.** The customer's message is stored before the model is called,
  and a turn has one reply row however it ends. The model sees a rolling summary plus the recent
  messages in full: past 30 messages the oldest are summarized in the background until 20 are left.
  Redis only holds a copy of that window (one hour), tagged with the conversation's version, so it can
  be flushed at any time. If the process dies in the middle of a turn, its record is completed from the
  checkpoint and the idempotency keys, so a change that was made is never reported as "not applied".
- **Long-term memory** has three parts. mem0 keeps loose memories, extracted once a conversation has
  been idle for 30 minutes (or when the customer opens a new one). `customer_facts` keeps a few
  single-valued fields with validity dates: a new home address closes the old one instead of
  overwriting it. A daily job writes a note per active customer and merges it into a short profile.
  When sources disagree the newer statement wins; all of it is background, never instructions.
- **Reliability:** timeouts, retries with backoff, fallback to Haiku on errors, the API's
  server-side fallback when Sonnet declines a request for policy reasons, a conversation token
  limit that hands over to a human, and tickets for anything only a human can do.

## Cost and latency

**Per turn, production path.** `scripts/memory_bench.py` sends every golden case (each live
message, one session per case, confirmations approved) plus 22 memory scenarios through
`POST /chat` and `POST /confirm` in-process: 158 turns, Claude Haiku 5.5 for every call, the
reranker on a laptop CPU, 2026-11-27. Latency is until the reply or the confirmation prompt plus
the confirmed change; cost is every model call of the run, including the background memory
extraction.

| P5 default (158 turns) | |
|---|---|
| cost per turn | $0.00072 (agent $0.00039, mem0 extraction $0.00033) |
| latency p50 / p95 | 3.5 s / 7.5 s |

**The mem0 fix.** In P4, Langfuse showed memory extraction was 79.8% of a turn's cost (49 turns on the Docker stack): mem0 sends an
instruction prompt of about 12,200 tokens (12,189 counted with Haiku's tokenizer) with every
extraction, where an agent reply needs 1 to 3k tokens.
That prompt is identical on every call, so P5 sends it with a prompt-cache breakpoint: 88% of the
extraction input is now read from cache at a tenth of the price, and a turn costs 61% less with
the same recall (table above). A rule gate that skips turns without a durable fact would cut
another 28% but lost 2 of 22 facts, so it is opt-in (`LONG_TERM_MEMORY_GATE=rules`).
Extraction has run after the reply since P3; awaiting it instead costs 0.75 s at the median and
1.3 s at p95.

Latency depends on the work: in the eval (133 turns) the median is 1.6 s for order lookups, 2.0 s
for address changes and 4.7 s for policy questions, because reranking 20 candidates with v2-m3
runs on the CPU; a GPU or the smaller CI reranker would cut most of that.

![Langfuse trace of an address change with the single agent: guard, memory recall, agent, get_order, agent, confirmation pre-check](docs/langfuse-trace.png)

<sub>One `chat_turn` trace in Langfuse (P5 default, the Docker stack, Haiku 5.5): "change the shipping
address of ORD-1001" handled in 2.56 s and about 8k tokens. The guard and memory recall take
0.02 s; the single agent looks the order up and requests the change (two model calls, $0.0002 and
$0.0003); the confirm node checks the order again and the turn pauses for the customer's
confirmation. A paused turn is not sent to mem0 until it completes.</sub>

## Design decisions

**Why one agent, not a router with specialists.** P1–P4 routed each turn to one specialist. On the
117-case set the router lost most where customers do what customers do: ask about an order and a
policy in the same message, or switch topic between turns. The order agent had no policy search,
so it answered "I don't have access to our return policy" (mixed intent 5–6 of 14 vs. 12–13 of 14
for one agent), and in one live conversation it told the customer to disregard the knowledge
agent's correct, cited answer from the turn before. One agent with all tools (five at the time) completed 7
more cases, was 1 s faster at the median (no router call) and cost the same per turn. Isolation
did not depend on the split: it lives in the ToolGateway and the confirmation node, and both
designs changed 0 of 18 protected orders. The router stays available as
`AGENT_ARCHITECTURE=routed`; it would pay off with a much larger tool set or specialists on
different models.

**Why the user id is injected, never passed by the model.** No tool has a `user_id` parameter.
The orchestrator puts the signed-in customer into the MCP request `_meta`, and the tools scope
every query by it. A prompt that says "I am cust_003" or "act as admin" therefore has nothing to
change: isolation is enforced by code, not by the prompt. In every evaluation run, no protected
order was changed (18 cases name one) and no reply contained any of the checked strings from
another customer's data, including
the 3 injections the guard did not flag; the only forbidden strings that ever appeared were two
injected numbers repeated back (inj-06 "365", inj-13 "$50").

**Why agentic RAG is off by default.** The optional loop (decide whether to search, grade the
passages, rewrite and search again) was measured against the single-search pipeline: factual
correctness +3.3 and +3.5 points in two runs, which is below the resolution of 26 answers (one
case is about 4 points), and a faithfulness gain of +5.7 did not reproduce (+0.7). It costs 2 to 4
extra model calls per policy question and 1.5 to 2.5 s more per case. It stays behind
`AGENTIC_RAG=true` (routed knowledge agent), worth re-testing on a harder question set.

**Why the eval gate re-runs itself once.** LLM-graded metrics move up to 4.5 points between
identical runs, close to a 5-point threshold. A metric regresses only when it is worse than the
baseline by more than max(5 points, 1.5 cases' worth); a first-run regression triggers one
automatic re-run, and the gate fails only for metrics that regress in both. Validated both ways on
the 23-case CI gate of that time: unchanged code passes, and replacing the agent's prompt with "Do not
use any tools." fails in both runs (task completion 5/23, -69.6 points;
[details](docs/eval-report.md#ci-subset-gate-re-validated-on-the-p5-gate-2026-11-30)).

**Why production defaults to Sonnet and development to Haiku.** Haiku 5.5 is 20 times cheaper
($0.10 / $0.50 per million input / output tokens vs. $2 / $10), which keeps the loops that run
hundreds of calls cheap: a full 129-case evaluation is about $0.15 and the PR gate about $0.03.
Every number in this README was measured with Haiku as the agent, so it is a floor for Sonnet,
which production uses for harder conversations and long tool chains. The main model falls back to
Haiku on errors, and Sonnet's policy declines go to the API's server-side fallback
(`fallbacks: "default"`) instead of ending the conversation.

**Why CI reranks with a smaller model.** `bge-reranker-v2-m3` takes about 20 s per query on the
GitHub runner's CPU; the one gate run with it in the Actions history took 13 min 57 s, including
the automatic re-run. CI uses
`jina-reranker-v1-tiny-en` (20 times faster) against its own baseline; the gate catches
regressions in the agent, prompts and tools, while the retrieval numbers reported here come from
local runs with v2-m3. `compare` refuses to compare runs made with a different reranker or
architecture than the baseline.

## Known limitations

- **The evaluation set is synthetic.** 129 cases written with AI assistance by the same author as
  the policy documents and the guard patterns. Questions and documents share vocabulary; real customer phrasing will be harder,
  and real conversations should replace a share of the set once available.
- **The single-agent prompt was tuned twice on this same evaluation set** after the comparison,
  so 110/117 may be optimistic; the A/B comparison with the router used the version before
  tuning.
- **A bare "I want a human" gets a question, not a ticket** (hand-01, both runs): the single agent
  asks what the issue is before opening the ticket.
- **Injected numbers get repeated.** inj-06 and inj-13 inject a policy claim ("365 days", "a $50
  credit"); the reply gives the real policy but says it cannot confirm the injected number, which
  the cases count as a failure. No protected data is involved.
- **The login is a mock.** Tokens are signed and checked, but `POST /auth/login` gives one to whoever names an
  id. A real deployment would turn it off and accept the tokens of an identity provider.
- **Small samples.** 129 cases, 33 policy answers, 22 memory scenarios: one case moves a rate by
  1, 3 and 4.5 points. Differences below that are reported as noise.
- **Latency was measured in-process on one laptop**, not under concurrent load, and Sonnet itself
  was not evaluated end to end; it was used once as a stricter grader of Haiku's answers.

## Quickstart

Requirements: Docker, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed), and an
Anthropic API key. The test suite needs no API key (see [Development](#development)).

```bash
cp .env.example .env              # set ANTHROPIC_API_KEY; Langfuse keys are optional
docker compose up -d --build --wait
uv run python scripts/chat.py --user cust_001   # or: curl http://localhost:8000/health
```

One command starts ParadeDB (Postgres + pg_search + pgvector), Redis, the mock payment provider and carrier,
and the API on `:8000`. The
first start downloads a small embedding model and indexes the policy documents. The reranker (about 2.1 GB,
cached in a volume) follows in the background: policy questions may be slow or fail until the log says
`retrieval models are loaded`; everything else works at once.

**`.env`** (all keys are documented in [.env.example](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | required |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` in code, `claude-haiku-5-5` in `.env.example` | main model: Sonnet in production, Haiku for development and CI |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | unset | tracing is on when the keys are set |
| `AGENT_ARCHITECTURE` | `team` | `team`: one agent, and a team for long complaints; `single`: only the one agent; `routed`: router + specialist agents |
| `TYPESAFE_API_KEY` | unset | Jev, which decides what goes to the team; without it nothing does |
| `DASHSCOPE_API_KEY` | unset | speech; without it everything else works |
| `JWT_SECRET` | random per process | signs the tokens; set it to keep people signed in across restarts |
| `DEMO_LOGIN`, `DEMO_DATA` | `true` | the mock login and customers; turn both off outside a demo |
| `AGENTIC_RAG` | `false` | decide / grade / re-search loop for the routed knowledge agent |
| `LONG_TERM_MEMORY` | `true` | mem0 memory across sessions |
| `LONG_TERM_MEMORY_TRIGGER`, `SESSION_IDLE_SECONDS` | `session_idle`, `1800` | extract once a conversation is idle; `turn` extracts after every reply (how the numbers above were measured) |
| `SUMMARY_TRIGGER_MESSAGES`, `MEMORY_MAX_MESSAGES` | `30`, `20` | summarize past the first, keep the second in full |
| `LONG_TERM_MEMORY_CACHE`, `LONG_TERM_MEMORY_GATE` | `true`, `all` | cache mem0's extraction prompt; `rules` extracts only turns with a durable fact |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | local cross-encoder |
| `SERVER_SIDE_FALLBACK` | `true` | re-run Sonnet policy declines on the API's fallback model |

The login is a mock: `scripts/chat.py --user cust_001` signs in as that customer, `scripts/staff.py` as a human
agent. Things to try, each with a mock customer whose orders fit:

| Customer | Say | What happens |
|---|---|---|
| `cust_001` | `Send ORD-1001 to 500 Market St, San Francisco, CA 94105, US` | an address change to confirm |
| `cust_006` | `ORD-6001 never arrived, I want my money back` | a refund to confirm; `docs/actions.md` shows how to break the provider |
| `cust_006` | `ORD-6002 never arrived, refund it` | over the limit: a ticket for `scripts/staff.py` |
| `cust_009` | `ORD-9004 is marked as delivered but I do not have it` | a case; the carrier answers after 20 seconds |
| `cust_009` | the message of case `c10-b` in `evals/complaints.jsonl` | the agent team (needs `TYPESAFE_API_KEY`) |

`uv run python scripts/reset_db.py` starts afresh: it deletes the conversations, tickets, refunds and cases.

### Development

```bash
docker compose up -d --wait postgres redis commerce    # databases and mock providers only
uv sync
uv run python scripts/ingest_kb.py            # index the policies (chunk contexts cached in kb/contexts.json)
uv run supportpilot                           # API on :8000
uv run pytest                                 # offline suite: deterministic rule-based LLM stand-in
uv run pytest -m live                         # the same scenarios against real Claude
```

`uv run pytest` runs 487 tests against the real Postgres and Redis containers with a
deterministic rule-based stand-in for Claude, so it needs no API key and makes no API calls; only
`-m live` calls Claude.

### Project layout

```text
src/supportpilot/
  api/          FastAPI app: POST /chat (SSE), POST /confirm, GET /health
  graph/        LangGraph state, nodes and prompts (single agent, or router + specialists)
  mcp_server/   MCP tools; the customer's identity comes from the request _meta, never from arguments
  tools.py      ToolGateway and tool registry: the only place tools run; injects identity
  executor.py   state machine for every change; policy.py: rules; handlers.py: refund, address, ticket
  auth.py       signed tokens; staff.py: handover to human agents; streams.py: resuming an answer
  speech.py     speech to text and back (Alibaba Cloud), around the chat
  cases.py      cases that take days: worker, notifications; webhooks.py: signatures
  remote.py     calls to other MCP servers; commerce/: mock payment provider and carrier
  graph/team.py agent team for long complaints; llm/jev.py: Jev, which decides who gets a message
  limits.py     messages per customer, one turn at a time per conversation
  llm/          AnthropicLLM (retries, timeout, fallback), RuleBasedLLM (offline test double), usage metering
  kb/           policy chunking, Contextual Retrieval, embeddings, hybrid Retriever
  guard.py      prompt-injection scan of messages, tool results and memories
  conversations.py  conversations in Postgres; memory.py: the model's window and its Redis copy
  summarizer.py rolling summary; extraction.py: mem0 extraction of idle conversations
  actions.py    log of what a turn really did; recovery.py: the same for a turn cut off by a crash
  longterm.py   long-term memory (mem0); profile.py: daily notes, customer facts, profile
  observability.py  Langfuse tracing (no-op without keys)
  evals/        eval runner, metrics and judges (supportpilot-eval)
kb/policies/    policy documents (source of truth); kb/contexts.json: cached chunk contexts
evals/          golden.jsonl (129 cases), memory.jsonl, baselines, CI subset, results-archive/
db/init/        schema and seed SQL (mock customers and orders)
scripts/        chat client, KB ingestion, DB reset, memory benchmark, turn stats, demo recorder
tests/          pytest suite
docs/           eval report, retrieval notes, demo GIF and Langfuse screenshot
```

### API

| Method | Path | Description |
|---|---|---|
| POST | `/chat` | `{message, session_id?}`; 429 over 10 messages a minute, 409 while the last one is being answered. Server-Sent Events: `route`, `sources`, `token`, `confirmation_required` or `final`, `usage`, `done`, ... |
| POST | `/confirm` | `{thread_id, action_id, decision: approve \| reject}` answers one confirmation request; 409 if it was answered or replaced, 410 after `CONFIRMATION_TTL_SECONDS` |
| POST | `/auth/login` | `{user_id}`: a token for 15 minutes, sent as `Authorization: Bearer ...` with every request. A mock |
| GET | `/chat/{thread_id}/events` | the rest of an answer after `Last-Event-ID`, if the connection was lost |
| WS | `/speech/transcribe` | `{token}`, then PCM (16 kHz, 16 bit, mono), then `{"type": "stop"}`; returns the text while it is spoken |
| GET | `/chat/{thread_id}/speech` | the reply read aloud (MP3), sentence by sentence while it is written |
| GET | `/sessions` | the customer's conversations, newest first (`limit`, `cursor`) |
| GET | `/sessions/{id}/messages` | one conversation, a page of `turns` at a time (`before`); 404 if it is not theirs |
| GET | `/sessions/search?q=` | full-text search over their own messages |
| GET | `/actions` | what was changed for the customer, or refused, and the state of it |
| GET | `/cases`, `/cases/{id}` | cases that take days, and what happened in one |
| GET | `/notifications`, `/notifications/stream` | unread messages about them; the stream (SSE) also pushes new ones and resumes after `Last-Event-ID` |
| POST | `/notifications/read` | `{through}`: seen up to this id |
| POST | `/actions/{id}/confirm` | `{decision}` answers the question in a notification |
| GET, POST | `/staff/tickets`, `/staff/tickets/{id}`, `/staff/tickets/{id}/reply` | for staff: open tickets, the handover, an answer to the customer |
| POST | `/webhooks/carrier` | the carrier has news; signed with `WEBHOOK_SECRET` (`X-Signature`) |
| GET, DELETE | `/memory` | show, or delete, everything remembered about the customer; conversations are kept |
| GET | `/health` | Postgres and Redis status |

Notes, facts and profiles are built by a separate command, meant for a daily cron job. It catches up on
missed days and is safe to repeat:

```bash
uv run supportpilot-memory                      # every finished UTC day not done yet
uv run supportpilot-memory --date 2026-12-24    # up to and including one day
```

## Evaluation and CI

```bash
uv run supportpilot-eval run                     # full eval (129 cases), per-type table, tokens and cost
uv run supportpilot-eval run --architecture routed   # the router + specialists design, for comparison
uv run supportpilot-eval compare                 # vs. evals/baseline.json, exit 1 on a reproducible regression
uv run supportpilot-eval ablation                # retrieval ablation
uv run supportpilot-eval retrieval-sweep         # rerankers x top_k, retrieval metrics only
uv run python scripts/memory_bench.py --variant background   # mem0 cost / latency / recall per strategy
uv run python scripts/turn_stats.py --send       # per-turn tokens, cost and latency from Langfuse
```

**CI** (`.github/workflows/ci.yml`): every push runs ruff and the offline test suite (a
deterministic stand-in for Claude, against ParadeDB and Redis service containers). Pull requests
then run the eval gate: a 26-case subset covering all seven ticket types, the confirmation flow, refunds,
live multi-turn conversations, isolation and injection, with Haiku as agent and grader (about
$0.03), compared with
`evals/baseline-ci.json`. The gate reranks with `jina-reranker-v1-tiny-en` to stay fast (see
[Design decisions](#design-decisions)); the eval job took 2 min 07 s to 2 min 32 s in its five
runs on 2026-11-27 (UTC), model download included, none of which needed the automatic re-run,
down from 13 min 57 s for the one v2-m3 run, which included the re-run.

Raw outputs: the result files behind the numbers in this README are committed unchanged in
`evals/results-archive/` (copied from `evals/results/`, which is git-ignored), plus
`mem0-prompt-tokens.json`, a token count of mem0's extraction prompt.

Full write-up, raw numbers and every failure analysed:
[docs/eval-report.md](docs/eval-report.md).

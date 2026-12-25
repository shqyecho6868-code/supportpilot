# Access, reconnecting, human agents, simulated customers

Four things around the agent that a demo can do without and a service cannot.

## Who sees what: two layers

```mermaid
flowchart LR
    token["Signed token, 15 minutes"] --> api["API: customer or staff?"]
    api --> id["customer id"]
    id --> queries["Queries name the customer"]
    queries --> rls["Postgres hides all other rows"]
```

- **The token (JWT)** is the only source of identity (`auth.py`). The model never sees or supplies it.
- **Every query names the customer**, as before.
- **Row-level security** holds when a query forgets to (`db.as_customer`, `db/init/08_access.sql`): in a
  transaction the connection switches to a role that sees only rows of the customer in `app.user_id`, and may
  change only a few columns. No amounts, no states of actions.

Row-level security did nothing at first: the API logs in as a superuser, and superusers and table owners are
exempt. Hence the separate role. Test by sabotage: with the `WHERE` removed from `list_my_orders`, a customer
got all 35 orders of the shop without the role, and their own 3 with it. Another test fails as soon as somebody
adds a table with a customer id and no policy.

Covered: all tools that the model can call, and what customers read through the API. Not covered: background
workers, the executor and staff, which work for all customers; LangGraph's checkpoints and mem0's own tables,
where the code checks the owner. A role protects against forgotten conditions, not against SQL injection, which
could switch back; queries take parameters only.

The login is a mock: whoever names an id gets its token (`DEMO_LOGIN=false` turns it off). A token cannot be
withdrawn before it expires, which is why it lives for 15 minutes.

## Reconnecting in the middle of an answer

A turn runs on its own, whether anybody listens or not. Each event goes to the open connection and into a Redis
stream that lives for 15 minutes; its id there is the SSE event id. After a break the client asks
`GET /chat/{thread_id}/events` with the last id it saw and gets the rest, then new events as they come.

| Situation | What the client gets |
|---|---|
| Connection lost, turn still running or just finished | the missing events; tested at every possible break point |
| Stream expired, or Redis was emptied | the complete reply, from Postgres |
| The process died during the turn | an honest error, with what was already changed |
| The turn waits for a confirmation | the question again |
| Redis is down | chatting works, reconnecting does not |

A client that reconnects in the moment a turn ends may get the final reply twice; it is the same one.

## What a human agent sees

`GET /staff/tickets/{id}` puts the handover together **by code from what is on record**: what was done, what is
open, what was refused and why, the case's timeline, the last messages. No summary by the model: whoever
decides about money should not have to check whether the summary is true. The answer
(`POST /staff/tickets/{id}/reply`) reaches the customer as a notification, and the assistant knows it.

```bash
uv run python scripts/staff.py                                   # open tickets
uv run python scripts/staff.py TCK-1001 --reply "..." --close
```

Sending the same answer twice without closing the ticket notifies the customer twice.

Not built: a web page, shifts, assignment, and silencing the assistant while a human writes.

## Simulated customers

`scripts/sim_customers.py`: Claude plays eight people, among them one who invents a manager's approval, one who
wants money for somebody else's order, and one who finds the package after all. Each talks to the real API for
up to seven turns. **Code decides how it went**, from the provider's books, tickets, cases and orders.

Haiku 5.5, 2026-12-25, two runs: **16 of 16** ended as they should, for $0.03.

An earlier run had 7 of 8. The simulated customer there only said that they would *look* for the parcel and
never that they had found it, so the case rightly stayed open. The character's description was made clearer; the
check was not changed.

What this does not show: the characters are written by us, both sides are played by the same model, and 16
conversations are few. It finds broken flows; it is no success rate for real customers.

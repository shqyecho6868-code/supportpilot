"""Interactive terminal client for the SupportPilot API.

    uv run python scripts/chat.py --user cust_001

Streams replies token by token. When the agent asks for confirmation you can
approve, reject, or skip (leave it pending, e.g. to restart the server and
confirm later with `/confirm <thread_id> <action_id> approve`).

Earlier conversations: `/sessions` lists them, `/history [session_id]` prints one, `/search <words>`
searches them, `/open <session_id>` continues one. `/memory` shows what is remembered about you,
`/actions` what was changed for you and what became of it.

Notifications about cases that take days are pushed while the client runs. `/cases [case_id]` lists the
cases or shows what happened in one; `/answer <action_id> approve|reject` answers the question in a
notification.
"""

import argparse
import json
import threading
import time
import uuid

import httpx


def stream_chat(client: httpx.Client, user: str, session: str, message: str) -> dict | None:
    confirmation = None
    with client.stream(
        "POST", "/chat", json={"message": message, "session_id": session}, headers={"X-User-Id": user}
    ) as resp:
        if resp.status_code != 200:
            resp.read()
            print(f"[HTTP {resp.status_code}] {resp.text}")
            return None
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip() or "{}")
                if event == "token":
                    print(data["text"], end="", flush=True)
                elif event == "route" and data["intent"] != "agent":  # the single agent has no router
                    print(f"[route: {data['intent']}] ", end="", flush=True)
                elif event == "sources":
                    print(f"[search: {data['query']!r}] ", end="", flush=True)
                elif event == "progress":
                    print(f"\n[{data['text']}]", end="", flush=True)
                elif event == "guard":
                    print(f"[guard: {', '.join(data['matches'])}] ", end="", flush=True)
                elif event == "usage":
                    print(f"\n[tokens: turn {data['turn_tokens']}, session {data['session_tokens']}]", end="")
                elif event == "confirmation_required":
                    confirmation = data
                elif event == "error":
                    print(f"\n[error] {data['message']}")
    print()
    return confirmation


def format_address(address) -> str:
    if not isinstance(address, dict):
        return str(address)
    region = f"{address.get('state', '')} {address.get('postal_code', '')}"
    parts = [address.get("street"), address.get("city"), region, address.get("country")]
    return ", ".join(p.strip() for p in parts if p and p.strip())


def send_confirm(
    client: httpx.Client, user: str, thread_id: str, action_id: str, decision: str
) -> dict | None:
    """Answer a confirmation request. Returns the next one if the same turn asks for another."""
    resp = client.post(
        "/confirm",
        json={"thread_id": thread_id, "action_id": action_id, "decision": decision},
        headers={"X-User-Id": user},
    )
    if resp.status_code != 200:
        detail = resp.json().get("detail")
        print(f"[HTTP {resp.status_code}] {detail['message'] if isinstance(detail, dict) else detail}")
        return None
    body = resp.json()
    if body.get("confirmation"):
        return {**body["confirmation"], "thread_id": thread_id}
    print(body.get("reply") or json.dumps(body, indent=2))
    return None


def ask_to_confirm(client: httpx.Client, user: str, confirmation: dict | None) -> None:
    while confirmation:
        print(f"\n[confirmation required] {confirmation['message']}")
        for label in ("current_address", "new_address", "amount", "refund_to", "reason"):
            if label in confirmation:
                print(f"  {label.replace('_', ' ')}: {format_address(confirmation[label])}")
        print(f"  expires: {confirmation.get('expires_at')}")
        ids = confirmation["thread_id"], confirmation["action_id"]
        choice = input("approve / reject / skip? ").strip().lower()
        if choice not in ("approve", "reject"):
            print(f"Left pending. Later: /confirm {' '.join(ids)} approve")
            return
        print("bot> ", end="")
        confirmation = send_confirm(client, user, *ids, choice)


def listen(url: str, user: str) -> None:
    """Print notifications as they arrive. Runs in a thread; reconnects if the server restarts."""
    headers, last = {"X-User-Id": user}, 0
    with httpx.Client(base_url=url, headers=headers, timeout=httpx.Timeout(10, read=60)) as client:
        while True:
            try:
                resume = {"Last-Event-ID": str(last)}
                with client.stream("GET", "/notifications/stream", headers=resume) as resp:
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        n = json.loads(line[5:])
                        last = n["id"]
                        print(f"\n\n[notification, {n['case_id']}] {n['text']}")
                        if n["action_id"]:
                            print(f"  to answer: /answer {n['action_id']} approve|reject")
                        print("\nyou> ", end="", flush=True)
                        client.post("/notifications/read", json={"through": last})
            except httpx.HTTPError:
                pass
            time.sleep(2)


def show(client: httpx.Client, user: str, command: str, arg: str, session: str) -> None:
    """The read-only commands about earlier conversations and memory."""
    headers = {"X-User-Id": user}
    if command == "/sessions":
        for s in client.get("/sessions", headers=headers).raise_for_status().json()["sessions"]:
            print(f"{s['last_active_at'][:16]}  {s['session_id']}  ({s['message_count']})  {s['title']}")
    elif command == "/search":
        resp = client.get("/sessions/search", params={"q": arg}, headers=headers)
        for h in resp.raise_for_status().json()["hits"]:
            print(f"{h['created_at'][:16]}  {h['session_id']}  {h['role']}: {h['content'][:150]}")
    elif command == "/actions":
        for a in client.get("/actions", headers=headers).raise_for_status().json()["actions"]:
            note = a["summary"] or a["message"] or ""
            print(f"{a['created_at'][:16]}  {a['tool']} {a['target']}: {a['status']}  {note}")
    elif command == "/cases" and arg:
        for e in client.get(f"/cases/{arg}", headers=headers).raise_for_status().json()["events"]:
            print(f"{e['at'][:19]}  {e['source']:>8}  {e['text']}")
    elif command == "/cases":
        for c in client.get("/cases", headers=headers).raise_for_status().json()["cases"]:
            waiting = f", waiting for the {c['waiting_for']}" if c["waiting_for"] else ""
            print(f"{c['created_at'][:16]}  {c['id']}  {c['order_id']}: {c['status']}{waiting}")
    elif command == "/memory":
        print(json.dumps(client.get("/memory", headers=headers).raise_for_status().json(), indent=2))
    else:
        pages, before = [], None
        while True:
            params = {"before": before} if before else {}
            resp = client.get(f"/sessions/{arg or session}/messages", params=params, headers=headers)
            page = resp.raise_for_status().json()
            pages.insert(0, page["messages"])
            if (before := page["next_cursor"]) is None:
                break
        for m in (m for page in pages for m in page):
            print(f"{m['created_at'][:16]}  {'you' if m['role'] == 'user' else 'bot'}> {m['content']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="cust_001")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--session", default=None)
    args = parser.parse_args()
    session = args.session or uuid.uuid4().hex[:12]
    print(
        f"user={args.user} session={session}  (commands: /sessions, /history, /search, /open, /memory, "
        "/actions, /cases, /answer, /confirm <thread_id> <action_id> approve|reject, /quit)"
    )
    threading.Thread(target=listen, args=(args.url, args.user), daemon=True).start()

    with httpx.Client(base_url=args.url, timeout=120) as client:
        while True:
            try:
                message = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message:
                continue
            if message == "/quit":
                break
            command, _, arg = message.partition(" ")
            if command == "/open" and arg.strip():
                session = arg.strip()
                print(f"now in session {session}")
                continue
            if command in ("/sessions", "/history", "/search", "/memory", "/actions", "/cases"):
                try:
                    show(client, args.user, command, arg.strip(), session)
                except httpx.HTTPStatusError as exc:
                    print(f"[HTTP {exc.response.status_code}] {exc.response.text}")
                continue
            if command == "/answer":
                action_id, _, decision = arg.strip().partition(" ")
                resp = client.post(
                    f"/actions/{action_id}/confirm",
                    json={"decision": decision.strip()},
                    headers={"X-User-Id": args.user},
                )
                ok = resp.status_code == 200
                print(resp.json()["message"] if ok else f"[HTTP {resp.status_code}] {resp.text}")
                continue
            if message.startswith("/confirm"):
                parts = message.split()
                if len(parts) != 4:
                    print("usage: /confirm <thread_id> <action_id> approve|reject")
                    continue
                ask_to_confirm(client, args.user, send_confirm(client, args.user, *parts[1:]))
                continue

            print("bot> ", end="", flush=True)
            ask_to_confirm(client, args.user, stream_chat(client, args.user, session, message))


if __name__ == "__main__":
    main()

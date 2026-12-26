"""The desk of a human agent, in the terminal.

uv run python scripts/staff.py                                  # open tickets
uv run python scripts/staff.py TCK-1001                         # the handover: done, open, refused
uv run python scripts/staff.py TCK-1001 --reply "..." [--close] # answer the customer
"""

import argparse

import httpx

from supportpilot.client import DemoLogin


def show(found: dict) -> None:
    t = found["ticket"]
    print(f"{t['id']} ({t['status']}, {t['priority']})  {t['customer']}, order {t['order_id'] or '-'}")
    print(f"{t['subject']}\n\n{t['description']}")
    for title, key in (("Done", "done"), ("Open", "open"), ("Not done", "not_done")):
        print(f"\n{title}:")
        for a in found[key] or [None]:
            why = a and (a["staff_note"] or a["message"] or a["summary"] or "")
            print(f"  {a['tool']} {a['target']}: {a['status']}. {why}" if a else "  nothing")
    for title, key, who in (("Case", "case", "source"), ("Conversation", "conversation", "role")):
        if found[key]:
            print(f"\n{title}:")
            for e in found[key]:
                at, text = e.get("at") or e["created_at"], e.get("text") or e["content"]
                print(f"{at[:16]}  {e[who]:>9}  {text}")
    for r in found["replies"]:
        print(f"\n{r['staff']}, {r['created_at'][:16]}: {r['text']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("ticket", nargs="?")
    parser.add_argument("--reply")
    parser.add_argument("--close", action="store_true")
    parser.add_argument("--staff", default="staff_001")
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, auth=DemoLogin(args.staff), timeout=30) as client:
        if args.ticket is None:
            for t in client.get("/staff/tickets").raise_for_status().json()["tickets"]:
                about = f"{t['customer']}, {t['order_id'] or '-'}: {t['subject']}"
                print(f"{t['created_at'][:16]}  {t['id']}  {about}")
            return
        url = f"/staff/tickets/{args.ticket}"
        if args.reply:
            answer = {"text": args.reply, "close": args.close}
            client.post(f"{url}/reply", json=answer).raise_for_status()
        show(client.get(url).raise_for_status().json())


if __name__ == "__main__":
    main()

"""The record of what a turn really did, built from its tool calls and never from the model's words."""

import json
from typing import Any

# How to tell a customer that a tool which changes something has run.
_CHANGES = {
    "update_address": "the shipping address was changed",
    "refund_order": "the order was refunded",
    "create_ticket": "a ticket was opened",
    "report_missing_delivery": "a case about the missing delivery is open",
}
UNKNOWN = "UNKNOWN: the request was sent, but its result is not known yet; the system is checking"

FAILED_REPLY = "Something went wrong and this request was not finished. Please try again."


def describe_args(args: dict[str, Any]) -> str:
    if "street" in args:
        address = ", ".join(
            str(args.get(k, "")) for k in ("street", "city", "state", "postal_code", "country")
        )
        return f"{args.get('order_id', '?')} -> {address}"
    # Sorted: the same call reads the same whether it comes from the model or from the database.
    return (
        ", ".join(f"{k}={v}" for k, v in sorted(args.items()) if k not in ("description", "information"))
        or "-"
    )


def action_log(messages: list[dict[str, Any]]) -> list[str]:
    """Summarize every tool call that actually ran this turn, and how it ended."""
    calls: dict[str, dict[str, Any]] = {}
    log: list[str] = []
    for message in messages:
        if not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            if block["type"] == "tool_use":
                calls[block["id"]] = block
            elif block["type"] == "tool_result" and block["tool_use_id"] in calls:
                call = calls[block["tool_use_id"]]
                if block["is_error"]:
                    outcome = "FAILED: " + block["content"].removeprefix(
                        f"Error executing tool {call['name']}: "
                    )
                elif result_status(block["content"]) == "unknown":
                    outcome = UNKNOWN
                else:
                    outcome = "succeeded"
                log.append(f"{call['name']}({describe_args(call['input'])}) {outcome[:200]}")
    return log


def result_status(content: str) -> str | None:
    try:
        data = json.loads(content)
    except ValueError:
        return None
    return data.get("status") if isinstance(data, dict) else None


def action_label(tool: str, args: dict[str, Any]) -> str:
    return f"{tool}({describe_args(args)})"


def action_line(action: dict[str, Any]) -> str:
    """The log line for a row of ``action_requests``."""
    status = action["status"]
    if status == "succeeded":
        outcome = "succeeded"
    elif status in ("approved", "executing", "unknown"):
        outcome = UNKNOWN
    elif status in ("proposed", "pending_confirmation"):
        outcome = AWAITING
    elif status == "expired":
        outcome = NEVER_CONFIRMED
    elif status == "superseded":
        outcome = REPLACED
    else:
        outcome = f"FAILED: {action['message'] or status}"[:200]
    return f"{action_label(action['tool'], action['args'])} {outcome}"


def resolve_lines(lines: list[str], action: dict[str, Any]) -> list[str]:
    """The same log with the now known result of ``action``."""
    label = action_label(action["tool"], action["args"])
    return [action_line(action) if line == f"{label} {UNKNOWN}" else line for line in lines]


def paused_action_log(values: dict[str, Any], outcome: str) -> list[str]:
    """The log of a turn that stopped at the confirmation step; ``outcome`` is about that step."""
    action = values["pending_action"]
    return [
        *action_log(values.get("messages") or []),
        f"{action['name']}({describe_args(action['input'])}) {outcome}",
    ]


AWAITING = "is awaiting the customer's confirmation; it has NOT been applied"
NEVER_CONFIRMED = "was never confirmed by the customer; it has NOT been applied"
REPLACED = "was replaced by a newer request; it has NOT been applied"


def being_checked(actions: list[str]) -> bool:
    return any(a.endswith(UNKNOWN) for a in actions)


def changes_made(actions: list[str]) -> list[str]:
    """What the turn changed, in words for the customer."""
    return [
        text
        for tool, text in _CHANGES.items()
        if any(a.startswith(f"{tool}(") and a.endswith(" succeeded") for a in actions)
    ]


_CHECKING = "your request was sent and its result is still being checked"


def unfinished_reply(actions: list[str]) -> str:
    """Shown while the answer to a confirmation may still be on its way."""
    done = " and ".join([*changes_made(actions), *([_CHECKING] if being_checked(actions) else [])])
    rest = "The rest of this answer is still being written."
    return f"{done[0].upper()}{done[1:]}. {rest}" if done else rest


def failed_reply(actions: list[str]) -> str:
    """The reply stored for a turn that broke off. It must not ask to repeat what is already done."""
    done = [*changes_made(actions), *([_CHECKING] if being_checked(actions) else [])]
    if not done:
        return FAILED_REPLY
    return (
        f"Something went wrong before this answer was finished, but {' and '.join(done)}. "
        "Please do not ask for that again; for anything else, please send a new message."
    )

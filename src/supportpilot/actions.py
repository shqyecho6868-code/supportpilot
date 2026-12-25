"""The record of what a turn really did, built from its tool calls and never from the model's words."""

from typing import Any

# How to tell a customer that a tool which changes something has run.
_CHANGES = {"update_address": "the shipping address was changed", "create_ticket": "a ticket was opened"}

FAILED_REPLY = "Something went wrong and this request was not finished. Please try again."


def describe_args(args: dict[str, Any]) -> str:
    if "street" in args:
        address = ", ".join(
            str(args.get(k, "")) for k in ("street", "city", "state", "postal_code", "country")
        )
        return f"{args.get('order_id', '?')} -> {address}"
    return ", ".join(f"{k}={v}" for k, v in args.items() if k != "description") or "-"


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
                else:
                    outcome = "succeeded"
                log.append(f"{call['name']}({describe_args(call['input'])}) {outcome[:200]}")
    return log


def paused_action_log(values: dict[str, Any], outcome: str) -> list[str]:
    """The log of a turn that stopped at the confirmation step; ``outcome`` is about that step."""
    action = values["pending_action"]
    return [
        *action_log(values.get("messages") or []),
        f"{action['name']}({describe_args(action['input'])}) {outcome}",
    ]


AWAITING = "is awaiting the customer's confirmation; it has NOT been applied"
NEVER_CONFIRMED = "was never confirmed by the customer; it has NOT been applied"


def changes_made(actions: list[str]) -> list[str]:
    """What the turn changed, in words for the customer."""
    return [
        text
        for tool, text in _CHANGES.items()
        if any(a.startswith(f"{tool}(") and a.endswith(" succeeded") for a in actions)
    ]


def unfinished_reply(actions: list[str]) -> str:
    """Shown while the answer to a confirmation may still be on its way."""
    done = " and ".join(changes_made(actions))
    return f"{done[0].upper()}{done[1:]}. " * bool(done) + "The rest of this answer is still being written."


def failed_reply(actions: list[str]) -> str:
    """The reply stored for a turn that broke off. It must not ask to repeat what is already done."""
    done = changes_made(actions)
    if not done:
        return FAILED_REPLY
    return (
        f"Something went wrong before this answer was finished, but {' and '.join(done)}. "
        "Please do not ask for that again; for anything else, please send a new message."
    )

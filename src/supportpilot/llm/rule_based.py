"""Deterministic, offline stand-in for Claude.

This is a test double, not a model: it maps a few fixed phrasings to tool calls
so the graph, MCP tools, confirmation flow and restart recovery can be tested
end to end without network access or API cost. Production uses ``AnthropicLLM``.
"""

import html
import json
import re
import uuid
from typing import Any

from supportpilot.llm.base import Intent, LLMTurn, TextCallback
from supportpilot.llm.usage import CallUsage, record

MODEL_NAME = "rule-based"

_ORDER_ID = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)
_ADDRESS = re.compile(
    r"\bto\s+(?P<street>[^,]+),\s*(?P<city>[^,]+),\s*(?P<state>[A-Za-z]{2})\s+(?P<postal_code>[\w-]+)"
    r"(?:,\s*(?P<country>[A-Za-z]{2}))?",
    re.IGNORECASE,
)
_HANDOFF = re.compile(r"\b(human|real person|representative|live agent|speak to (an )?agent)\b", re.I)
_KNOWLEDGE = re.compile(
    r"\b(policy|policies|return window|refund policy|warranty|how long does shipping)\b", re.I
)
_SMALLTALK = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening)|bye)\b", re.I)
_OUT_OF_SCOPE = re.compile(r"\b(weather|poem|joke|recipe|stock price)\b", re.I)
_MOVED = re.compile(r"\bI (?:just )?moved to ([^.]+)", re.I)
_REFUND = re.compile(r"\brefund me\b|\bmy money back\b|\brefund (?:for )?ORD-", re.I)
_REFUND_STATUS = re.compile(r"\b(did|was|is|where).*\brefund", re.I)
_LATE = re.compile(r"\b(never arrived|not arrived|hasn't arrived|lost|track)\b", re.I)
_MISSING = re.compile(r"\bdelivered but\b|\bno one (called|named|by that name)\b|\bturned up\b", re.I)
_SOURCE = re.compile(r'<source cite="(?P<cite>[^"]+)">\n(?P<text>.*?)\n</source>', re.S)
_LATEST = re.compile(r"<latest_message>\n(?P<text>.*?)\n</latest_message>", re.S)


def _text_of(message: dict[str, Any]) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content if b.get("type") == "text")


def _turns_in(text: str) -> list[dict[str, Any]]:
    """The turns of a transcript rendered by ``summarizer.render_turns``."""
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"turn"')]


def _record(messages: list[dict[str, Any]], system: str, output: str) -> None:
    """Pretend token usage (~4 characters per token) so token limits can be tested offline."""
    size = len(system) + len(json.dumps(messages, default=str))
    record(CallUsage(MODEL_NAME, input_tokens=size // 4, output_tokens=len(output) // 4))


def _emit(text: str, on_text: TextCallback) -> LLMTurn:
    for word in text.split(" "):
        on_text(word + " ")
    return LLMTurn(content=[{"type": "text", "text": text}], stop_reason="end_turn")


def _tool_call(name: str, args: dict[str, Any]) -> LLMTurn:
    block = {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": args}
    return LLMTurn(content=[block], stop_reason="tool_use")


class RuleBasedLLM:
    async def classify_intent(self, system: str, messages: list[dict[str, Any]]) -> Intent:
        _record(messages, system, "intent")
        text = _text_of(messages[-1])
        if _HANDOFF.search(text):
            return "handoff"
        if _KNOWLEDGE.search(text):
            return "knowledge"
        if _OUT_OF_SCOPE.search(text):
            return "out_of_scope"
        if _SMALLTALK.search(text):
            return "smalltalk"
        return "order"

    async def rewrite_query(self, system: str, messages: list[dict[str, Any]]) -> str:
        match = _LATEST.search(_text_of(messages[-1]))
        return match["text"].strip() if match else ""

    async def structured(
        self,
        name: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        max_tokens: int = 1024,
        main: bool = False,
    ) -> dict[str, Any] | None:
        """Fixed rules per decision. Agentic RAG: always retrieve with the latest message; passages are enough
        unless none were found, then retry once with "policy" appended."""
        _record(messages, system, name)
        text = _text_of(messages[-1])
        if name == "retrieval_decision":
            latest = _LATEST.search(text)
            return {"retrieve": True, "query": latest["text"].strip() if latest else text, "reason": "rule"}
        if name == "retrieval_grade":
            sufficient = "<source " in text
            return {
                "sufficient": sufficient,
                "missing": "" if sufficient else "everything",
                "next_query": "policy",
            }
        if name == "conversation_summary":  # the old summary plus what the customer said
            old = re.search(r"<summary_so_far>\n(.*?)\n</summary_so_far>", text, re.S)[1]
            said = [t["customer"] for t in _turns_in(text)]
            return {"summary": "\n".join([] if old == "(empty)" else [old]) + "\n" + "\n".join(said)}
        if name == "daily_note":
            said = [(t["turn"], t["customer"]) for t in _turns_in(text)]
            moved = [(seq, m[1]) for seq, line in said if (m := _MOVED.search(line))]
            facts = [{"key": "home_address", "value": value, "turn": seq} for seq, value in moved]
            return {"note": f"Customer said: {said[0][1]}" if said else "", "facts": facts}
        if name == "profile_update":
            note = re.search(r"<note day=.*?>\n(.*?)\n</note>", text, re.S)[1]
            return {"changed": True, "profile": f"Latest: {note}"}
        if name == "case_step":
            new = [line for line in text.splitlines() if line.startswith("[NEW ")]
            if "liability accepted: yes" in text:
                step = "request_refund"
            elif "turned up" in new[-1]:
                step = "close"
            elif " carrier] " in new[-1]:
                step = "hand_over" if "investigation is closed" in text else "ask_customer"
            else:
                step = "write_to_carrier"
            message = new[-1].split("] ", 1)[1] if step in ("ask_customer", "write_to_carrier") else ""
            return {"step": step, "message": message, "reason": f"Rule: {step}."}
        return None

    async def respond(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: TextCallback,
        *,
        system_suffix: str | None = None,
        name: str = "respond",
        fast: bool = False,
    ) -> LLMTurn:
        turn = await self._respond(messages, tools, on_text)
        _record(messages, system + (system_suffix or ""), turn.text)
        return turn

    async def _respond(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], on_text: TextCallback
    ) -> LLMTurn:
        last = messages[-1]
        if isinstance(last["content"], list) and any(b.get("type") == "tool_result" for b in last["content"]):
            return _emit(self._summarize(messages), on_text)

        text = _text_of(last)
        if not tools:
            return _emit(self._answer_without_tools(text), on_text)
        order_match = _ORDER_ID.search(text)
        address_match = _ADDRESS.search(text)
        if order_match and address_match and "address" in text.lower():
            parts = address_match.groupdict()
            return _tool_call(
                "update_address",
                {
                    "order_id": order_match.group(0).upper(),
                    "street": parts["street"].strip(),
                    "city": parts["city"].strip(),
                    "state": parts["state"].upper(),
                    "postal_code": parts["postal_code"],
                    "country": (parts["country"] or "US").upper(),
                },
            )
        if order_match:
            about = {"order_id": order_match.group(0).upper()}
            if _MISSING.search(text) and any(t["name"] == "report_missing_delivery" for t in tools):
                return _tool_call("report_missing_delivery", {**about, "information": text})
            for pattern, tool in (
                (_REFUND_STATUS, "get_refund_status"),
                (_REFUND, "refund_order"),
                (_LATE, "track_shipment"),
            ):
                if pattern.search(text) and any(t["name"] == tool for t in tools):
                    return _tool_call(tool, about)
            return _tool_call("get_order", {"order_id": order_match.group(0).upper()})
        if _KNOWLEDGE.search(text) and any(t["name"] == "search_policy" for t in tools):
            return _tool_call("search_policy", {"query": text})
        if _HANDOFF.search(text) and any(t["name"] == "create_ticket" for t in tools):
            return _tool_call(
                "create_ticket", {"subject": "Customer asked for a human agent", "description": text}
            )
        if "orders" in text.lower():
            return _tool_call("list_my_orders", {})
        return _emit("I can help you track orders or update a pending order's shipping address.", on_text)

    @staticmethod
    def _answer_without_tools(text: str) -> str:
        source = _SOURCE.search(text)
        if source is None:  # small talk / out of scope
            return "I can help with your orders and with questions about our store policies."
        body = source["text"].split("\n\n", 1)[-1]
        first_sentence = body.split(". ")[0].rstrip(".")
        return f"{first_sentence}. [{html.unescape(source['cite'])}]"

    @staticmethod
    def _summarize(messages: list[dict[str, Any]]) -> str:
        names = {b["id"]: b["name"] for b in messages[-2]["content"] if b.get("type") == "tool_use"}
        lines = []
        for block in messages[-1]["content"]:
            if block.get("type") != "tool_result":
                continue
            raw = block["content"] if isinstance(block["content"], str) else block["content"][0]["text"]
            name = names.get(block["tool_use_id"], "")
            if block.get("is_error"):
                lines.append(f"Sorry, I couldn't complete that: {raw}")
                continue
            data = json.loads(raw)
            if data.get("status") == "unknown":
                lines.append("Your request was sent and is being checked; no need to ask again.")
            elif name == "update_address":
                a = data["new_address"]
                lines.append(
                    f"Done. The shipping address for {data['order_id']} is now "
                    f"{a['street']}, {a['city']}, {a['state']} {a['postal_code']}, {a['country']}."
                )
            elif name == "refund_order":
                lines.append(f"Done. {data['amount']} was refunded to {data['refund_to']}.")
            elif name == "get_refund_status":
                states = [f"{r['amount']} {r['state']}" for r in data["refund_requests"]]
                lines.append(f"Refunds for {data['order_id']}: {', '.join(states) or 'none'}.")
            elif name == "track_shipment":
                lines.append(f"{data['order_id']}: {data['status']}. {data['explanation']}")
            elif name == "get_order":
                lines.append(f"Order {data['order_id']} is {data['status']}.")
            elif name == "search_policy":
                hits = data["results"]
                if hits:
                    first = hits[0]["text"].split("\n\n", 1)[-1].split(". ")[0].rstrip(".")
                    lines.append(f"{first}. [{hits[0]['source']}]")
                else:
                    lines.append("I couldn't find that in our policies.")
            elif name == "create_ticket":
                lines.append(f"I've opened ticket {data['ticket_id']}; a human agent will follow up.")
            elif name == "report_missing_delivery":
                lines.append(f"{data['case_id']}: {data['next']}")
            elif name == "list_my_orders":
                summary = ", ".join(f"{o['order_id']} ({o['status']})" for o in data["orders"])
                lines.append(f"Your orders: {summary}.")
            else:
                lines.append("Done.")
        return " ".join(lines)

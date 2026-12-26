"""LangGraph orchestration.

    START -> router -+-> order_agent -> propose -> confirm -> order_agent
                     +-> knowledge_agent            (rewrite query -> search_policy -> cited answer;
                     |                               agentic mode: decide -> search -> grade -> rewrite)
                     +-> chitchat                   (smalltalk / out_of_scope: polite reply, no ticket)
                     +-> handoff                    (opens a ticket for a human)
                     +-> token_limit                (conversation token limit reached: ticket + goodbye)
             all of them end in save_memory -> END

With ``architecture="single"`` (an evaluation baseline) there is no router: one agent holds every
tool (orders, update_address, create_ticket, search_policy) and handles every message itself.

    START -> screen -> agent -> propose -> confirm -> agent -> save_memory -> END

``architecture="team"`` puts a decision in front of it: Jev sends complex complaints to a team first
(``team.py``), whose reports the same agent then works with as the lead.

    START -> screen -> triage -+-> agent ...
                               +-> plan -> investigate -> agent ... -> complete -> save_memory -> END

Before routing, the router screens the customer's message with the injection guard and recalls
long-term memories; both reach the agents as per-turn system context.

Changes never run in the agent node. ``propose`` records the change and lets the policy decide; if the
customer has to agree, ``confirm`` pauses the graph with interrupt(). The answer goes to the executor and
not through the graph (``answer_question``), which then goes on with what became of the change. Because
the graph is checkpointed to Postgres, a paused turn survives a process restart and resumes from /confirm.
``executor.py`` explains what happens when something breaks in between.
"""

import asyncio
import datetime as dt
import html
import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from supportpilot.actions import action_log
from supportpilot.cases import CaseStore
from supportpilot.executor import Executor
from supportpilot.graph.prompts import (
    ACTION_LOG_PREFIX,
    CASES_CONTEXT,
    CHITCHAT_PROMPT,
    CONVERSATION_SUMMARY_CONTEXT,
    CUSTOMER_PROFILE_CONTEXT,
    KNOWLEDGE_AGENT_PROMPT,
    KNOWLEDGE_FROM_CONVERSATION_PROMPT,
    LONG_TERM_MEMORY_CONTEXT,
    NO_POLICY_REPLY,
    ORDER_AGENT_PROMPT,
    QUERY_REWRITE_PROMPT,
    RETRIEVAL_DECISION_PROMPT,
    RETRIEVAL_GRADE_PROMPT,
    ROUTER_PROMPT,
    SINGLE_AGENT_PROMPT,
    TOKEN_LIMIT_REPLY,
)
from supportpilot.graph.state import TurnState
from supportpilot.graph.team import Specialist, make_plan, not_checked, render_reports
from supportpilot.guard import USER_NOTICE, neutralize, scan
from supportpilot.llm import LLMClient
from supportpilot.llm.jev import Jev
from supportpilot.llm.usage import current_meter
from supportpilot.longterm import LongTermMemory, NullLongTermMemory
from supportpilot.memory import ConversationMemory
from supportpilot.observability import get_tracer
from supportpilot.profile import CustomerProfiles
from supportpilot.tools import (
    CONFIRMATION_REQUIRED,
    ORDER_AGENT_TOOLS,
    SINGLE_AGENT_TOOLS,
    TOOLS,
    ToolGateway,
    ToolResult,
)

log = logging.getLogger(__name__)

STEP_LIMIT_REPLY = "Sorry, I wasn't able to finish that. I can open a ticket for a human agent if you'd like."


# Most passages handed to the answer after several agentic retrieval rounds.
MAX_AGENTIC_PASSAGES = 10

_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "retrieve": {"type": "boolean"},
        "query": {"type": "string"},
    },
    "required": ["reason", "retrieve", "query"],
    "additionalProperties": False,
}
_GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "missing": {"type": "string"},
        "sufficient": {"type": "boolean"},
        "next_query": {"type": "string"},
    },
    "required": ["missing", "sufficient", "next_query"],
    "additionalProperties": False,
}


@dataclass
class GraphDeps:
    llm: LLMClient
    tools: ToolGateway
    executor: Executor  # everything that changes something goes through it
    memory: ConversationMemory
    max_agent_steps: int = 8
    query_rewrite: bool = True
    agentic_rag: bool = False
    agentic_max_rewrites: int = 2
    token_limit: int = 0  # 0 = no limit
    confirmation_ttl_seconds: int = 900
    injection_guard: bool = True
    long_term: LongTermMemory = NullLongTermMemory()
    profiles: CustomerProfiles | None = None  # facts and profile given to the agents
    cases: CaseStore | None = None  # investigations that take days, told to the agents
    # "routed": router + specialist agents (production). "single": one agent with every tool.
    architecture: Literal["routed", "single", "team"] = "routed"
    jev: Jev | None = None  # decides what goes to the team; None: nothing does
    team_threshold: float = 0.5
    team_always: bool = False  # every message goes to the team (to compare the two)


def _tool_result(tool_use_id: str, content: str, is_error: bool) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": is_error}


def _render(entry: dict[str, Any]) -> dict[str, Any]:
    """Turn a memory entry into a message, prefixing the system's record of tool activity."""
    content = entry["content"]
    if entry["role"] == "user":
        return {"role": "user", "content": neutralize(content)}
    if entry.get("actions"):
        content = f"{ACTION_LOG_PREFIX} {'; '.join(entry['actions'])}]\n{content}"
    return {"role": entry["role"], "content": content}


def _conversation(state: TurnState) -> list[dict[str, Any]]:
    history = list(state.get("history") or [])
    while history and history[0]["role"] != "user":  # API requires a user turn first
        history.pop(0)
    return [*(_render(e) for e in history), {"role": "user", "content": neutralize(state["user_message"])}]


def _turn_context(state: TurnState) -> str | None:
    """Per-turn system context: customer record, memories, conversation summary, guard notice."""
    parts = []
    if record := state.get("profile"):
        parts.append(CUSTOMER_PROFILE_CONTEXT.format(record=record))
    if notes := state.get("long_term"):
        parts.append(LONG_TERM_MEMORY_CONTEXT.format(notes="\n".join(f"- {n}" for n in notes)))
    if (summary := state.get("summary")) and not scan(summary).flagged:
        parts.append(CONVERSATION_SUMMARY_CONTEXT.format(summary=summary))
    if cases := state.get("cases"):
        parts.append(CASES_CONTEXT.format(cases=cases))
    if reports := state.get("reports"):
        parts.append(render_reports(state["problems"], reports))
    if (verdict := state.get("injection")) and verdict.get("flagged"):
        parts.append(USER_NOTICE.format(matches=", ".join(verdict["matches"])))
    return "\n\n".join(parts) or None


def _transcript(state: TurnState) -> str:
    """The conversation as text, for the ticket a human agent reads."""
    # Indented, so a line inside a message cannot pass for another speaker's.
    lines = [f"{m['role']}: {m['content']}".replace("\n", "\n    ") for m in _conversation(state)]
    if summary := state.get("summary"):
        lines.insert(0, f"Summary of the earlier part: {summary}")
    return "\n".join(lines)


def _over_budget(state: TurnState, limit: int) -> bool:
    if not limit:
        return False
    meter = current_meter()
    return state.get("tokens_used", 0) + (meter.total_tokens if meter else 0) >= limit


_CITATION = re.compile(r"\[([^\[\]]+? § [^\[\]]+?)\]")


def _sources_message(hits: list[dict[str, Any]], question: str) -> str:
    passages = "\n".join(f'<source cite="{html.escape(h["source"])}">\n{h["text"]}\n</source>' for h in hits)
    return f"<sources>\n{passages}\n</sources>\n\nCustomer question: {question}"


def cited_sources(reply: str, hits: list[dict[str, Any]]) -> list[str]:
    """Citations in the reply that match a retrieved passage."""
    valid = {h["source"] for h in hits}
    return [c for c in dict.fromkeys(_CITATION.findall(reply)) if c in valid]


def _rewrite_input(conversation: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The whole conversation as one user message, so it is plainly data to the rewriter."""
    earlier = "\n".join(f"{m['role']}: {m['content']}" for m in conversation[:-1])
    return [
        {
            "role": "user",
            "content": f"<conversation>\n{earlier}\n</conversation>\n\n"
            f"<latest_message>\n{conversation[-1]['content']}\n</latest_message>",
        }
    ]


def _emit_text(text: str) -> None:
    get_stream_writer()({"type": "token", "text": text})


def _answered(state: TurnState, content: str, is_error: bool) -> dict[str, Any]:
    """Give the agent the result of its pending change: every tool_result of its turn in one user
    message, in call order."""
    pending = state["pending_action"]
    order = [b["id"] for b in state["messages"][-1]["content"] if b["type"] == "tool_use"]
    results = [*pending["completed_results"], _tool_result(pending["tool_use_id"], content, is_error)]
    if queued := state.get("queued"):  # the next change of the same step; the agent waits for all of them
        following = {**queued[0], "completed_results": results}
        return {"pending_action": following, "queued": queued[1:]}
    results.sort(key=lambda r: order.index(r["tool_use_id"]))
    return {
        "messages": [*state["messages"], {"role": "user", "content": results}],
        "pending_action": None,
    }


def _add_search(retrieval: dict[str, Any] | None, query: str, content: str) -> dict[str, Any]:
    """Record a search_policy call made by a tool-using agent, like the knowledge agent's retrieval."""
    hits = json.loads(content).get("results") or []
    retrieval = retrieval or {"query": query, "queries": [], "results": []}
    seen = {h["chunk_id"] for h in retrieval["results"]}
    return {
        **retrieval,
        "queries": [*retrieval["queries"], query],
        "results": [*retrieval["results"], *(h for h in hits if h["chunk_id"] not in seen)],
    }


def _grade_input(question: str, queries: list[str], hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    passages = "\n".join(f'<source cite="{html.escape(h["source"])}">\n{h["text"]}\n</source>' for h in hits)
    earlier = "\n".join(f"- {q}" for q in queries)
    return [
        {
            "role": "user",
            "content": f"<question>\n{question}\n</question>\n\n"
            f"<queries_so_far>\n{earlier}\n</queries_so_far>\n\n<sources>\n{passages}\n</sources>",
        }
    ]


async def answer_question(graph, executor: Executor, config: dict[str, Any], *, approve: bool) -> None:
    """Give the customer's answer to the question a turn is paused at, and let the turn go on.

    The executor stores the answer and carries the action out; if that fails, nothing was answered."""
    state = await graph.aget_state(config)
    if action_id := state.interrupts[0].value.get("action_id"):  # none before the executor existed
        await executor.confirm(action_id, user_id=state.values["user_id"], approve=approve)
    await graph.ainvoke(Command(resume=True), config)


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver):
    tracer = get_tracer()
    specialist = Specialist(deps.llm, deps.tools)

    async def screen(state: TurnState) -> dict[str, Any]:
        """Injection guard on the customer's message, and long-term memory recall."""
        writer = get_stream_writer()
        updates: dict[str, Any] = {}
        if deps.injection_guard:
            with tracer.span("guard.user_input", as_type="guardrail", input=state["user_message"]) as obs:
                verdict = scan(state["user_message"])
                obs.update(output=verdict.as_dict(), level="WARNING" if verdict.flagged else None)
            updates["injection"] = verdict.as_dict()
            if verdict.flagged:
                writer({"type": "guard", "source": "user_input", "matches": list(verdict.matches)})
        updates["long_term"] = await deps.long_term.recall(state["user_id"], state["user_message"])
        if deps.profiles is not None:
            updates["profile"] = await deps.profiles.context(state["user_id"])
        if deps.cases is not None:
            updates["cases"] = await deps.cases.context(state["user_id"])
        return updates

    async def router(state: TurnState) -> dict[str, Any]:
        writer = get_stream_writer()
        if _over_budget(state, deps.token_limit):
            writer({"type": "route", "intent": "token_limit"})
            return {"intent": "token_limit"}

        updates = await screen(state)
        with tracer.span("router", as_type="chain", input=state["user_message"]) as obs:
            intent = await deps.llm.classify_intent(ROUTER_PROMPT, _conversation(state))
            obs.update(output={"intent": intent})
        writer({"type": "route", "intent": intent})
        return {**updates, "intent": intent}

    async def screen_only(state: TurnState) -> dict[str, Any]:
        """Single-agent entry: the same guard and recall as the router, but no classification."""
        writer = get_stream_writer()
        if _over_budget(state, deps.token_limit):
            writer({"type": "route", "intent": "token_limit"})
            return {"intent": "token_limit"}
        updates = await screen(state)
        writer({"type": "route", "intent": "agent"})
        return {**updates, "intent": "agent"}

    async def triage(state: TurnState) -> dict[str, Any]:
        """The team is slower and costs more, so only complex complaints go there."""
        score = None
        if not deps.team_always and deps.jev is not None:
            score = await deps.jev.complexity(state["user_message"], state.get("history") or [])
        team = deps.team_always or (score is not None and score >= deps.team_threshold)
        get_stream_writer()({"type": "triage", "team": team, "score": score})
        return {"intent": "team" if team else "agent"}

    async def plan(state: TurnState) -> dict[str, Any]:
        try:
            problems = await make_plan(deps.llm, _conversation(state))
        except Exception:  # noqa: BLE001 - the single agent can do without a plan
            log.warning("no plan for a complex complaint; the single agent takes it", exc_info=True)
            problems = []
        if problems:
            text = f"I'm looking into {len(problems)} things for you at the same time."
            get_stream_writer()({"type": "progress", "text": text, "problems": problems})
        return {"problems": problems}

    async def investigate(state: TurnState) -> dict[str, Any]:
        writer = get_stream_writer()
        parts: dict[str, list[tuple[int, str]]] = {}
        for number, item in enumerate(state["problems"], 1):
            parts.setdefault(item["specialist"], []).append((number, item["problem"]))

        async def one(name: str, problems: list[tuple[int, str]]) -> dict[str, Any]:
            report = await specialist.investigate(name, state["user_id"], state["user_message"], problems)
            done = "could not check everything" if report.failed else "is done"
            writer({"type": "progress", "text": f"{name.capitalize()} {done}.", "failed": report.failed})
            return report.as_dict()

        return {"reports": await asyncio.gather(*(one(name, p) for name, p in parts.items()))}

    async def complete(state: TurnState) -> dict[str, Any]:
        """Nothing the customer raised may be left out silently: checked by code and by Jev, not by the
        agent that wrote the reply."""
        reply = state["reply"] or ""
        missing = not_checked(state["problems"], state["reports"], action_log(state.get("messages") or []))
        if deps.jev is not None:
            for problem in await deps.jev.unanswered(reply, [p["problem"] for p in state["problems"]]):
                if problem not in missing:
                    missing.append(problem)
        if missing:
            note = "\n\nStill open, because I could not check it or have not covered it yet:\n" + "\n".join(
                f"- {p}" for p in missing
            )
            _emit_text(note)
            reply += note
        return {"reply": reply}

    async def _call(
        state: TurnState, name: str, args: dict[str, Any], tool_call_id: str | None = None
    ) -> ToolResult:
        """Run a tool that needs no confirmation."""
        if name not in TOOLS or TOOLS[name].risk == "read":
            return await deps.tools.call(name, args, user_id=state["user_id"])
        action = await deps.executor.run(
            f"act_{uuid.uuid4().hex}",
            user_id=state["user_id"],
            session_id=state["session_id"],
            turn_id=state["turn_id"],
            tool=name,
            args=args,
            tool_call_id=tool_call_id,
        )
        content, is_error = deps.executor.tool_result(action)
        return ToolResult(content, is_error)

    def tool_agent(prompt: str, tool_names: frozenset[str], name: str):
        """A tool-use loop node: the order agent, or the single agent that holds every tool."""

        async def agent(state: TurnState) -> dict[str, Any]:
            return await _tool_agent_step(state, prompt, tool_names, name)

        return agent

    async def _tool_agent_step(
        state: TurnState, prompt: str, tool_names: frozenset[str], name: str
    ) -> dict[str, Any]:
        messages = state.get("messages") or _conversation(state)
        steps = state.get("steps", 0)
        if steps >= deps.max_agent_steps:
            _emit_text(STEP_LIMIT_REPLY)
            return {"reply": STEP_LIMIT_REPLY}
        if steps and _over_budget(state, deps.token_limit):
            return {"over_budget": True, "messages": messages}

        turn = await deps.llm.respond(
            prompt,
            messages,
            await deps.tools.model_tools(tool_names),
            _emit_text,
            system_suffix=_turn_context(state),
            name=name,
        )
        messages = [*messages, {"role": "assistant", "content": turn.content}]
        if not turn.tool_uses:
            return {"messages": messages, "reply": turn.text, "steps": steps + 1, "pending_action": None}

        # Run what needs no question now, side by side; the changes wait for the customer, one at a time.
        retrieval = state.get("retrieval")
        results: list[dict[str, Any]] = []
        changes = [
            {
                "tool_use_id": call["id"],
                "name": call["name"],
                "input": call["input"],
                # Fixed here, before anything happens to it: every retry is the same action.
                "action_id": f"act_{uuid.uuid4().hex}",
            }
            for call in turn.tool_uses
            if call["name"] in CONFIRMATION_REQUIRED
        ]
        others = [call for call in turn.tool_uses if call["name"] not in CONFIRMATION_REQUIRED]
        answers = await asyncio.gather(*(_call(state, c["name"], c["input"], c["id"]) for c in others))
        for call, result in zip(others, answers, strict=True):
            results.append(_tool_result(call["id"], result.content, result.is_error))
            if call["name"] == "search_policy" and not result.is_error:
                retrieval = _add_search(retrieval, call["input"].get("query", ""), result.content)
                hits = json.loads(result.content).get("results") or []
                get_stream_writer()(
                    {
                        "type": "sources",
                        "query": call["input"].get("query"),
                        "sources": [h["source"] for h in hits],
                    }
                )

        if changes:
            return {
                "messages": messages,
                "pending_action": {**changes[0], "completed_results": results},
                "queued": changes[1:],
                "steps": steps + 1,
                "reply": None,
                "retrieval": retrieval,
            }
        messages.append({"role": "user", "content": results})
        return {
            "messages": messages,
            "steps": steps + 1,
            "pending_action": None,
            "reply": None,
            "retrieval": retrieval,
        }

    async def propose(state: TurnState) -> dict[str, Any]:
        """Let the policy decide about the requested change, before the customer is asked. A node of its
        own: confirm re-runs from the top on resume, and this must not."""
        pending = state["pending_action"]
        action = await deps.executor.propose(
            pending["action_id"],
            user_id=state["user_id"],
            session_id=state["session_id"],
            turn_id=state["turn_id"],
            tool=pending["name"],
            args=pending["input"],
            tool_call_id=pending["tool_use_id"],
            expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(seconds=deps.confirmation_ttl_seconds),
        )
        if action["status"] == "pending_confirmation":
            return {"pending_action": {**pending, "question": deps.executor.question(action)}}
        return _answered(state, *deps.executor.tool_result(action))

    async def confirm(state: TurnState) -> dict[str, Any]:
        # NOTE: on resume LangGraph re-runs this node from the top, so everything
        # before interrupt() must be free of side effects.
        pending = state["pending_action"]
        if "action_id" not in pending:  # paused by a version from before the executor
            result = await deps.executor.result_before_upgrade(state["user_id"], pending["idempotency_key"])
            return _answered(state, *result)
        action = await deps.executor.get(pending["action_id"])
        if action["status"] == "pending_confirmation":
            # The value it is resumed with is not the customer's answer. LangGraph keeps that value if this
            # step fails and returns it again next time, whatever the customer says then. The answer is in
            # action_requests before the graph is resumed (see answer_question).
            interrupt(pending["question"])
            raise RuntimeError(f"resumed without an answer about {action['id']}")
        content, is_error = deps.executor.tool_result(action)
        get_stream_writer()({"type": "action_result", "status": action["status"], "is_error": is_error})
        return _answered(state, content, is_error)

    async def search(query: str, user_id: str) -> list[dict[str, Any]]:
        with tracer.span("retrieval", as_type="retriever", input=query) as obs:
            result = await deps.tools.call("search_policy", {"query": query}, user_id=user_id)
            hits = [] if result.is_error else json.loads(result.content)["results"]
            obs.update(output=[{"source": h["source"], "score": h["score"]} for h in hits])
        return hits

    async def agentic_retrieve(
        state: TurnState, conversation: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Decide whether to search; search, grade, and rewrite the query while passages are missing."""
        with tracer.span("agentic_rag", as_type="chain", input=state["user_message"]) as obs:
            decision = await deps.llm.structured(
                "retrieval_decision",
                RETRIEVAL_DECISION_PROMPT,
                _rewrite_input(conversation),
                _DECISION_SCHEMA,
            )
            # A first message routed here is a policy question: only follow-ups may skip the search.
            if decision and not decision["retrieve"] and len(conversation) > 1:
                retrieval = {"query": None, "queries": [], "results": [], "skipped": True, "rounds": []}
                obs.update(output={"skipped": True, "reason": decision["reason"]})
                return [], retrieval

            query = (decision or {}).get("query", "").strip() or state["user_message"]
            question = query if len(conversation) > 1 else state["user_message"]
            merged: dict[str, dict[str, Any]] = {}
            queries: list[str] = []
            rounds: list[dict[str, Any]] = []
            for round_no in range(1 + deps.agentic_max_rewrites):
                queries.append(query)
                found = await search(query, state["user_id"])
                for hit in found:
                    merged.setdefault(hit["chunk_id"], hit)
                rounds.append({"query": query, "found": [h["source"] for h in found]})
                if round_no == deps.agentic_max_rewrites:
                    break  # no rewrites left: grading would not change anything
                grade = await deps.llm.structured(
                    "retrieval_grade",
                    RETRIEVAL_GRADE_PROMPT,
                    _grade_input(question, queries, list(merged.values())),
                    _GRADE_SCHEMA,
                )
                rounds[-1]["grade"] = grade
                if grade is None or grade["sufficient"]:
                    break
                next_query = grade["next_query"].strip()
                if not next_query or next_query in queries:
                    break
                query = next_query
            hits = list(merged.values())[:MAX_AGENTIC_PASSAGES]
            obs.update(output={"queries": queries, "rounds": rounds, "passages": [h["source"] for h in hits]})
        return hits, {"query": queries[0], "queries": queries, "results": hits, "rounds": rounds}

    async def knowledge_agent(state: TurnState) -> dict[str, Any]:
        conversation = _conversation(state)
        context = _turn_context(state)
        if deps.agentic_rag:
            hits, retrieval = await agentic_retrieve(state, conversation)
            if retrieval.get("skipped"):
                get_stream_writer()({"type": "sources", "query": None, "sources": []})
                turn = await deps.llm.respond(
                    KNOWLEDGE_FROM_CONVERSATION_PROMPT,
                    conversation,
                    [],
                    _emit_text,
                    system_suffix=context,
                    name="knowledge_agent",
                )
                return {"reply": turn.text, "retrieval": retrieval}
        else:
            query = state["user_message"]
            # Only follow-ups need rewriting; a first message is already standalone.
            if deps.query_rewrite and len(conversation) > 1:
                query = (
                    await deps.llm.rewrite_query(QUERY_REWRITE_PROMPT, _rewrite_input(conversation)) or query
                )
            hits = await search(query, state["user_id"])
            retrieval = {"query": query, "queries": [query], "results": hits}

        get_stream_writer()(
            {"type": "sources", "query": retrieval["query"], "sources": [h["source"] for h in hits]}
        )
        if not hits:
            _emit_text(NO_POLICY_REPLY)
            return {"reply": NO_POLICY_REPLY, "retrieval": retrieval}

        messages = [
            *conversation[:-1],
            {"role": "user", "content": _sources_message(hits, neutralize(state["user_message"]))},
        ]
        turn = await deps.llm.respond(
            KNOWLEDGE_AGENT_PROMPT, messages, [], _emit_text, system_suffix=context, name="knowledge_agent"
        )
        reply = turn.text
        if turn.stop_reason != "refusal" and not cited_sources(reply, hits):
            # Every policy answer carries its sources, even if the model forgot to cite.
            footer = "\n\nSources: " + "; ".join(f"[{h['source']}]" for h in hits[:2])
            _emit_text(footer)
            reply += footer
        return {"reply": reply, "retrieval": retrieval}

    async def chitchat(state: TurnState) -> dict[str, Any]:
        turn = await deps.llm.respond(
            CHITCHAT_PROMPT,
            _conversation(state),
            [],
            _emit_text,
            system_suffix=_turn_context(state),
            name="chitchat",
        )
        return {"reply": turn.text}

    async def token_limit(state: TurnState) -> dict[str, Any]:
        """The conversation reached its token budget: hand it to a human and end politely."""
        transcript = _transcript(state)
        result = await _call(
            state,
            "create_ticket",
            {
                "subject": "Conversation handed off: token limit reached",
                "description": (
                    f"SupportPilot reached the conversation token limit.\n\nConversation:\n{transcript}"
                ),
                "priority": "normal",
            },
        )
        ticket_id = None if result.is_error else json.loads(result.content).get("ticket_id")
        ticket = f" (ticket {ticket_id})" if ticket_id else ""
        reply = TOKEN_LIMIT_REPLY.format(ticket=ticket)
        _emit_text(reply)
        return {"reply": reply, "over_budget": True}

    async def handoff(state: TurnState) -> dict[str, Any]:
        transcript = _transcript(state)
        result = await _call(
            state,
            "create_ticket",
            {
                "subject": "Customer asked for a human agent",
                "description": f"Escalated by SupportPilot.\n\nConversation:\n{transcript}",
                "priority": "normal",
            },
        )
        ticket_id = None if result.is_error else json.loads(result.content).get("ticket_id")
        if ticket_id is None:
            reply = "I'm connecting you with a human agent. Please hold on while I find someone."
        else:
            reply = (
                f"I've passed this to a human agent (ticket {ticket_id}). "
                "They'll follow up by email, usually within one business day."
            )
        _emit_text(reply)
        return {"reply": reply}

    async def save_memory(state: TurnState) -> dict[str, Any]:
        await deps.memory.record_reply(
            state["session_id"],
            state["turn_id"],
            state.get("reply") or "",
            actions=action_log(state.get("messages") or []),
        )
        return {}

    def route_intent(
        state: TurnState,
    ) -> Literal["order_agent", "knowledge_agent", "chitchat", "handoff", "token_limit"]:
        return {
            "token_limit": "token_limit",
            "knowledge": "knowledge_agent",
            "handoff": "handoff",
            "smalltalk": "chitchat",
            "out_of_scope": "chitchat",
        }.get(state["intent"], "order_agent")

    agent_node = "order_agent" if deps.architecture == "routed" else "agent"

    def after_agent(state: TurnState) -> str:
        if state.get("over_budget"):
            return "token_limit"
        if state.get("pending_action"):
            return "propose"
        if state.get("reply") is not None:
            return "complete" if state.get("reports") else "save_memory"
        return agent_node

    def after_question(state: TurnState) -> str:
        """A change that was not asked about yet, the question itself, or back to the agent."""
        pending = state.get("pending_action")
        if not pending:
            return agent_node
        # (Paused by a version from before the executor: confirm answers those.)
        return "confirm" if "question" in pending or "action_id" not in pending else "propose"

    graph = StateGraph(TurnState)
    graph.add_node("propose", propose)
    graph.add_node("confirm", confirm)
    graph.add_conditional_edges("propose", after_question, ["propose", "confirm", agent_node])
    graph.add_conditional_edges("confirm", after_question, ["propose", "confirm", agent_node])
    graph.add_node("token_limit", token_limit)
    graph.add_node("save_memory", save_memory)
    graph.add_edge("token_limit", "save_memory")
    graph.add_edge("save_memory", END)
    agent_targets = ["propose", agent_node, "save_memory", "token_limit"]

    if deps.architecture in ("single", "team"):
        graph.add_node("screen", screen_only)
        graph.add_node("agent", tool_agent(SINGLE_AGENT_PROMPT, SINGLE_AGENT_TOOLS, "single_agent"))
        graph.add_edge(START, "screen")
        first = "agent"
        if deps.architecture == "team":
            first = "triage"
            graph.add_node("triage", triage)
            graph.add_node("plan", plan)
            graph.add_node("investigate", investigate)
            graph.add_node("complete", complete)
            graph.add_conditional_edges("triage", lambda s: s["intent"], {"agent": "agent", "team": "plan"})
            graph.add_conditional_edges(
                "plan", lambda s: "investigate" if s.get("problems") else "agent", ["investigate", "agent"]
            )
            graph.add_edge("investigate", "agent")
            graph.add_edge("complete", "save_memory")
            agent_targets.append("complete")
        graph.add_conditional_edges(
            "screen",
            lambda s: "token_limit" if s["intent"] == "token_limit" else first,
            [first, "token_limit"],
        )
        graph.add_conditional_edges("agent", after_agent, agent_targets)
        return graph.compile(checkpointer=checkpointer)

    graph.add_node("router", router)
    graph.add_node("order_agent", tool_agent(ORDER_AGENT_PROMPT, ORDER_AGENT_TOOLS, "order_agent"))
    graph.add_node("knowledge_agent", knowledge_agent)
    graph.add_node("chitchat", chitchat)
    graph.add_node("handoff", handoff)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", route_intent)
    graph.add_conditional_edges("order_agent", after_agent, agent_targets)
    graph.add_edge("knowledge_agent", "save_memory")
    graph.add_edge("chitchat", "save_memory")
    graph.add_edge("handoff", "save_memory")
    return graph.compile(checkpointer=checkpointer)

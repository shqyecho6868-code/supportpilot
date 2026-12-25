"""The agent team: who goes there, parallel work, proposals instead of changes, and partial failure."""

import asyncio
import json

import httpx
import pytest

from supportpilot.commerce.servers import Fault
from supportpilot.graph import team
from supportpilot.llm.base import LLMTurn
from supportpilot.llm.jev import Jev
from supportpilot.llm.rule_based import RuleBasedLLM
from tests.conftest import chat, confirm, query, stored_messages

HENRY = "cust_008"
COMPLAINT = "ORD-8001 and ORD-8002 never arrived, refund me. And why was I charged twice for ORD-8004?"
PROBLEMS = [
    {"problem": "ORD-8001 never arrived; wants a refund", "specialist": "logistics"},
    {"problem": "ORD-8002 never arrived; wants a refund", "specialist": "logistics"},
    {"problem": "Charged twice for ORD-8004", "specialist": "billing"},
]


def _calls(*calls):
    blocks = [
        {"type": "tool_use", "id": f"t_{n}_{i}", "name": n, "input": a} for i, (n, a) in enumerate(calls)
    ]
    return LLMTurn(blocks, "tool_use")


def _text(text):
    return LLMTurn([{"type": "text", "text": text}], "end_turn")


class TeamLLM(RuleBasedLLM):
    """Specialists look things up once and report; the lead requests both refunds, then answers."""

    def __init__(self, reply="All three are dealt with."):
        self.reply, self.lead_context, self.working, self.most_at_once = reply, None, 0, 0
        self.seen = {}

    async def structured(self, name, system, messages, schema, *, max_tokens=1024, main=False):
        return {"problems": PROBLEMS} if name == "team_plan" else None

    async def respond(
        self, system, messages, tools, on_text, *, system_suffix=None, name="respond", fast=False
    ):
        if not name.startswith("specialist_"):
            self.lead_context = system_suffix
            if len(messages) == 1 and "<reports>" in (system_suffix or ""):
                refunds = [("refund_order", {"order_id": o}) for o in ("ORD-8001", "ORD-8002")]
                return _calls(*refunds)
            on_text(self.reply)
            return _text(self.reply)
        self.working += 1
        self.most_at_once = max(self.most_at_once, self.working)
        await asyncio.sleep(0.05)
        self.working -= 1
        self.seen[name] = messages
        assert fast
        if len(messages) > 1:
            return _text(f"report of {name}")
        if name == "specialist_logistics":
            return _calls(
                ("track_shipment", {"order_id": "ORD-8001"}), ("refund_order", {"order_id": "ORD-8001"})
            )
        return _calls(("list_my_charges", {}))


@pytest.fixture
def jev(monkeypatch):
    """Jev behind a fake HTTP transport. ``jev.answers`` maps question ids to probabilities, or raises."""

    class Fake:
        answers = {"complex": 0.95}
        requests = []

    fake = Fake()
    fake.requests = []

    async def handle(request):
        fake.requests.append(json.loads(request.content))
        if isinstance(fake.answers, Exception):
            raise fake.answers
        questions = fake.requests[-1]["questions"]
        answers = {k: {"type": "noul", "noul": fake.answers.get(k, 0.9)} for k in questions}
        return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 100}})

    real = Jev.__init__
    monkeypatch.setattr(
        Jev, "__init__", lambda self, key, **kw: real(self, key, **kw, transport=httpx.MockTransport(handle))
    )
    return fake


async def _open(make_client, llm):
    return await make_client(llm=llm, agent_architecture="team", typesafe_api_key="test")


async def test_complex_complaint_from_plan_to_both_refunds(make_client, commerce, jev):
    llm = TeamLLM()
    client, _ = await _open(make_client, llm)
    turn = await chat(client, HENRY, COMPLAINT, session_id="s")
    assert llm.most_at_once == 2  # logistics and billing at the same time
    progress = [d["text"] for n, d in turn["events"] if n == "progress"]
    assert "3 things" in progress[0] and len(progress) == 3
    assert "report of specialist_billing" in llm.lead_context and "ORD-8002 never arrived" in llm.lead_context
    # The specialist's refund was only a proposal; the lead's are asked about one after the other.
    assert commerce.ledger.refunds() == [] and "Proposed: refund_order" in llm.lead_context
    first = turn["confirmation"]
    assert first["order_id"] == "ORD-8001"
    body = (await confirm(client, HENRY, first["thread_id"], "approve", first["action_id"])).json()
    second = body["confirmation"]
    assert body["status"] == "confirmation_required" and second["order_id"] == "ORD-8002"
    body = (await confirm(client, HENRY, first["thread_id"], "reject", second["action_id"])).json()
    assert body["reply"] == llm.reply
    assert [r["order_ref"] for r in commerce.ledger.refunds()] == ["ORD-8001"]
    [_, reply] = await stored_messages("s")
    assert [a.rsplit(" ", 1)[-1] for a in reply["actions"]][0] == "succeeded" and "declined" in reply[
        "actions"
    ][1]


async def test_specialists_cannot_change_anything(gateway, commerce):
    specialist = team.Specialist(TeamLLM(), gateway)
    report = await specialist.investigate("logistics", HENRY, COMPLAINT, [(1, "ORD-8001 is lost")])
    assert report.proposals == [{"tool": "refund_order", "args": {"order_id": "ORD-8001"}}]
    assert await query("SELECT 1 FROM action_requests") == [] and commerce.ledger.refunds() == []
    # Nor use a tool of someone else, even if the model names it.
    call = {"id": "x", "name": "create_ticket", "input": {"subject": "a", "description": "b"}}
    assert (await specialist._call(report, HENRY, call))["is_error"]
    assert await query("SELECT 1 FROM tickets") == []


async def test_one_specialist_failing_does_not_stop_the_others(make_client, commerce, jev, monkeypatch):
    class BillingDown(TeamLLM):
        async def respond(self, *args, name="respond", **kwargs):
            if name == "specialist_billing":
                raise RuntimeError("model is down")
            return await super().respond(*args, name=name, **kwargs)

    client, _ = await _open(make_client, BillingDown())
    first = (await chat(client, HENRY, COMPLAINT, session_id="s"))["confirmation"]
    body = (await confirm(client, HENRY, first["thread_id"], "approve")).json()
    body = (await confirm(client, HENRY, first["thread_id"], "approve")).json()
    assert len(commerce.ledger.refunds()) == 2
    # Said by code, whatever the lead writes.
    assert "Still open" in body["reply"] and "- Charged twice for ORD-8004" in body["reply"]


async def test_problem_the_reply_leaves_out_is_named(make_client, jev):
    jev.answers = {"complex": 0.95, "2": 0.05}
    client, _ = await _open(make_client, TeamLLM())
    first = (await chat(client, HENRY, COMPLAINT, session_id="s"))["confirmation"]
    await confirm(client, HENRY, first["thread_id"], "reject")
    body = (await confirm(client, HENRY, first["thread_id"], "reject")).json()
    assert body["reply"].endswith("- Charged twice for ORD-8004")


@pytest.mark.parametrize("answers", [{"complex": 0.2}, httpx.ConnectError("down"), httpx.ReadTimeout("slow")])
async def test_simple_question_or_no_jev_stays_with_the_single_agent(make_client, jev, answers):
    jev.answers = answers
    client, _ = await _open(make_client, RuleBasedLLM())
    turn = await chat(client, HENRY, "What is the status of ORD-8005?", session_id="s")
    assert turn["error"] is None and "ORD-8005 is shipped" in turn["reply"]
    assert not [n for n in turn["names"] if n == "progress"]


async def test_card_numbers_are_not_sent_to_jev(jev):
    await Jev("k").complexity("My card 4111 1111 1111 1111 was charged", [])
    assert "4111" not in json.dumps(jev.requests)


async def test_wrong_key_is_not_retried():
    calls = []

    async def refuse(request):
        calls.append(1)
        return httpx.Response(401)

    assert await Jev("bad", transport=httpx.MockTransport(refuse)).complexity("hi", []) is None
    assert len(calls) == 1


async def test_plan_that_fails_leaves_it_to_the_single_agent(make_client, jev):
    class NoPlan(RuleBasedLLM):
        async def structured(self, name, *args, **kwargs):
            if name == "team_plan":
                raise RuntimeError("model is down")
            return await super().structured(name, *args, **kwargs)

    client, _ = await _open(make_client, NoPlan())
    turn = await chat(client, HENRY, "What is the status of ORD-8005?", session_id="s")
    assert turn["error"] is None and "shipped" in turn["reply"]


async def test_new_lookups_show_only_the_customers_own_data(gateway):
    await query(
        "INSERT INTO tickets (id, customer_id, order_id, subject, description, created_at) "
        "VALUES ('TCK-0901', %s, 'ORD-8001', 'Lamp', 'x', now() - interval '6 days')",
        HENRY,
    )
    charges = json.loads((await gateway.call("list_my_charges", {}, user_id=HENRY)).content)["charges"]
    twice = [c for c in charges if c["order_id"] == "ORD-8004" and c["status"] == "captured"]
    assert len(twice) == 2 and {c["order_id"][:5] for c in charges} == {"ORD-8"}
    tickets = json.loads((await gateway.call("list_my_tickets", {}, user_id=HENRY)).content)["tickets"]
    assert [t["ticket_id"] for t in tickets] == ["TCK-0901"] and tickets[0]["days_ago"] == 6
    assert json.loads((await gateway.call("list_my_tickets", {}, user_id="cust_001")).content) == {
        "tickets": []
    }


async def test_provider_down_while_the_team_works(make_client, commerce, jev):
    commerce.faults.append(Fault("list_charges", "error_before", times=9))
    client, _ = await _open(make_client, TeamLLM())
    turn = await chat(client, HENRY, COMPLAINT, session_id="s")
    assert turn["error"] is None and turn["confirmation"]["order_id"] == "ORD-8001"


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_what_the_lead_did_itself_is_not_called_open(make_client, commerce, jev, decision):
    """Regression: both refunds were made, and the reply ended with "still open" for both of them."""

    class LogisticsDown(TeamLLM):
        async def respond(self, *args, name="respond", **kwargs):
            if name == "specialist_logistics":
                raise RuntimeError("model is down")
            return await super().respond(*args, name=name, **kwargs)

    client, _ = await _open(make_client, LogisticsDown())
    first = (await chat(client, HENRY, COMPLAINT, session_id="s"))["confirmation"]
    await confirm(client, HENRY, first["thread_id"], decision)
    body = (await confirm(client, HENRY, first["thread_id"], decision)).json()
    assert len(commerce.ledger.refunds()) == (2 if decision == "approve" else 0)
    assert "Still open" not in body["reply"]


@pytest.mark.parametrize("usage", [None, {"input_tokens": None}, "?", {"input_tokens": "many"}])
async def test_odd_usage_from_jev_does_not_raise(usage):
    async def handle(request):
        answers = {"complex": {"type": "noul", "noul": 0.1}}
        return httpx.Response(200, json={"answers": answers, "usage": usage})

    odd = Jev("k", transport=httpx.MockTransport(handle))
    assert await odd.complexity("hello", []) in (0.1, None)


async def test_card_numbers_in_problems_are_not_sent_to_jev(jev):
    await Jev("k").unanswered("Done.", ["Card 4111 1111 1111 1111 was charged twice"])
    assert "4111" not in json.dumps(jev.requests)

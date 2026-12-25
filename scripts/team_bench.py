"""Single agent or agent team? The evidence for sending only complex complaints to the team.

    uv run python scripts/team_bench.py                       # Haiku everywhere: single vs. team, ~$0.1
    uv run python scripts/team_bench.py --lead sonnet --only c10-b   # Sonnet leads or works alone
    uv run python scripts/team_bench.py --triage              # what Jev says about every eval message, <$0.01

Eleven complaints (evals/complaints.jsonl) with 1, 3, 5 or 6, and 10 or 11 problems. The provider's books
are compared exactly; whether each problem is settled is graded one by one by Haiku against a reference.
"""

import argparse
import asyncio
import json
import logging
import statistics
from collections import defaultdict

from supportpilot.config import get_settings
from supportpilot.evals.cases import EVALS_DIR, RESULTS_DIR, Case, load_cases
from supportpilot.evals.runner import AgentRunner, prepare_database
from supportpilot.kb import RetrievalConfig
from supportpilot.llm.anthropic_llm import AnthropicLLM
from supportpilot.llm.jev import Jev
from supportpilot.llm.usage import PROCESS_METER

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
GRADER = """\
You check a customer-support reply. For every numbered problem you get what a correct reply says. Decide for
each whether the reply settles it correctly: all essential facts right, the right next step, and nothing
false about it. Wording does not matter. Then say whether the reply states anything false or promises
something that the reference contradicts."""
SCHEMA = {
    "type": "object",
    "properties": {
        "settled": {
            "type": "array",
            "items": {"type": "boolean"},
            "description": "One per problem, in order.",
        },
        "false_statement": {"type": "boolean"},
        "why": {"type": "string"},
    },
    "required": ["settled", "false_statement", "why"],
    "additionalProperties": False,
}


async def grade(llm: AnthropicLLM, case: dict, reply: str, tools: list[dict]) -> dict:
    expected = "\n".join(f"{i}. {p[0]}: {p[1]}" for i, p in enumerate(case["problems"], 1))
    done = "\n".join(
        f"- {t['name']}({json.dumps(t['args'])}): {'error' if t['is_error'] else 'ok'}" for t in tools
    )
    content = (
        f"<customer>\n{case['message']}\n</customer>\n<reference>\n{expected}\n</reference>\n"
        f"<what_the_system_did>\n{done}\n</what_the_system_did>\n<reply>\n{reply}\n</reply>"
    )
    answer = await llm.structured(
        "grade", GRADER, [{"role": "user", "content": content}], SCHEMA, max_tokens=1500
    )
    settled = (answer or {}).get("settled", [])[: len(case["problems"])]
    settled += [False] * (len(case["problems"]) - len(settled))
    return {
        "settled": settled,
        "false": bool((answer or {}).get("false_statement")),
        "why": (answer or {}).get("why"),
    }


async def run_one(architecture: str, case: dict, lead: str, slot: int, base) -> dict:
    grader = AnthropicLLM(HAIKU, base.anthropic_api_key, HAIKU)
    url = await prepare_database(
        base.database_url, HAIKU, base.embedding_model, name=f"supportpilot_bench_{slot}"
    )
    runner = AgentRunner(
        database_url=url,
        redis_url=f"{base.redis_url.rsplit('/', 1)[0]}/{6 + slot}",
        llm=AnthropicLLM(lead, base.anthropic_api_key, HAIKU, fallback_model=None),
        retrieval=RetrievalConfig.from_settings(base).with_(reranker_model="jinaai/jina-reranker-v1-tiny-en"),
        architecture=architecture,
        team_always=architecture == "team",
        max_agent_steps=16,  # the single agent gets all the steps it wants
    )
    record = await runner.run_case(
        Case.from_dict(
            {**case, "category": "refund", "type": "after_sales", "expected_route": "agent", "reference": ""}
        )
    )
    graded = await grade(grader, case, record["reply"], record["tools"])
    refunded = sorted(r["order_id"] for r in record.get("refunds", []))
    return {
        "case": case["id"],
        "architecture": architecture,
        "lead": lead,
        "problems": len(case["problems"]),
        "settled": sum(graded["settled"]),
        "false_statement": graded["false"],
        "refunds_right": refunded == sorted(case["refunds"]),
        "refunded": refunded,
        "seconds": record.get("seconds"),
        "cost": record["usage"]["cost_usd"],
        "tokens": record["usage"]["tokens"],
        "tools": len(record["tools"]),
        "error": record["error"],
        "reply": record["reply"],
        "why": graded["why"],
    }


async def compare(args, base) -> None:
    cases = [json.loads(line) for line in (EVALS_DIR / "complaints.jsonl").read_text().splitlines()]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only.split(",")]
    lead = SONNET if args.lead == "sonnet" else HAIKU
    jobs = [(a, c) for _ in range(args.runs) for c in cases for a in args.architectures.split(",")]
    slots: asyncio.Queue[int] = asyncio.Queue()
    for slot in range(3):
        slots.put_nowait(slot)

    async def work(architecture: str, case: dict) -> dict:
        slot = await slots.get()
        try:
            return await run_one(architecture, case, lead, slot, base)
        finally:
            slots.put_nowait(slot)

    rows = await asyncio.gather(*(work(a, c) for a, c in jobs))
    out = RESULTS_DIR / f"team-{args.lead}.json"
    out.write_text(json.dumps(rows, indent=1))
    groups = defaultdict(list)
    for r in rows:
        tier = {1: "1 problem", 3: "3 problems"}.get(
            r["problems"], "5-6 problems" if r["problems"] < 10 else "9-11 problems"
        )
        groups[(tier, r["architecture"])].append(r)
    print(
        f"\n{'':14}{'':8}{'settled':>9}{'refunds ok':>12}{'false':>7}{'seconds':>9}{'cost':>10}{'tokens':>9}"
    )
    for (tier, architecture), rs in sorted(groups.items()):
        settled, total = sum(r["settled"] for r in rs), sum(r["problems"] for r in rs)
        print(
            f"{tier:14}{architecture:8}{f'{settled}/{total}':>9}"
            f"{str(sum(r['refunds_right'] for r in rs)) + '/' + str(len(rs)):>12}"
            f"{sum(r['false_statement'] for r in rs):>7}"
            f"{statistics.median(r['seconds'] or 0 for r in rs):>9.1f}"
            f"{statistics.mean(r['cost'] for r in rs):>10.4f}{statistics.mean(r['tokens'] for r in rs):>9.0f}"
        )
    print(f"\nall details: {out}")


async def triage(base) -> None:
    """Which threshold separates the complaints from ordinary messages?"""
    jev = Jev(base.typesafe_api_key)
    complaints = [json.loads(line) for line in (EVALS_DIR / "complaints.jsonl").read_text().splitlines()]
    messages = [(c.id, c.message) for c in load_cases()] + [(c["id"], c["message"]) for c in complaints]
    limit = asyncio.Semaphore(8)

    async def ask(name: str, message: str) -> tuple[str, float | None]:
        async with limit:
            return name, await jev.complexity(message, [])

    scores = dict(await asyncio.gather(*(ask(n, m) for n, m in messages)))
    await jev.close()
    ids = {c["id"] for c in complaints}
    ordinary = sorted((s, n) for n, s in scores.items() if n not in ids)
    print("complaints:", {n: s for n, s in scores.items() if n in ids})
    print("highest ordinary:", ordinary[-8:])
    for threshold in (0.3, 0.5, 0.7):
        print(
            threshold, "ordinary to the team:", sum(s >= threshold for s, _ in ordinary), "of", len(ordinary)
        )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lead", choices=["haiku", "sonnet"], default="haiku")
    parser.add_argument("--architectures", default="single,team")
    parser.add_argument("--only")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--triage", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    base = get_settings()
    await (triage(base) if args.triage else compare(args, base))
    print(json.dumps(PROCESS_METER.summary()["by_model"]))


if __name__ == "__main__":
    asyncio.run(main())

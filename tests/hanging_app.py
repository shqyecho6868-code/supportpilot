"""The real app with a model that never answers once an address change has run (see test_restart.py)."""

import asyncio

from supportpilot.api.app import create_app as real_app
from supportpilot.llm.rule_based import RuleBasedLLM


class Hangs(RuleBasedLLM):
    async def respond(self, system, messages, *args, **kwargs):
        if "replayed" in str(messages[-1]["content"]):  # only the result of a change says that
            await asyncio.sleep(3600)
        return await super().respond(system, messages, *args, **kwargs)


def create_app():
    return real_app(llm=Hangs())

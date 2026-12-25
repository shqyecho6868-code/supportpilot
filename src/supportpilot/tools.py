"""Bridge between the agent and the MCP server.

The gateway is the only place tool calls are executed. It:
  * runs only tools registered in ``TOOLS``: a tool nobody has classified is refused and never shown to
    the model, so adding one to the MCP server does not make it usable by accident,
  * refuses to run a tool that changes something without an idempotency key, which only the executor
    (``executor.py``) hands out,
  * injects the authenticated user id into MCP request ``_meta``,
  * hides orchestrator-owned parameters (the idempotency key) from the model,
  * limits how long a call may take,
  * screens every result with the prompt-injection guard,
  * records every call as a Langfuse tool observation.
"""

import asyncio
import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from mcp import Client
from mcp.server.mcpserver import MCPServer

from supportpilot.guard import screen_tool_result
from supportpilot.mcp_server import IDEMPOTENCY_KEY_PARAM, USER_ID_META_KEY
from supportpilot.observability import get_tracer


@dataclass(frozen=True)
class ToolSpec:
    """``read`` runs at once. ``write`` changes something harmless and runs without asking. ``confirm``
    runs only after the customer agreed. Both kinds of change go through the executor."""

    risk: Literal["read", "write", "confirm"]
    timeout_seconds: float = 15.0  # longer than the calls to other servers a tool makes itself


TOOLS: dict[str, ToolSpec] = {
    "get_order": ToolSpec("read"),
    "list_my_orders": ToolSpec("read"),
    "track_shipment": ToolSpec("read"),
    "get_refund_status": ToolSpec("read"),
    "list_my_charges": ToolSpec("read"),
    "list_my_tickets": ToolSpec("read"),
    "search_policy": ToolSpec("read", timeout_seconds=60),  # reranks on the CPU
    "create_ticket": ToolSpec("write"),
    "report_missing_delivery": ToolSpec("write"),
    "update_address": ToolSpec("confirm"),
    "refund_order": ToolSpec("confirm"),
}

# Tools that change customer data. The graph pauses for confirmation before running them.
CONFIRMATION_REQUIRED = frozenset(name for name, spec in TOOLS.items() if spec.risk == "confirm")

# search_policy is called by the knowledge agent itself (single-shot retrieval), so the order agent does
# not see it. The single-agent architecture gives one agent every tool.
SINGLE_AGENT_TOOLS = frozenset(TOOLS)
ORDER_AGENT_TOOLS = SINGLE_AGENT_TOOLS - {"search_policy"}


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool
    # Injection-guard pattern names that matched the raw result (empty if clean).
    injection_flags: tuple[str, ...] = field(default=())
    crashed: bool = False  # the tool broke down, instead of refusing for a reason it gave

    def as_dict(self) -> dict[str, Any]:
        try:
            return {"data": json.loads(self.content), "is_error": self.is_error}
        except json.JSONDecodeError:
            return {"data": self.content, "is_error": self.is_error}


def _without_key(schema: dict[str, Any]) -> dict[str, Any]:
    """The input schema without the parameter the executor fills in."""
    schema = copy.deepcopy(schema)
    schema.pop("title", None)
    schema.get("properties", {}).pop(IDEMPOTENCY_KEY_PARAM, None)
    if "required" in schema:
        schema["required"] = [r for r in schema["required"] if r != IDEMPOTENCY_KEY_PARAM]
    return schema


class ToolGateway:
    def __init__(self, server: MCPServer, *, guard: bool = True):
        self._server = server
        self._guard = guard
        self._model_tools: list[dict[str, Any]] | None = None

    async def model_tools(self, names: frozenset[str] | None = None) -> list[dict[str, Any]]:
        """Tool definitions in Anthropic Messages API format, derived from the MCP server.

        ``names`` restricts the list to those tools (order is kept stable for prompt caching).
        """
        tools = await self._all_model_tools()
        return tools if names is None else [t for t in tools if t["name"] in names]

    async def _all_model_tools(self) -> list[dict[str, Any]]:
        if self._model_tools is None:
            async with Client(self._server) as client:
                listed = await client.list_tools()
            self._model_tools = [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": _without_key(tool.input_schema),
                }
                for tool in sorted(listed.tools, key=lambda t: t.name)  # stable order keeps prompt cache warm
                if tool.name in TOOLS
            ]
        return self._model_tools

    async def call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_id: str,
        idempotency_key: str | None = None,
    ) -> ToolResult:
        """Run a tool. Raises TimeoutError for a change that took too long: it may have been made."""
        spec = TOOLS.get(name)
        if spec is None:
            return ToolResult(f"There is no tool called {name}.", is_error=True)
        # Drop anything the model tried to pass for the executor's parameter (or a user id).
        args = {k: v for k, v in arguments.items() if k not in (IDEMPOTENCY_KEY_PARAM, "user_id")}
        if spec.risk != "read":
            if not idempotency_key:
                raise ValueError(f"{name} changes something and requires an idempotency key")
            args[IDEMPOTENCY_KEY_PARAM] = idempotency_key

        with get_tracer().span(f"tool:{name}", as_type="tool", input=args) as obs:
            started = time.monotonic()
            try:
                async with asyncio.timeout(spec.timeout_seconds), Client(self._server) as client:
                    result = await client.call_tool(name, args, meta={USER_ID_META_KEY: user_id})
            except TimeoutError:
                obs.update(level="ERROR", metadata={"timeout": True})
                if spec.risk != "read":
                    raise
                return ToolResult(f"{name} took too long. Try again later.", is_error=True)
            text = "\n".join(getattr(block, "text", "") for block in result.content)
            flags: tuple[str, ...] = ()
            if self._guard and not result.is_error:
                text, verdict = screen_tool_result(name, text)
                flags = verdict.matches
            obs.update(
                output=text[:8000],
                level="ERROR" if result.is_error else ("WARNING" if flags else None),
                metadata={
                    "is_error": bool(result.is_error),
                    "injection_flags": list(flags),
                    "seconds": round(time.monotonic() - started, 3),
                },
            )
        return ToolResult(
            content=text,
            is_error=bool(result.is_error),
            injection_flags=flags,
            # MCP reports a refusal as "Error executing tool x: reason" and hides the reason of a crash.
            crashed=bool(result.is_error) and text.strip() == f"Error executing tool {name}",
        )

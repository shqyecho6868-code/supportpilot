"""Calls to MCP servers in other processes: a time limit on every call, and an honest error.

The one thing a caller must know after a failed call is whether the server may have acted on it.
``RemoteError.sent`` is False only if the connection was never established; from the moment the call is
handed to the transport it is True, whatever happens next. Only calls that change nothing are repeated.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from mcp import Client
from mcp.server.mcpserver import MCPServer

from supportpilot.observability import get_tracer

log = logging.getLogger(__name__)


class RemoteError(Exception):
    def __init__(self, server: str, tool: str, *, sent: bool, reason: str):
        super().__init__(f"{server}.{tool}: {reason} ({'sent' if sent else 'not sent'})")
        self.sent = sent


class RemoteServer:
    def __init__(
        self, name: str, target: str | MCPServer, *, timeout_seconds: float = 5.0, read_retries: int = 1
    ):
        """``target``: the URL of a Streamable HTTP endpoint, or a server object (tests, evals)."""
        self.name = name
        self._target = target
        self._timeout = timeout_seconds
        self._retries = read_retries

    async def read(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self._retries + 1):
            try:
                return await self._call(tool, args)
            except RemoteError:
                if attempt == self._retries:
                    raise
        raise AssertionError("unreachable")

    async def write(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Never repeated here: after a failure only the caller can decide what is safe."""
        return await self._call(tool, args)

    async def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        sent, result = False, None
        with get_tracer().span(f"{self.name}:{tool}", as_type="tool", input=args) as obs:
            started = time.monotonic()
            try:
                async with asyncio.timeout(self._timeout), Client(self._target) as client:
                    sent = True
                    result = await client.call_tool(tool, args)
            except Exception as exc:  # noqa: BLE001 - whatever broke, the caller needs ``sent``
                # An answer that arrived counts, even if closing the connection failed afterwards.
                if result is None:
                    obs.update(level="ERROR", metadata={"sent": sent})
                    raise RemoteError(self.name, tool, sent=sent, reason=type(exc).__name__) from exc
            text = "".join(getattr(block, "text", "") for block in result.content)
            obs.update(output=text[:2000], metadata={"seconds": round(time.monotonic() - started, 3)})
        if result.is_error:
            raise RemoteError(self.name, tool, sent=True, reason="the server reported an error")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RemoteError(self.name, tool, sent=True, reason="unreadable answer") from exc


@dataclass(frozen=True)
class RemoteServers:
    payments: RemoteServer
    carrier: RemoteServer

    @classmethod
    def at(cls, base_url: str, *, timeout_seconds: float) -> "RemoteServers":
        base = base_url.rstrip("/")
        return cls(
            payments=RemoteServer("payments", f"{base}/payments/mcp", timeout_seconds=timeout_seconds),
            carrier=RemoteServer("carrier", f"{base}/carrier/mcp", timeout_seconds=timeout_seconds),
        )

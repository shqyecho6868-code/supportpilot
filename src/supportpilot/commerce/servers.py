"""The two MCP servers (payments, carrier) and the faults that can be injected into their tools."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, get_args

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from supportpilot.commerce.ledger import Ledger, track
from supportpilot.remote import RemoteServer, RemoteServers

FaultMode = Literal[
    "error_before",  # breaks off before doing anything
    "error_after",  # does it, then breaks off
    "hang_before",  # never does it, never answers
    "hang_after",  # does it, never answers
    "late",  # does it only after ``seconds``, long after the caller has given up
    "slow",  # does it and answers, after ``seconds``
    "decline",  # refuses: a clear answer
]
FAULT_MODES = get_args(FaultMode)
FOREVER = 3600.0


@dataclass
class Fault:
    tool: str
    mode: FaultMode
    times: int = 1
    seconds: float = 0


@dataclass
class Commerce:
    """The provider's state, shared by its MCP servers and the control API."""

    ledger: Ledger
    faults: list[Fault] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)  # tool names in order of arrival, for tests
    _late: set[asyncio.Task] = field(default_factory=set)

    def reset(self) -> None:
        self.faults.clear()
        self.calls.clear()
        self.ledger.reset()

    def _take(self, tool: str) -> Fault | None:
        for fault in self.faults:
            if fault.tool == tool:
                fault.times -= 1
                if fault.times <= 0:
                    self.faults.remove(fault)
                return fault
        return None

    async def run(
        self,
        tool: str,
        do: Callable[[], dict[str, Any]],
        decline: Callable[[], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.calls.append(tool)
        fault = self._take(tool)
        if fault is None:
            return do()
        match fault.mode:
            case "decline":
                return decline() if decline else do()
            case "error_before":
                raise RuntimeError("injected fault")
            case "error_after":
                do()
                raise RuntimeError("injected fault")
            case "hang_before":
                await asyncio.sleep(FOREVER)
            case "hang_after":
                do()
                await asyncio.sleep(FOREVER)
            case "slow":
                await asyncio.sleep(fault.seconds)
            case "late":

                async def later() -> None:  # on its own, so it outlives the caller's connection
                    await asyncio.sleep(fault.seconds)
                    do()

                task = asyncio.create_task(later())
                self._late.add(task)
                task.add_done_callback(self._late.discard)
                await asyncio.sleep(FOREVER)
        return do()


def build_payments_server(commerce: Commerce) -> MCPServer:
    server = MCPServer(
        "payments", instructions="Captured payments and refunds. Internal: no customer access."
    )

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def get_payment(
        order_ref: Annotated[str, Field(description="The merchant's order number.")],
    ) -> dict[str, Any]:
        """The captured payment of an order: amount, method and how much was refunded already."""
        payment = await _read(commerce, "get_payment", lambda: commerce.ledger.payment(order_ref))
        return {"payment": payment}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def list_charges(
        order_refs: Annotated[list[str], Field(description="The merchant's order numbers.")],
    ) -> dict[str, Any]:
        """Every charge and authorization for these orders."""
        return {"charges": await _read(commerce, "list_charges", lambda: commerce.ledger.charges(order_refs))}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True))
    async def create_refund(
        payment_id: Annotated[str, Field(description="The payment to refund.")],
        amount_cents: Annotated[int, Field(gt=0, description="Amount in cents.")],
        idempotency_key: Annotated[str, Field(min_length=1, description="Repeating a key refunds once.")],
    ) -> dict[str, Any]:
        """Send money back to the original payment method."""
        request = (payment_id, amount_cents, idempotency_key)
        return await commerce.run(
            "create_refund",
            lambda: commerce.ledger.create_refund(*request),
            lambda: commerce.ledger.create_refund(*request, decline="declined_by_provider"),
        )

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def get_refund(
        idempotency_key: Annotated[str, Field(description="The key the refund was requested with.")],
    ) -> dict[str, Any]:
        """The refund made with this key, or null if there is none (yet)."""
        refund = await _read(commerce, "get_refund", lambda: commerce.ledger.refund(idempotency_key))
        return {"refund": refund}

    return server


def build_carrier_server(commerce: Commerce) -> MCPServer:
    server = MCPServer("carrier", instructions="Shipment tracking.")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def track_package(
        tracking_number: Annotated[str, Field(description="The carrier's tracking number.")],
    ) -> dict[str, Any]:
        """Where a package is: status, last movement, expected delivery and all scans."""
        return {"shipment": await _read(commerce, "track_package", lambda: track(tracking_number))}

    return server


async def _read(commerce: Commerce, tool: str, get: Callable[[], dict[str, Any] | None]):
    return (await commerce.run(tool, lambda: {"value": get()})).get("value")


def in_process(*, timeout_seconds: float = 5.0) -> tuple[Commerce, RemoteServers]:
    """A provider of its own inside this process, for tests, evals and benchmarks."""
    commerce = Commerce(Ledger())
    return commerce, RemoteServers(
        payments=RemoteServer("payments", build_payments_server(commerce), timeout_seconds=timeout_seconds),
        carrier=RemoteServer("carrier", build_carrier_server(commerce), timeout_seconds=timeout_seconds),
    )

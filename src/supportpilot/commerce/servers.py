"""The two MCP servers (payments, carrier) and the faults that can be injected into their tools."""

import asyncio
from collections.abc import Awaitable, Callable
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
# What the carrier says about a missing package: (text, final, liable), one after the other.
REPLIES: dict[str, list[tuple[str, bool, bool]]] = {
    "794600000903": [
        ("Hello, our driver left the parcel at the front desk around 2 pm. It was signed for by "
         "a J. Lee. Regards, FedEx Claims", False, False),
        ("We talked to the driver again. The parcel was handed in at 90 Market St by mistake, not at 900. We "
         "could not get it back. This one is on us, please settle it with your customer.", True, True),
    ],
    "default": [
        ("Our records show a delivery at the door with a photo. Does the customer know the house in the "
         "picture (white door, number 742)?", False, False),
        ("GPS and photo match the address on the label. We consider this parcel delivered and close the "
         "investigation.", True, False),
    ],
}  # fmt: skip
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
    reply_seconds: float | None = None  # answer investigations by itself after this time; None: never
    webhook: Callable[[dict[str, Any]], Awaitable[None]] | None = None  # tell the store about a reply
    _late: set[asyncio.Task] = field(default_factory=set)

    def schedule_reply(self, tracking_number: str) -> None:
        if self.reply_seconds is not None:
            self._spawn(self._reply_later(tracking_number))

    async def _reply_later(self, tracking_number: str) -> None:
        await asyncio.sleep(self.reply_seconds or 0)
        found = self.ledger.investigation(tracking_number)
        sent = sum(m["sender"] == "carrier" for m in found["messages"])
        asked = sum(m["sender"] == "store" for m in found["messages"])
        script = REPLIES.get(tracking_number, REPLIES["default"])
        if sent < min(asked, len(script)):  # one reply per message of the store
            await self.reply(tracking_number, *script[sent])

    async def reply(self, tracking_number: str, text: str, final: bool = False, liable: bool = False) -> None:
        """The carrier answers. The webhook only says that there is something new: what it is has to be
        fetched, so a forged, repeated or late call cannot put words into the carrier's mouth."""
        message_id = self.ledger.carrier_reply(tracking_number, text, final=final, liable=liable)
        if self.webhook:
            await self.webhook({"event_id": f"evt_{message_id}", "tracking_number": tracking_number})

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._late.add(task)
        task.add_done_callback(self._late.discard)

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

                self._spawn(later())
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

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    async def write_to_investigation(
        tracking_number: Annotated[str, Field(description="The package that is missing.")],
        text: Annotated[str, Field(description="What the store wants to know or can tell.")],
        idempotency_key: Annotated[str, Field(min_length=1, description="Repeating a key writes once.")],
    ) -> dict[str, Any]:
        """Open an investigation about a delivered package that did not arrive, or add to an open one. The
        carrier answers later, in its own words, and calls the store's webhook."""

        def write() -> dict[str, Any]:
            found = commerce.ledger.write_to_carrier(tracking_number, text, idempotency_key)
            commerce.schedule_reply(tracking_number)
            return found

        return {"investigation": await commerce.run("write_to_investigation", write)}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def get_investigation(
        tracking_number: Annotated[str, Field(description="The package under investigation.")],
    ) -> dict[str, Any]:
        """Status, all messages so far, and whether the carrier accepts liability."""
        found = await _read(
            commerce, "get_investigation", lambda: commerce.ledger.investigation(tracking_number)
        )
        return {"investigation": found}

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

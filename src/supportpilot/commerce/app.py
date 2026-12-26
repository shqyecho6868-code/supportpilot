"""The commerce process: both MCP servers over Streamable HTTP, plus a control API for demos and tests.

uv run supportpilot-commerce                 # http://localhost:8100/{payments,carrier}/mcp

GET  /refunds        every refund in the provider's books
POST /faults         {"tool": "create_refund", "mode": "hang_after", "times": 1}
DELETE /faults       remove them
POST /carrier/reply  {"tracking_number": "...", "text": "...", "final": false, "liable": false}
POST /reset          forget all refunds and investigations
"""

import json
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from supportpilot.commerce.ledger import Ledger
from supportpilot.commerce.servers import Commerce, Fault, build_carrier_server, build_payments_server
from supportpilot.webhooks import sign

log = logging.getLogger(__name__)


class CarrierReply(BaseModel):
    tracking_number: str
    text: str
    final: bool = False
    liable: bool = False


async def call_webhook(event: dict[str, str]) -> None:
    """Tell the store that there is news. Twice on purpose: real webhooks repeat themselves. If the store
    does not answer, it finds out by itself later."""
    body = json.dumps(event).encode()
    url = os.getenv("STORE_WEBHOOK_URL", "http://localhost:8000/webhooks/carrier")
    headers = {"X-Signature": sign(os.getenv("WEBHOOK_SECRET", "dev-secret"), body)}
    async with httpx.AsyncClient(timeout=5) as client:
        for _ in range(2):
            try:
                await client.post(url, content=body, headers=headers)
            except httpx.HTTPError as exc:
                log.warning("the store's webhook did not answer: %s", type(exc).__name__)


def create_app(path: str | None = None) -> Starlette:
    commerce = Commerce(
        Ledger(path or os.getenv("COMMERCE_DB", ":memory:")),
        reply_seconds=float(os.getenv("CARRIER_REPLY_SECONDS", "20")),
        webhook=call_webhook,
    )
    # Only reachable from this machine and the compose network, by names the default check rejects.
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    mcp_apps = [
        server.streamable_http_app(
            streamable_http_path=f"/{name}/mcp",
            stateless_http=True,
            json_response=True,
            transport_security=security,
        )
        for name, server in (
            ("payments", build_payments_server(commerce)),
            ("carrier", build_carrier_server(commerce)),
        )
    ]

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        async with AsyncExitStack() as stack:
            for app in mcp_apps:
                await stack.enter_async_context(app.router.lifespan_context(app))
            yield

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def refunds(_request: Request) -> JSONResponse:
        return JSONResponse({"refunds": commerce.ledger.refunds()})

    async def faults(request: Request) -> JSONResponse:
        if request.method == "DELETE":
            commerce.faults.clear()
        elif request.method == "POST":
            try:
                commerce.faults.append(TypeAdapter(Fault).validate_json(await request.body()))
            except ValidationError as exc:
                return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        return JSONResponse({"faults": [vars(f) for f in commerce.faults]})

    async def carrier_reply(request: Request) -> JSONResponse:
        """Play the carrier by hand (CARRIER_REPLY_SECONDS decides how fast it answers by itself)."""
        try:
            body = CarrierReply.model_validate_json(await request.body())
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)
        await commerce.reply(**body.model_dump())
        return JSONResponse({"status": "ok"})

    async def reset(_request: Request) -> JSONResponse:
        commerce.reset()
        return JSONResponse({"status": "ok"})

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/health", health),
            Route("/refunds", refunds),
            Route("/faults", faults, methods=["GET", "POST", "DELETE"]),
            Route("/carrier/reply", carrier_reply, methods=["POST"]),
            Route("/reset", reset, methods=["POST"]),
            *(route for app in mcp_apps for route in app.routes),
        ],
    )


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=os.getenv("COMMERCE_HOST", "127.0.0.1"), port=8100)


if __name__ == "__main__":
    main()

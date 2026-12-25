"""The commerce process: both MCP servers over Streamable HTTP, plus a control API for demos and tests.

uv run supportpilot-commerce                 # http://localhost:8100/{payments,carrier}/mcp

GET  /refunds        every refund in the provider's books
POST /faults         {"tool": "create_refund", "mode": "hang_after", "times": 1}
DELETE /faults       remove them
POST /reset          forget all refunds
"""

import os
from contextlib import AsyncExitStack, asynccontextmanager

from mcp.server.transport_security import TransportSecuritySettings
from pydantic import TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from supportpilot.commerce.ledger import Ledger
from supportpilot.commerce.servers import Commerce, Fault, build_carrier_server, build_payments_server


def create_app(path: str | None = None) -> Starlette:
    commerce = Commerce(Ledger(path or os.getenv("COMMERCE_DB", ":memory:")))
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

    async def reset(_request: Request) -> JSONResponse:
        commerce.reset()
        return JSONResponse({"status": "ok"})

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/health", health),
            Route("/refunds", refunds),
            Route("/faults", faults, methods=["GET", "POST", "DELETE"]),
            Route("/reset", reset, methods=["POST"]),
            *(route for app in mcp_apps for route in app.routes),
        ],
    )


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=os.getenv("COMMERCE_HOST", "127.0.0.1"), port=8100)


if __name__ == "__main__":
    main()

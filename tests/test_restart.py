"""Verification 3: a turn paused for confirmation survives a server restart.

Runs the real app under uvicorn in a subprocess, kills it with SIGKILL while the
turn is waiting for confirmation, starts a brand-new process, and confirms.
The only thing connecting the two processes is the Postgres checkpoint.
"""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from redis.asyncio import Redis

from tests.conftest import (
    ALICE,
    JWT_SECRET,
    TEST_DATABASE_URL,
    TEST_REDIS_URL,
    bearer,
    fetch_order,
    parse_sse,
)

ROOT = Path(__file__).resolve().parents[1]
CHANGE = "Please change the shipping address of ORD-1001 to 500 Market St, San Francisco, CA 94105, US"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, port: int, llm_provider: str = "rule_based"):
        self.app = "supportpilot.api.app:create_app"
        self.env: dict[str, str] = {}
        self.port = port
        self.llm_provider = llm_provider
        self.url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        env = {
            **os.environ,
            "DATABASE_URL": TEST_DATABASE_URL,
            "REDIS_URL": TEST_REDIS_URL,
            "LLM_PROVIDER": self.llm_provider,
            "LANGFUSE_ENABLED": "false",
            "JWT_SECRET": JWT_SECRET,
            "DEMO_DATA": "false",
            "LONG_TERM_MEMORY": "false",
            **self.env,
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", self.app, "--factory",
             "--host", "127.0.0.1", "--port", str(self.port)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{self.url}/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        self.kill()
        raise RuntimeError("server did not become healthy")

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL)  # a crash, not a graceful shutdown
            self.proc.wait(timeout=10)


async def _post(server: Server, path: str, **kwargs) -> httpx.Response:
    # A fresh client per call: pooled connections would point at a killed process.
    async with httpx.AsyncClient(base_url=server.url) as client:
        return await client.post(path, **kwargs)


async def _get(server: Server, path: str) -> httpx.Response:
    async with httpx.AsyncClient(base_url=server.url, timeout=1) as client:
        return await client.get(path)


@pytest.fixture
def server(clean_state) -> Iterator[Server]:
    srv = Server(_free_port())
    yield srv
    srv.kill()


async def test_pending_confirmation_survives_restart(server):
    before = await fetch_order("ORD-1001")

    server.start()
    first_pid = server.proc.pid
    resp = await _post(server, "/chat", json={"message": CHANGE}, headers=bearer(ALICE), timeout=30)
    events = dict(parse_sse(resp.text))
    question = events["confirmation_required"]
    answer = {"thread_id": question["thread_id"], "action_id": question["action_id"], "decision": "approve"}

    server.kill()
    with pytest.raises(httpx.ConnectError):
        await _get(server, "/health")
    assert await fetch_order("ORD-1001") == before

    server.start()
    assert server.proc.pid != first_pid
    resp = await _post(
        server,
        "/confirm",
        json=answer,
        headers=bearer(ALICE),
        timeout=30,
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "completed"
    row = await fetch_order("ORD-1001")
    assert row["address"]["city"] == "San Francisco"
    assert row["address_events"] == 1

    # And after yet another restart, the finished turn cannot be confirmed again.
    server.kill()
    server.start()
    resp = await _post(
        server,
        "/confirm",
        json=answer,
        headers=bearer(ALICE),
        timeout=30,
    )
    assert resp.status_code == 409
    assert (await fetch_order("ORD-1001"))["address_events"] == 1


async def test_change_made_just_before_a_crash_is_not_reported_as_undone(server):
    """Regression: the history went on saying "it has NOT been applied", and so did the memory."""
    alice = bearer(ALICE)
    server.app = "tests.hanging_app:create_app"
    server.start()
    body = {"message": CHANGE, "session_id": "s-crash"}
    resp = await _post(server, "/chat", json=body, headers=alice, timeout=30)
    question = dict(parse_sse(resp.text))["confirmation_required"]
    thread_id = question["thread_id"]
    answer = {"thread_id": thread_id, "action_id": question["action_id"], "decision": "approve"}
    approve = {"json": answer, "headers": alice}
    with pytest.raises(httpx.ReadTimeout):  # the change is made; the answer never comes
        await _post(server, "/confirm", **approve, timeout=3)
    server.kill()
    assert (await fetch_order("ORD-1001"))["address_events"] == 1

    server.app = "supportpilot.api.app:create_app"
    server.start()
    async with httpx.AsyncClient(base_url=server.url, headers=alice) as client:
        [_, reply] = (await client.get("/sessions/s-crash/messages")).json()["messages"]
    assert "shipping address was changed" in reply["content"]
    assert reply["actions"][-1].endswith("succeeded")

    async with Redis.from_url(TEST_REDIS_URL) as redis:
        await redis.delete(f"sp:lock:confirm:{thread_id}")  # held by the dead process for two minutes
    again = await _post(server, "/confirm", **approve, timeout=30)
    assert again.status_code == 200 and "was changed" in again.json()["reply"]
    assert (await fetch_order("ORD-1001"))["address_events"] == 1


@pytest.fixture
def commerce_process(tmp_path) -> Iterator[str]:
    """The payment provider and carrier as a real process, reached over HTTP."""
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "supportpilot.commerce.app:create_app", "--factory",
         "--port", str(port)],
        cwd=ROOT, env={**os.environ, "COMMERCE_DB": str(tmp_path / "books.db")},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    yield url
    proc.kill()
    proc.wait(timeout=10)


@pytest.mark.parametrize("moment", ["while waiting for the provider", "after the timeout"])
async def test_refund_survives_kill_9(server, commerce_process, moment):
    """The provider made the refund, its answer was lost, our process was killed: still one refund, and the
    customer is told the truth before and after."""
    frank = bearer("cust_006")
    timeout = "20" if moment.startswith("while") else "1"
    server.env = {
        "COMMERCE_URL": commerce_process,
        "COMMERCE_TIMEOUT_SECONDS": timeout,
        "ACTION_LEASE_SECONDS": "1",
    }
    server.start()
    body = {"message": "Please refund ORD-6001", "session_id": "s"}
    resp = await _post(server, "/chat", json=body, headers=frank, timeout=30)
    question = dict(parse_sse(resp.text))["confirmation_required"]
    async with httpx.AsyncClient(base_url=commerce_process) as provider:
        await provider.post("/faults", json={"tool": "create_refund", "mode": "hang_after"})
        approve = {
            "thread_id": question["thread_id"],
            "action_id": question["action_id"],
            "decision": "approve",
        }
        try:
            resp = await _post(server, "/confirm", json=approve, headers=frank, timeout=3)
            assert "being checked" in resp.json()["reply"]
        except httpx.ReadTimeout:
            assert timeout == "20"
        server.kill()

        server.start()
        async with httpx.AsyncClient(base_url=server.url, headers=frank) as client:
            for _ in range(100):
                [action] = (await client.get("/actions")).json()["actions"]
                if action["status"] == "succeeded":
                    break
                await asyncio.sleep(0.1)
            assert action["status"] == "succeeded"
            await asyncio.sleep(0.2)
            [_, reply] = (await client.get("/sessions/s/messages")).json()["messages"]
        assert reply["actions"] == ["refund_order(order_id=ORD-6001) succeeded"], reply
        [refund] = (await provider.get("/refunds")).json()["refunds"]
        assert (refund["order_ref"], refund["amount_cents"]) == ("ORD-6001", 3198)
        assert refund["idempotency_key"] == action["id"]

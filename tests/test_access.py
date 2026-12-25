"""Who sees what: signed tokens, and row-level security behind the queries."""

import base64
import json

import httpx
import jwt
import psycopg
import pytest

from supportpilot.auth import issue
from supportpilot.client import DemoLogin
from supportpilot.db import as_customer
from tests.conftest import ALICE, BOB, JWT_SECRET, bearer, chat, query

OWNED = {"customers": "id", "orders": "customer_id", "tickets": "customer_id"}  # the others: user_id


async def test_queries_without_a_where_see_only_the_customers_rows(client, pool):
    for user in (ALICE, BOB):
        await chat(client, user, "I want to talk to a human", session_id=f"s-{user}")
        await query("INSERT INTO notifications (user_id, text) VALUES (%s, 'hello')", user)
    for table in ("customers", "orders", "tickets", "conversations", "messages", "action_requests",
                  "idempotency_keys", "notifications"):  # fmt: skip
        owner = OWNED.get(table, "user_id")
        everyone = {r["owner"] for r in await query(f"SELECT DISTINCT {owner} AS owner FROM {table}")}
        assert {ALICE, BOB} <= everyone, table
        async with as_customer(pool, ALICE) as conn:
            rows = await (await conn.execute(f"SELECT {owner} AS owner FROM {table}")).fetchall()
        assert rows and {r["owner"] for r in rows} == {ALICE}, table


async def test_changes_without_a_where_touch_only_the_customers_rows(pool, clean_state):
    async with as_customer(pool, ALICE) as conn:
        await conn.execute("UPDATE orders SET updated_at = '2000-01-01'")
    touched = await query("SELECT DISTINCT customer_id FROM orders WHERE updated_at = '2000-01-01'")
    assert [r["customer_id"] for r in touched] == [ALICE]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO tickets (id, customer_id, subject, description) VALUES ('T', 'cust_002', 'a', 'b')",
        "UPDATE orders SET total_cents = 0",
        "UPDATE action_requests SET status = 'succeeded'",
        "UPDATE cases SET outcome = 'refunded'",
        "DELETE FROM messages",
        "SELECT * FROM checkpoints",
        "SELECT * FROM staff",
    ],
)
async def test_what_a_customers_request_can_never_do(client, pool, statement):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        async with as_customer(pool, ALICE) as conn:
            await conn.execute(statement)


async def test_the_role_ends_with_the_transaction(pool):
    async with as_customer(pool, ALICE) as conn:
        pass
    async with pool.connection() as conn:
        row = await (await conn.execute("SELECT count(DISTINCT customer_id) AS n FROM orders")).fetchone()
    assert row["n"] > 1
    async with pool.connection() as conn, conn.transaction():  # the role, but nobody signed in
        await conn.execute("SET LOCAL ROLE supportpilot_customer")
        assert await (await conn.execute("SELECT 1 FROM orders")).fetchone() is None


async def test_no_table_with_customer_data_is_left_open(client):
    """A new table with a customer's id needs a policy, or this fails."""
    unprotected = await query(
        "SELECT DISTINCT c.relname FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid "
        "WHERE c.relkind = 'r' AND c.relnamespace = 'public'::regnamespace "
        "AND a.attname IN ('user_id', 'customer_id') AND NOT c.relrowsecurity"
    )
    assert [r["relname"] for r in unprotected if not r["relname"].startswith("mem0")] == []


async def test_tokens(client):
    def status(token):
        return client.get("/sessions", headers={"Authorization": f"Bearer {token}"})

    good = issue(JWT_SECRET, ALICE, "customer", minutes=1)
    assert (await status(good)).status_code == 200
    header, body, signature = good.split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=="))
    forged = base64.urlsafe_b64encode(json.dumps({**claims, "sub": BOB}).encode()).decode().rstrip("=")
    for bad in (
        issue(JWT_SECRET, ALICE, "customer", minutes=-1),
        issue("another-secret-0123456789-0123456789", ALICE, "customer", minutes=1),
        f"{header}.{forged}.{signature}",
        jwt.encode(claims, None, algorithm="none"),
        jwt.encode({k: v for k, v in claims.items() if k != "exp"}, JWT_SECRET, algorithm="HS256"),
        "",
    ):
        assert (await status(bad)).status_code == 401
    assert (await client.get("/sessions", headers=bearer("staff_001", "staff"))).status_code == 403


async def test_login_for_scripts_renews_an_expired_token(client):
    auth = DemoLogin(ALICE)
    assert (await client.get("/sessions", auth=auth)).status_code == 200
    auth._token = issue(JWT_SECRET, ALICE, "customer", minutes=-1)
    assert (await client.get("/sessions", auth=auth)).status_code == 200


async def test_demo_login_can_be_turned_off(make_client):
    client, _ = await make_client(demo_login=False)
    resp: httpx.Response = await client.post("/auth/login", json={"user_id": ALICE})
    assert resp.status_code == 404


async def test_demo_data_is_completed_and_never_overwritten(make_client):
    """A database from an earlier version lacks the customers that were added later."""
    await query("DELETE FROM orders WHERE customer_id = 'cust_009'")
    await query("DELETE FROM customers WHERE id = 'cust_009'")
    await query("UPDATE orders SET status = 'cancelled' WHERE id = 'ORD-1001'")
    client, _ = await make_client(demo_data=True)
    assert (await client.post("/auth/login", json={"user_id": "cust_009"})).status_code == 200
    rows = await query("SELECT id, status FROM orders WHERE id IN ('ORD-1001', 'ORD-9004') ORDER BY id")
    assert [r["status"] for r in rows] == ["cancelled", "delivered"]

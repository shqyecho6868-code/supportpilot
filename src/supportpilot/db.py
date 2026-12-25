"""Postgres connection helpers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

SQL_DIR = Path(__file__).resolve().parents[2] / "db" / "init"

_DROP_ALL = """
DROP TABLE IF EXISTS notifications, webhook_events, case_events, cases CASCADE;
DROP SEQUENCE IF EXISTS case_seq;
DROP TABLE IF EXISTS action_events, action_requests CASCADE;
DROP TABLE IF EXISTS customer_facts, customer_profiles, daily_notes, conversation_summaries, messages,
    conversations CASCADE;
DROP TABLE IF EXISTS ticket_replies, staff CASCADE;
DROP TABLE IF EXISTS tickets, idempotency_keys, order_events, orders, customers CASCADE;
DROP SEQUENCE IF EXISTS ticket_seq;
"""


def create_pool(conninfo: str, *, min_size: int = 1, max_size: int = 10) -> AsyncConnectionPool:
    """Create (but do not open) an async pool. Open it with ``await pool.open()``."""
    return AsyncConnectionPool(
        conninfo,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )


@asynccontextmanager
async def as_customer(pool: AsyncConnectionPool, user_id: str) -> AsyncIterator[psycopg.AsyncConnection]:
    """A transaction in which only this customer's rows exist (row-level security, db/init/08_access.sql).

    Queries still name the customer themselves; this is what holds when one of them forgets to."""
    async with pool.connection() as conn, conn.transaction():
        await conn.execute(
            "SELECT set_config('app.user_id', %s, true), set_config('role', 'supportpilot_customer', true)",
            (user_id,),
        )
        yield conn


# Tables the API creates itself, so an existing data volume gets them too. Safe to run again.
_AT_STARTUP = ("05_conversations.sql", "06_actions.sql", "07_cases.sql", "08_access.sql")


async def ensure_schema(pool: AsyncConnectionPool) -> None:
    """Create the conversation, memory and action tables if missing (safe with several instances)."""
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext('supportpilot:schema'))")
        # No parameters and prepare=False: sent as one script of several statements.
        for name in _AT_STARTUP:
            await conn.execute((SQL_DIR / name).read_text(), prepare=False)


async def add_demo_data(pool: AsyncConnectionPool) -> None:
    """The seed's customers, orders and tickets that are not there yet."""
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext('supportpilot:schema'))")
        await conn.execute((SQL_DIR / "02_seed.sql").read_text(), prepare=False)


async def reset_database(conninfo: str) -> None:
    """Drop the application tables (conversations included) and recreate them with seed data."""
    schema = (SQL_DIR / "01_schema.sql").read_text()
    seed = (SQL_DIR / "02_seed.sql").read_text()
    async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
        await conn.execute(_DROP_ALL)
        await conn.execute(schema)
        for name in _AT_STARTUP:
            await conn.execute((SQL_DIR / name).read_text())
        await conn.execute(seed)

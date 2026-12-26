"""Start the demo afresh: dev database (tables + seed data), cached conversations, books of the providers.

uv run python scripts/reset_db.py      # deletes all conversations, tickets, refunds and cases of the demo
"""

import asyncio

import httpx
from redis.asyncio import Redis

from supportpilot.config import get_settings
from supportpilot.db import reset_database


async def main() -> None:
    settings = get_settings()
    await reset_database(settings.database_url)
    print(f"Database reset: {settings.database_url.rsplit('@', 1)[-1]}")
    async with Redis.from_url(settings.redis_url) as redis:
        if keys := [key async for key in redis.scan_iter("sp:*")]:
            await redis.delete(*keys)
    print("Cached conversations deleted")
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            (await client.post(f"{settings.commerce_url}/reset")).raise_for_status()
        print("Books of the mock payment provider and carrier reset")
    except httpx.HTTPError:
        print("The mock providers are not running, so earlier refunds stay in their books")


if __name__ == "__main__":
    asyncio.run(main())

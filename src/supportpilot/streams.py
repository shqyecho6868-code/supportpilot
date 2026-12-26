"""The events of a chat turn, kept in a Redis stream for a while so that a client can reconnect.

A turn runs on its own and does not care whether anybody listens. Every event goes to the open connection and
into the stream; its id there is the SSE event id. A client that lost the connection sends the last id it saw
and gets the rest, from any instance. The complete reply is in Postgres anyway: this only saves what came in
between, so without Redis chatting goes on and just cannot be resumed.
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)

SseEvent = dict[str, str]


def turn_lock_key(session_id: str) -> str:
    """Held while a turn of this conversation runs."""
    return f"sp:lock:turn:{session_id}"


class StreamLost(Exception):
    """The rest of the turn is not in the stream."""


class TurnEvents:
    def __init__(self, redis: Redis, *, ttl_seconds: int = 900, wait_seconds: float = 1.0):
        self._redis, self._ttl, self._wait = redis, ttl_seconds, wait_seconds

    async def add(self, turn_id: str, event: str, data: dict[str, Any]) -> SseEvent:
        """Keep an event and return it as it goes to the client."""
        item = {"event": event, "data": json.dumps(data)}
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.xadd(self._key(turn_id), item)
                pipe.expire(self._key(turn_id), self._ttl)
                added, _ = await pipe.execute()
        except RedisError:
            log.warning("event of turn %s was not kept; it cannot be resumed from here", turn_id)
            return item
        return {**item, "id": added.decode()}

    async def follow(self, turn_id: str, session_id: str, after: str) -> AsyncIterator[SseEvent]:
        """The events after ``after``, then new ones as they come, up to ``done``.

        Raises StreamLost if they end before that: they have expired, or the process running it died."""
        key = self._key(turn_id)
        try:
            while True:
                # Asked before reading: if the turn is over by now, what is in the stream is all there is.
                running = await self._redis.exists(turn_lock_key(session_id))
                found = await self._redis.xread(
                    {key: after}, block=int(self._wait * 1000) if running else None
                )
                if not found and not running:
                    raise StreamLost(turn_id)
                for entry_id, fields in found[0][1] if found else []:
                    after = entry_id.decode()
                    item = {k.decode(): v.decode() for k, v in fields.items()}
                    yield {**item, "id": after}
                    if item["event"] == "done":
                        return
        except RedisError as exc:
            raise StreamLost(turn_id) from exc

    @staticmethod
    def _key(turn_id: str) -> str:
        return f"sp:events:{turn_id}"

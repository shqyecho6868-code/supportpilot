"""Short-term memory: what the model sees of the current conversation.

The window is the rolling summary (``summarizer.py``) plus every message the summary does not cover
yet. Postgres is the source of truth (``conversations.py``); Redis holds a copy of the window with a
sliding TTL, so it can be flushed or expire at any time and is rebuilt from the database.

The copy carries the conversation's version. Each turn reads the current version from Postgres when
it records the customer's message, so a stale copy is never used and needs no invalidation.

Full tool payloads and reasoning stay in the LangGraph checkpoint for the turn; later turns get the
text the customer saw plus a one-line log per tool call that ran (name, arguments, outcome).

Redis also keeps the running token count for the conversation token limit. If Redis is down, turns go
on from Postgres and the token limit is not enforced until it is back.
"""

import json
import logging
from dataclasses import asdict

from redis.asyncio import Redis
from redis.exceptions import RedisError

from supportpilot.conversations import ConversationStore, ReplyStatus, Window

log = logging.getLogger(__name__)


class ConversationMemory:
    def __init__(
        self, redis: Redis, store: ConversationStore, *, ttl_seconds: int, cache_ttl_seconds: int = 3600
    ):
        self._redis = redis
        self.store = store
        self._ttl = ttl_seconds
        self._cache_ttl = cache_ttl_seconds

    @staticmethod
    def _window_key(session_id: str) -> str:
        return f"sp:session:{session_id}:window"

    @staticmethod
    def _tokens_key(session_id: str) -> str:
        return f"sp:session:{session_id}:tokens"

    async def tokens_used(self, session_id: str) -> int:
        try:
            raw = await self._redis.get(self._tokens_key(session_id))
        except RedisError:
            log.warning("Redis is unavailable; token limit not enforced for %s", session_id)
            return 0
        return int(raw) if raw else 0

    async def add_tokens(self, session_id: str, tokens: int) -> int:
        key = self._tokens_key(session_id)
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incrby(key, max(tokens, 0))
                pipe.expire(key, self._ttl)
                total, _ = await pipe.execute()
        except RedisError:
            log.warning("Redis is unavailable; tokens of %s not counted", session_id)
            return max(tokens, 0)
        return int(total)

    async def begin_turn(self, session_id: str, user_id: str, turn_id: str, text: str) -> Window:
        """Record the customer's message and return the conversation before it.

        Raises SessionOwnershipError if the session belongs to another customer.
        """
        turn = await self.store.begin_turn(session_id, user_id, turn_id, text)
        if turn.created:
            return Window(version=turn.version)
        cached = await self._cached(session_id)
        if cached is not None and cached.version == turn.version:
            return cached
        return await self.store.window(session_id, before=turn.seq)

    async def record_reply(
        self,
        session_id: str,
        turn_id: str,
        text: str,
        *,
        actions: list[str] | None = None,
        status: ReplyStatus = "completed",
    ) -> None:
        """Store the turn's reply. ``actions`` is the system's log of tool calls that ran."""
        if not await self.store.record_reply(session_id, turn_id, text, actions or [], status):
            log.warning("turn %s has no stored customer message; its reply was not recorded", turn_id)
            return
        window = await self.store.window(session_id)
        try:
            await self._redis.set(
                self._window_key(session_id), json.dumps(asdict(window)), ex=self._cache_ttl
            )
        except RedisError:
            log.warning("could not cache the window of %s", session_id, exc_info=True)

    async def _cached(self, session_id: str) -> Window | None:
        try:
            raw = await self._redis.get(self._window_key(session_id))
            return Window(**json.loads(raw)) if raw else None
        except (RedisError, ValueError, TypeError):
            log.warning("could not read the cached window of %s", session_id, exc_info=True)
            return None

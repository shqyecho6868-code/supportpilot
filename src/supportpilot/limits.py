"""Protection against too much at once, in Redis: messages per customer, and one turn at a time.

If Redis is down, chatting goes on without them: they save money and keep replies in order. They are not
what keeps a change from being made twice (the executor does that, in Postgres).
"""

import asyncio
import logging
import time
import uuid

from redis.asyncio import Redis
from redis.exceptions import RedisError

log = logging.getLogger(__name__)

_RELEASE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end return 0"
# Also puts back a lock that got lost (Redis was emptied, or down when it was taken): the holder still works.
_RENEW = (
    "local holder = redis.call('get', KEYS[1]) "
    "if not holder or holder == ARGV[1] then redis.call('set', KEYS[1], ARGV[1], 'PX', ARGV[2]) end return 0"
)
LOCK_SECONDS = 15.0
RENEW_SECONDS = LOCK_SECONDS / 3  # a lock that is missing for longer than this has no holder


async def seconds_to_wait(redis: Redis, user_id: str, per_minute: int) -> int:
    """Count a message. 0 if it is allowed, else how long to wait."""
    if per_minute <= 0:
        return 0
    now = int(time.time())
    key = f"sp:rate:{user_id}:{now // 60}"
    try:
        async with redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, 60)
            count, _ = await pipe.execute()
    except RedisError:
        log.warning("Redis is unavailable; messages of %s are not limited", user_id)
        return 0
    return 60 - now % 60 if count > per_minute else 0


class Busy(Exception):
    """Someone else holds the lock."""


class Lock:
    """A lock on ``key``, held until ``release()``.

    It is short and renewed while the holder lives, so it is gone soon after a crash.
    """

    def __init__(self, redis: Redis, key: str, ttl_seconds: float):
        self._redis, self._key, self._ttl = redis, key, ttl_seconds
        self._token = uuid.uuid4().hex
        self._renewing: asyncio.Task | None = None

    @classmethod
    async def take(
        cls, redis: Redis, key: str, *, ttl_seconds: float = LOCK_SECONDS, required: bool = True
    ) -> "Lock":
        """Raises Busy if the lock is taken. If Redis is down: RedisError, or if the lock is not
        ``required``, a lock that is set as soon as Redis is back."""
        lock = cls(redis, key, ttl_seconds)
        try:
            if not await redis.set(key, lock._token, nx=True, px=int(ttl_seconds * 1000)):
                raise Busy(key)
        except RedisError:
            if required:
                raise
            log.warning("Redis is unavailable; %s is not locked", key)
        lock._renewing = asyncio.create_task(lock._renew())
        return lock

    async def _renew(self) -> None:
        while True:
            await asyncio.sleep(self._ttl / 3)
            try:
                await self._redis.eval(_RENEW, 1, self._key, self._token, int(self._ttl * 1000))
            except RedisError:
                log.warning("could not renew the lock %s", self._key)

    async def release(self) -> None:
        if self._renewing:
            self._renewing.cancel()
        try:
            await self._redis.eval(_RELEASE, 1, self._key, self._token)
        except RedisError:  # what the holder did stands; the lock expires by itself
            log.warning("could not release the lock %s", self._key)

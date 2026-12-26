"""HTTP API.

Every request carries a signed, short-lived token (``auth.py``). It is the *only* source of identity -- the
agent and tools never accept a user id from the model or the request body. The login itself is a mock.
"""

import asyncio
import base64
import binascii
import datetime as dt
import json
import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sse_starlette import EventSourceResponse

from supportpilot.actions import (
    AWAITING,
    FAILED_REPLY,
    action_log,
    being_checked,
    changes_made,
    paused_action_log,
)
from supportpilot.api.schemas import (
    ActionAnswer,
    ActionAnswered,
    ActionPage,
    CarrierWebhook,
    CasePage,
    CaseTimeline,
    ChatRequest,
    ConfirmRequest,
    ConfirmResponse,
    CustomerMemory,
    LoginRequest,
    LoginResponse,
    MessagePage,
    Notification,
    NotificationPage,
    ReadThrough,
    SearchPage,
    SessionPage,
    TicketReply,
)
from supportpilot.auth import Identity, InvalidToken, issue, verify
from supportpilot.cases import CaseStore, CaseWorker
from supportpilot.config import Settings, get_settings
from supportpilot.conversations import ConversationStore, SessionOwnershipError
from supportpilot.db import add_demo_data, create_pool, ensure_schema
from supportpilot.executor import Executor, ExecutorConfig
from supportpilot.extraction import IdleExtractor
from supportpilot.graph import GraphDeps, answer_question, build_graph
from supportpilot.handlers import build_handlers
from supportpilot.kb import RetrievalConfig, Retriever
from supportpilot.kb.models import preload
from supportpilot.limits import RENEW_SECONDS, Busy, Lock, seconds_to_wait
from supportpilot.llm import LLMClient, build_llm
from supportpilot.llm.jev import Jev
from supportpilot.llm.usage import metered
from supportpilot.longterm import (
    BackgroundTasks,
    LongTermMemory,
    NullLongTermMemory,
    build_long_term_memory,
    remember_quietly,
    worth_remembering,
)
from supportpilot.mcp_server import build_mcp_server
from supportpilot.memory import ConversationMemory
from supportpilot.observability import configure_tracing
from supportpilot.policy import RefundLimits
from supportpilot.profile import CustomerProfiles
from supportpilot.remote import RemoteServers
from supportpilot.speech import BYTES_PER_SECOND, Speech, SpeechError, Transcript, spoken_sentences
from supportpilot.staff import StaffDesk, TicketClosed
from supportpilot.streams import SseEvent, StreamLost, TurnEvents, turn_lock_key
from supportpilot.summarizer import ConversationSummarizer
from supportpilot.tools import ToolGateway
from supportpilot.webhooks import valid

log = logging.getLogger("supportpilot")


@dataclass
class AppContext:
    settings: Settings
    pool: AsyncConnectionPool
    redis: Redis
    memory: ConversationMemory
    graph: Any
    long_term: LongTermMemory
    background: BackgroundTasks
    tracer: Any
    store: ConversationStore
    summarizer: ConversationSummarizer
    profiles: CustomerProfiles
    executor: Executor
    cases: CaseStore
    events: TurnEvents
    speech: Speech | None  # None: no key
    extractor: IdleExtractor | None  # None: extraction is off, or runs after every turn


def _encode_cursor(at: dt.datetime, session_id: str) -> str:
    return base64.urlsafe_b64encode(f"{at.isoformat()}|{session_id}".encode()).decode()


def _decode_cursor(cursor: str) -> tuple[dt.datetime, str]:
    try:
        at, _, session_id = base64.urlsafe_b64decode(cursor.encode()).decode().partition("|")
        if "\x00" in session_id:
            raise ValueError("NUL in cursor")
        return dt.datetime.fromisoformat(at), session_id
    except (ValueError, binascii.Error):
        raise HTTPException(422, "Invalid cursor") from None


def build_speech(settings: Settings) -> Speech | None:
    if not settings.dashscope_api_key:
        return None
    return Speech(
        settings.dashscope_api_key,
        url=settings.speech_url,
        recognition_model=settings.speech_recognition_model,
        synthesis_model=settings.speech_synthesis_model,
        voice=settings.speech_voice,
    )


def create_app(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    long_term: LongTermMemory | None = None,
    remote: RemoteServers | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    jwt_secret = settings.jwt_secret or secrets.token_hex(32)
    if not settings.jwt_secret:
        log.warning("JWT_SECRET is not set: tokens are valid for this process only")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = create_pool(settings.database_url)
        await pool.open(wait=True)
        redis = Redis.from_url(settings.redis_url)
        try:
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
            await ensure_schema(pool)
            if settings.demo_data:
                await add_demo_data(pool)
            tracer = configure_tracing(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                base_url=settings.langfuse_base_url,
                environment=settings.app_environment,
                enabled=settings.langfuse_enabled,
            )
            lt_memory = long_term or build_long_term_memory(settings)
            llm_client = llm or build_llm(settings)
            on_idle = settings.long_term_memory_trigger == "session_idle" and not isinstance(
                lt_memory, NullLongTermMemory
            )
            store = ConversationStore(
                pool,
                window_limit=settings.memory_hard_limit_messages,
                settle_seconds=settings.settle_seconds,
                extract_idle_seconds=settings.session_idle_seconds if on_idle else None,
            )
            memory = ConversationMemory(
                redis,
                store,
                ttl_seconds=settings.memory_ttl_seconds,
                cache_ttl_seconds=settings.history_cache_ttl_seconds,
            )
            profiles = CustomerProfiles(pool)
            extractor = (
                IdleExtractor(
                    pool,
                    store,
                    lt_memory,
                    gate=settings.long_term_memory_gate,
                    settle_seconds=settings.settle_seconds,
                )
                if on_idle
                else None
            )
            servers = remote or RemoteServers.at(
                settings.commerce_url, timeout_seconds=settings.commerce_timeout_seconds
            )
            gateway = ToolGateway(
                build_mcp_server(pool, Retriever(pool, RetrievalConfig.from_settings(settings)), servers),
                guard=settings.injection_guard,
            )
            executor = Executor(
                pool,
                gateway,
                store,
                build_handlers(
                    pool,
                    gateway,
                    servers,
                    limits=RefundLimits(settings.refund_limit_cents, settings.refund_customer_limit_cents),
                    breaker_failures=settings.refund_breaker_failures,
                    breaker_seconds=settings.refund_breaker_seconds,
                ),
                ExecutorConfig(lease_seconds=settings.action_lease_seconds),
            )
            jev = None
            if settings.agent_architecture == "team" and settings.typesafe_api_key:
                jev = Jev(settings.typesafe_api_key, model=settings.jev_model, url=settings.jev_url)
            cases = CaseStore(pool)
            case_worker = CaseWorker(
                pool,
                llm_client,
                servers,
                executor,
                check_seconds=settings.case_check_seconds,
                remind_after=dt.timedelta(hours=settings.case_remind_after_hours),
                give_up_after=dt.timedelta(hours=settings.case_give_up_after_hours),
            )
            deps = GraphDeps(
                llm=llm_client,
                tools=gateway,
                executor=executor,
                memory=memory,
                max_agent_steps=settings.max_agent_steps,
                query_rewrite=settings.retrieval_query_rewrite,
                agentic_rag=settings.agentic_rag,
                agentic_max_rewrites=settings.agentic_rag_max_rewrites,
                token_limit=settings.conversation_token_limit,
                confirmation_ttl_seconds=settings.confirmation_ttl_seconds,
                injection_guard=settings.injection_guard,
                long_term=lt_memory,
                profiles=profiles,
                cases=cases,
                architecture=settings.agent_architecture,
                jev=jev,
                team_threshold=settings.team_threshold,
            )
            background = BackgroundTasks()
            app.state.ctx = AppContext(
                settings,
                pool,
                redis,
                memory,
                build_graph(deps, checkpointer),
                lt_memory,
                background,
                tracer,
                store,
                ConversationSummarizer(
                    store,
                    llm_client,
                    trigger=settings.summary_trigger_messages,
                    keep=settings.memory_max_messages,
                ),
                profiles,
                executor,
                cases,
                TurnEvents(redis),
                build_speech(settings),
                extractor,
            )
            if settings.preload_models:
                preload(
                    settings.embedding_model, settings.reranker_model if settings.retrieval_rerank else None
                )
            workers = {
                asyncio.create_task(executor.run_forever()),
                asyncio.create_task(case_worker.run_forever()),
            }
            if extractor:
                workers.add(asyncio.create_task(extractor.run()))
            yield
            executor.stop()
            case_worker.stop()
            if extractor:
                extractor.stop()
            # Work cut off here keeps its lease and is picked up again after it expires.
            await asyncio.wait(workers, timeout=30)
            for worker in workers:
                worker.cancel()
            await background.drain()
            if jev:
                await jev.close()
        finally:
            tracer.flush()
            await redis.aclose()
            await pool.close()

    app = FastAPI(title="SupportPilot", version="0.1.0", lifespan=lifespan)

    def get_ctx(request: Request) -> AppContext:
        return request.app.state.ctx

    async def signed_in(authorization: Annotated[str | None, Header()] = None) -> Identity:
        scheme, _, token = (authorization or "").partition(" ")
        try:
            if scheme.lower() != "bearer":
                raise InvalidToken("missing")
            return verify(jwt_secret, token)
        except InvalidToken:
            raise HTTPException(
                401,
                "Sign in first, or again: tokens expire.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

    async def current_user(identity: Annotated[Identity, Depends(signed_in)]) -> str:
        """The signed-in customer's id."""
        if identity.role != "customer":
            raise HTTPException(403, "Only for customers")
        return identity.id

    @app.post("/auth/login")
    async def login(body: LoginRequest, ctx: Annotated[AppContext, Depends(get_ctx)]) -> LoginResponse:
        """A mock: whoever names an existing id gets its token (DEMO_LOGIN)."""
        if not settings.demo_login:
            raise HTTPException(404, "Not found")
        async with ctx.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 'customer' AS role FROM customers WHERE id = %(id)s "
                "UNION ALL SELECT 'staff' FROM staff WHERE id = %(id)s",
                {"id": body.user_id},
            )
            found = await cur.fetchone()
        if found is None:
            raise HTTPException(401, "Unknown user")
        token = issue(jwt_secret, body.user_id, found["role"], minutes=settings.jwt_minutes)
        seconds = int(settings.jwt_minutes * 60)
        return LoginResponse(access_token=token, role=found["role"], expires_in=seconds)

    @app.get("/health")
    async def health(ctx: Annotated[AppContext, Depends(get_ctx)]) -> JSONResponse:
        checks: dict[str, str] = {}
        try:
            async with ctx.pool.connection() as conn:
                await conn.execute("SELECT 1")
            checks["postgres"] = "ok"
        except Exception as exc:  # noqa: BLE001 - report, don't raise
            checks["postgres"] = f"error: {exc.__class__.__name__}"
        try:
            await ctx.redis.ping()
            checks["redis"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["redis"] = f"error: {exc.__class__.__name__}"
        healthy = all(v == "ok" for v in checks.values())
        body = {
            "status": "ok" if healthy else "degraded",
            **checks,
            "llm_provider": ctx.settings.llm_provider,
        }
        return JSONResponse(body, status_code=200 if healthy else 503)

    def trace_tags(kind: str) -> list[str]:
        tags = [kind, f"env:{settings.app_environment}", f"model:{settings.anthropic_model}"]
        if settings.agentic_rag:
            tags.append("agentic_rag")
        return tags

    async def remember_turn(
        ctx: AppContext, user_id: str, session_id: str, thread_id: str, exchange: list[dict[str, str]]
    ) -> None:
        """Per-turn extraction; undone if the customer deleted their memory while it ran."""
        remembered = await remember_quietly(
            ctx.long_term,
            user_id,
            exchange,
            {"session_id": session_id, "thread_id": thread_id, "batch_id": thread_id},
        )
        if remembered:
            await ctx.store.mark_extracted(session_id, thread_id)
        if await ctx.profiles.cleared_since_turn(user_id, thread_id):
            await ctx.long_term.forget(user_id, thread_id)

    async def finish_turn(
        ctx: AppContext, user_id: str, session_id: str, thread_id: str, user_message: str, meter, root
    ) -> dict[str, Any]:
        """Book-keeping after a turn (or a resumed turn) ran: tokens, pending record, long-term memory."""
        total = await ctx.memory.add_tokens(session_id, meter.total_tokens)
        state = await ctx.graph.aget_state({"configurable": {"thread_id": thread_id}})
        values = state.values
        if state.interrupts:
            # Paused for confirmation: record the turn now, so it is in the conversation even if the
            # customer never answers. Completing the turn replaces this entry (same turn id).
            await ctx.memory.record_reply(
                session_id,
                thread_id,
                state.interrupts[0].value["message"],
                actions=paused_action_log(values, AWAITING),
                status="awaiting_confirmation",
            )
            result = {"thread_id": thread_id, **state.interrupts[0].value}
        else:
            reply = values.get("reply") or ""
            result = {"thread_id": thread_id, "reply": reply}
            actions = action_log(values.get("messages") or [])
            ctx.background.spawn(ctx.summarizer.maybe_summarize(session_id))
            if ctx.settings.long_term_memory_trigger == "turn" and (
                ctx.settings.long_term_memory_gate == "all" or worth_remembering(user_message, actions)
            ):
                exchange = [
                    {"role": "user", "content": user_message},
                    {"role": "assistant", "content": reply},
                ]
                if actions:
                    exchange[1]["content"] = f"{reply}\n(Actions taken: {'; '.join(actions)})"
                remember = remember_turn(ctx, user_id, session_id, thread_id, exchange)
                if ctx.settings.long_term_memory_sync:
                    await remember
                else:
                    ctx.background.spawn(remember)
        usage = {
            "turn_tokens": meter.total_tokens,
            "turn_cost_usd": round(meter.cost, 6),
            "session_tokens": total,
        }
        root.update(
            output=result.get("reply") or {"confirmation_required": result.get("message")},
            metadata={
                "route": values.get("intent"),
                "injection": values.get("injection"),
                "over_budget": bool(values.get("over_budget")),
                **usage,
                "by_model": meter.by_model(),
            },
        )
        return {"interrupted": bool(state.interrupts), "result": result, "usage": usage}

    async def record_failure(ctx: AppContext, user_id: str, session_id: str, thread_id: str) -> str:
        """A turn broke off: store what really happened, including changes that were already made.
        Returns what to tell the customer."""
        message = "Something went wrong. Please try again."
        try:
            found = await ctx.store.what_happened(user_id, thread_id)
            text = found.reply
            if text is None:  # the customer was asked, and that is still how it stands
                state = await ctx.graph.aget_state({"configurable": {"thread_id": thread_id}})
                text = state.interrupts[0].value["message"] if state.interrupts else FAILED_REPLY
            if changes_made(found.actions) or being_checked(found.actions):
                message = text
            await ctx.memory.record_reply(
                session_id, thread_id, text, actions=found.actions, status=found.status
            )
        except Exception:  # noqa: BLE001 - the customer's message is stored already
            log.exception("could not record the failure of turn %s", thread_id)
        return message

    @app.post("/chat")
    async def chat(
        body: ChatRequest,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
    ) -> EventSourceResponse:
        if wait := await seconds_to_wait(ctx.redis, user_id, ctx.settings.rate_limit_per_minute):
            raise HTTPException(
                429, f"Too many messages. Please wait {wait} seconds.", headers={"Retry-After": str(wait)}
            )
        session_id = body.session_id or uuid.uuid4().hex
        # Held until the turn is over: two turns at once would not see each other's messages.
        try:
            turn_lock = await Lock.take(ctx.redis, turn_lock_key(session_id), required=False)
        except Busy:
            raise HTTPException(409, "Your previous message is still being answered.") from None
        try:
            return await start_turn(ctx, user_id, session_id, body, turn_lock)
        except BaseException:
            await turn_lock.release()
            raise

    async def start_turn(
        ctx: AppContext, user_id: str, session_id: str, body: ChatRequest, turn_lock: Lock
    ) -> EventSourceResponse:
        thread_id = f"{session_id}:{uuid.uuid4().hex[:12]}"
        try:
            # Stores the customer's message before anything can fail.
            window = await ctx.memory.begin_turn(session_id, user_id, thread_id, body.message)
        except SessionOwnershipError:
            raise HTTPException(403, "This session belongs to another user") from None
        if ctx.extractor and window.version == 0:  # a new conversation
            try:
                await ctx.extractor.end_other_sessions(user_id, session_id)
            except Exception:  # noqa: BLE001 - they are extracted a little later, when idle
                log.warning("could not end the earlier sessions of %s", user_id, exc_info=True)

        config = {"configurable": {"thread_id": thread_id}}
        initial = {
            "user_id": user_id,
            "session_id": session_id,
            "user_message": body.message,
            "history": window.messages,
            "summary": window.summary,
            "turn_id": thread_id,
            "tokens_used": await ctx.memory.tokens_used(session_id),
        }

        queue: asyncio.Queue[SseEvent | None] = asyncio.Queue()

        async def emit(event: str, data: dict[str, Any]) -> None:
            await queue.put(await ctx.events.add(thread_id, event, data))

        await emit("meta", {"session_id": session_id, "thread_id": thread_id})

        async def run_turn() -> None:
            # Runs in its own task, so the trace context and the usage meter cover exactly one turn
            # and are not disturbed by the SSE generator being suspended between events.
            try:
                with (
                    metered() as meter,
                    ctx.tracer.trace(
                        "chat_turn",
                        user_id=user_id,
                        session_id=session_id,
                        tags=trace_tags("chat"),
                        metadata={"thread_id": thread_id},
                        input=body.message,
                    ) as root,
                ):
                    async for chunk in ctx.graph.astream(initial, config, stream_mode="custom"):
                        await emit(chunk["type"], chunk)
                    done = await finish_turn(ctx, user_id, session_id, thread_id, body.message, meter, root)
                if done["interrupted"]:
                    await emit("confirmation_required", done["result"])
                else:
                    await emit("final", done["result"])
                await emit("usage", done["usage"])
            except Exception:
                log.exception("chat turn failed (thread %s)", thread_id)
                message = await record_failure(ctx, user_id, session_id, thread_id)
                await emit("error", {"thread_id": thread_id, "message": message})
            finally:
                await turn_lock.release()
                ctx.tracer.flush()
                await emit("done", {})
                await queue.put(None)

        # Started here and not in the generator below, which never runs if the customer is gone already.
        task = ctx.background.spawn(run_turn())

        async def events() -> AsyncIterator[SseEvent]:
            while (item := await queue.get()) is not None:
                yield item
            await task

        return EventSourceResponse(events())

    @app.get("/chat/{thread_id}/events")
    async def resume_stream(
        thread_id: str,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
        last_event_id: Annotated[str, Header(pattern=r"^\d{1,19}(-\d{1,19})?$")] = "0",
    ) -> EventSourceResponse:
        """The rest of a turn whose connection was lost: the events after ``Last-Event-ID``."""
        return EventSourceResponse(await events_of(ctx, user_id, thread_id, last_event_id))

    async def events_of(
        ctx: AppContext, user_id: str, thread_id: str, after: str = "0"
    ) -> AsyncIterator[SseEvent]:
        turn = None if "\x00" in thread_id else await ctx.store.turn(user_id, thread_id)
        if turn is None:
            raise HTTPException(404, "Unknown thread")

        async def events() -> AsyncIterator[SseEvent]:
            try:
                async for item in ctx.events.follow(thread_id, turn["session_id"], after):
                    if item["event"] == "confirmation_required":
                        # Perhaps answered since then: say how it stands now, not what was asked.
                        event, data = await outcome_of(ctx, user_id, turn["session_id"], thread_id)
                        item = {**item, "event": event, "data": json.dumps(data)}
                    yield item
            except StreamLost:
                event, data = await outcome_of(ctx, user_id, turn["session_id"], thread_id)
                yield {"event": event, "data": json.dumps(data)}
                yield {"event": "done", "data": "{}"}

        return events()

    @app.get("/chat/{thread_id}/speech")
    async def speak_reply(
        thread_id: str,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
    ) -> StreamingResponse:
        """The reply of a turn, read aloud (MP3) sentence by sentence while it is being written."""
        if ctx.speech is None:
            raise HTTPException(503, "Speech is not available")
        if await seconds_to_wait(ctx.redis, f"speech-out:{user_id}", ctx.settings.rate_limit_per_minute):
            raise HTTPException(429, "Too many replies read aloud. Please wait a minute.")
        audio = ctx.speech.speak(spoken_sentences(await events_of(ctx, user_id, thread_id)))
        try:
            first = await anext(audio, b"")  # before the headers are sent, an error can still be reported
        except SpeechError as exc:
            log.warning("speech synthesis failed: %s", exc)
            raise HTTPException(502, f"Speech is not available right now ({exc.task_id})") from None

        async def stream() -> AsyncIterator[bytes]:
            yield first
            async for chunk in audio:
                yield chunk

        return StreamingResponse(stream(), media_type="audio/mpeg")

    @app.websocket("/speech/transcribe")
    async def transcribe(ws: WebSocket) -> None:
        """Text for what is being said, while it is being said. The client sends {"token": "..."}, then PCM
        (16 kHz, 16 bit, mono) as binary messages, then {"type": "stop"}. The token is in a message because
        browsers cannot set headers here, and an address ends up in logs."""
        ctx: AppContext = ws.app.state.ctx
        await ws.accept()

        async def refuse(code: str, message: str, status: int = 1008) -> None:
            await ws.send_json({"type": "error", "code": code, "message": message})
            await ws.close(status)

        try:
            try:
                async with asyncio.timeout(10):
                    identity = verify(jwt_secret, str((await ws.receive_json())["token"]))
            except (InvalidToken, TimeoutError, ValueError, KeyError, TypeError):
                return await refuse("unauthorized", "Sign in first.")
            if identity.role != "customer":
                return await refuse("unauthorized", "Only for customers.")
            if ctx.speech is None:
                return await refuse("unavailable", "Speech is not available.", 1011)
            key = f"speech:{identity.id}"
            if await seconds_to_wait(ctx.redis, key, ctx.settings.rate_limit_per_minute):
                return await refuse("too_many", "Too many recordings. Please wait a minute.")
            await ws.send_json({"type": "ready"})
            heard = Transcript("")
            async for heard in ctx.speech.transcribe(_recording(ws, ctx.settings.speech_max_seconds)):
                if not heard.final:
                    await ws.send_json({"type": "partial", "text": heard.text})
            if not heard.text:
                return await refuse("no_speech", "Nothing was understood. Please try again.", 1000)
            await ws.send_json({"type": "transcript", "text": heard.text})
            await ws.close()
        except SpeechError as exc:
            log.warning("speech recognition failed: %s", exc)
            await refuse("unavailable", f"Speech is not available right now ({exc.task_id}).", 1011)
        except BadRecording as exc:
            await refuse("bad_recording", str(exc))
        except WebSocketDisconnect:
            pass  # whoever hangs up does not want the text

    async def outcome_of(
        ctx: AppContext, user_id: str, session_id: str, thread_id: str
    ) -> tuple[str, dict[str, Any]]:
        """How a turn ended, from Postgres. Without a reply, it has failed if nobody holds its lock."""
        try:
            running = await ctx.redis.exists(turn_lock_key(session_id))
            if not running and (await ctx.store.turn(user_id, thread_id))["status"] is None:
                # Perhaps only the lock got lost: its holder puts it back within this time.
                await asyncio.sleep(RENEW_SECONDS + 1)
                running = await ctx.redis.exists(turn_lock_key(session_id))
        except RedisError:
            running = True  # perhaps
        turn = await ctx.store.turn(user_id, thread_id)
        if turn["status"] is None:
            if running:
                return "error", {
                    "thread_id": thread_id,
                    "message": "Still being answered. Please look again.",
                }
            message = await record_failure(ctx, user_id, session_id, thread_id)
            return "error", {"thread_id": thread_id, "message": message}
        if turn["status"] == "awaiting_confirmation":
            state = await ctx.graph.aget_state({"configurable": {"thread_id": thread_id}})
            if state.interrupts:
                return "confirmation_required", {"thread_id": thread_id, **state.interrupts[0].value}
        return "final", {"thread_id": thread_id, "reply": turn["reply"]}

    @app.post("/confirm")
    async def confirm(
        body: ConfirmRequest,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
    ) -> ConfirmResponse:
        config = {"configurable": {"thread_id": body.thread_id}}
        state = await ctx.graph.aget_state(config)
        if not state.values or state.values.get("user_id") != user_id:
            raise HTTPException(404, "Unknown thread")

        # One resume per thread at a time. Without Redis nothing is confirmed; the executor would still
        # carry out an action only once.
        try:
            confirm_lock = await Lock.take(ctx.redis, f"sp:lock:confirm:{body.thread_id}")
        except Busy:
            raise HTTPException(409, "This confirmation is already being processed") from None
        except RedisError as exc:
            log.warning("confirmation lock unavailable", exc_info=True)
            raise HTTPException(
                503, "Confirmations are unavailable right now. Nothing was changed; please try again."
            ) from exc
        try:
            return await resume(ctx, user_id, body, config)
        finally:
            await confirm_lock.release()

    async def resume(
        ctx: AppContext, user_id: str, body: ConfirmRequest, config: dict[str, Any]
    ) -> ConfirmResponse:
        state = await ctx.graph.aget_state(config)
        if not state.interrupts:
            # Approved before, but the answer was cut off: say what was done instead of an error.
            if reply := await ctx.store.interrupted_change(user_id, body.thread_id):
                return ConfirmResponse(
                    status="completed", thread_id=body.thread_id, decision=body.decision, reply=reply
                )
            raise HTTPException(409, "No pending confirmation for this thread")
        pending = state.interrupts[0].value
        action_id = pending.get("action_id")  # missing in turns paused before the executor existed
        if action_id and body.action_id != action_id:
            if body.action_id is None:
                raise HTTPException(422, "action_id is required: it is part of the confirmation request")
            raise HTTPException(
                409,
                {
                    "error": "already_answered",
                    "message": "This request was already answered; a different one is waiting now.",
                },
            )
        session_id = state.values["session_id"]
        with (
            metered() as meter,
            ctx.tracer.trace(
                "confirm",
                user_id=user_id,
                session_id=session_id,
                tags=trace_tags("confirm"),
                metadata={"thread_id": body.thread_id, "decision": body.decision},
                input={"decision": body.decision, "pending": pending},
            ) as root,
        ):
            # A request that has expired or was replaced is resumed too, so the turn ends cleanly and the
            # conversation says so. The executor decides, not the client's clock.
            try:
                await answer_question(ctx.graph, ctx.executor, config, approve=body.decision == "approve")
                await finish_turn(
                    ctx, user_id, session_id, body.thread_id, state.values["user_message"], meter, root
                )
            except Exception:
                await record_failure(ctx, user_id, session_id, body.thread_id)
                raise
        ctx.tracer.flush()
        state = await ctx.graph.aget_state(config)

        action = await ctx.executor.get(action_id) if action_id else {"status": None}
        if action["status"] == "expired":
            raise HTTPException(
                410,
                {
                    "error": "confirmation_expired",
                    "message": (
                        f"This confirmation request expired at {pending['expires_at']}. Nothing was changed; "
                        "please ask again if you still want the change."
                    ),
                    "expires_at": pending["expires_at"],
                },
            )
        if action["status"] == "superseded":
            raise HTTPException(
                409,
                {
                    "error": "confirmation_superseded",
                    "message": "A newer request replaced this one. Nothing was changed by this one.",
                },
            )

        if state.interrupts:
            return ConfirmResponse(
                status="confirmation_required",
                thread_id=body.thread_id,
                decision=body.decision,
                confirmation=state.interrupts[0].value,
            )
        return ConfirmResponse(
            status="completed",
            thread_id=body.thread_id,
            decision=body.decision,
            reply=state.values.get("reply"),
        )

    # -- history and memory: always the signed-in customer's own --------------------------------------

    @app.get("/sessions")
    async def sessions(
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        cursor: str | None = None,
    ) -> SessionPage:
        before = _decode_cursor(cursor) if cursor else None
        rows = await ctx.store.list_sessions(user_id, limit=limit + 1, before=before)
        more, rows = len(rows) > limit, rows[:limit]
        return SessionPage(
            sessions=rows,
            next_cursor=_encode_cursor(rows[-1]["last_active_at"], rows[-1]["session_id"]) if more else None,
        )

    @app.get("/sessions/search")
    async def search_messages(
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
        q: Annotated[str, Query(min_length=1, max_length=200)],
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        before: Annotated[int | None, Query(ge=1, lt=2**63)] = None,
    ) -> SearchPage:
        rows = await ctx.store.search(user_id, q, limit=limit + 1, before=before)
        more, rows = len(rows) > limit, rows[:limit]
        return SearchPage(hits=rows, next_cursor=rows[-1]["id"] if more else None)

    @app.get("/sessions/{session_id}/messages")
    async def session_messages(
        session_id: str,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
        turns: Annotated[int, Query(ge=1, le=100)] = 20,
        before: Annotated[int | None, Query(ge=1, lt=2**63)] = None,
    ) -> MessagePage:
        rows = None
        if "\x00" not in session_id:
            rows = await ctx.store.messages_page(user_id, session_id, turns=turns + 1, before=before)
        if rows is None:  # the same answer whether it does not exist or belongs to someone else
            raise HTTPException(404, "Unknown session")
        seqs = sorted({r["turn_seq"] for r in rows})
        more, seqs = len(seqs) > turns, seqs[-turns:]
        return MessagePage(
            session_id=session_id,
            messages=[r for r in rows if r["turn_seq"] in seqs],
            next_cursor=seqs[0] if more else None,
        )

    @app.get("/actions")
    async def actions(
        ctx: Annotated[AppContext, Depends(get_ctx)], user_id: Annotated[str, Depends(current_user)]
    ) -> ActionPage:
        """The changes the customer asked for, newest first, and what became of them."""
        return ActionPage(actions=await ctx.executor.list(user_id))

    # -- cases that take days: the customer is told when something happens --------------------------------

    @app.post("/webhooks/carrier")
    async def carrier_webhook(
        request: Request,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        x_signature: Annotated[str | None, Header()] = None,
    ) -> dict[str, str]:
        """The carrier has news about a package. Only wakes the case; the worker fetches the news itself."""
        body = await request.body()
        if not valid(ctx.settings.webhook_secret, body, x_signature):
            raise HTTPException(401, "Invalid signature")
        try:
            event = CarrierWebhook.model_validate_json(body)
        except ValidationError:
            raise HTTPException(422, "Invalid event") from None
        new = await ctx.cases.ring(event.event_id, event.tracking_number)
        return {"status": "accepted" if new else "already known"}

    @app.post("/actions/{action_id}/confirm")
    async def confirm_action(
        action_id: str,
        body: ActionAnswer,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
    ) -> ActionAnswered:
        """Answer the question in a notification. There is no paused chat turn behind it, unlike /confirm."""
        if "\x00" in action_id or not await ctx.cases.owns_action(user_id, action_id):
            raise HTTPException(404, "Unknown action")
        action = await ctx.executor.confirm(action_id, user_id=user_id, approve=body.decision == "approve")
        await ctx.cases.wake_for_action(action_id)
        message = {
            "succeeded": f"Done: {action['summary']}.",
            "rejected": "Nothing was changed.",
            "expired": "This question has expired. Nothing was changed.",
            "superseded": "A newer request replaced this one. Nothing was changed by this one.",
            "executing": "The result is being checked. You do not have to ask again.",
            "unknown": "The request was sent and the result is being checked. You do not have to ask again.",
        }.get(action["status"], action["message"] or "This could not be done.")
        return ActionAnswered(action_id=action_id, status=action["status"], message=message)

    @app.get("/cases")
    async def cases(
        ctx: Annotated[AppContext, Depends(get_ctx)], user_id: Annotated[str, Depends(current_user)]
    ) -> CasePage:
        return CasePage(cases=await ctx.cases.of_customer(user_id))

    @app.get("/cases/{case_id}")
    async def case_timeline(
        case_id: str,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
    ) -> CaseTimeline:
        events = None if "\x00" in case_id else await ctx.cases.timeline(user_id, case_id)
        if events is None:
            raise HTTPException(404, "Unknown case")
        return CaseTimeline(case_id=case_id, events=events)

    @app.get("/notifications")
    async def notifications(
        ctx: Annotated[AppContext, Depends(get_ctx)], user_id: Annotated[str, Depends(current_user)]
    ) -> NotificationPage:
        return NotificationPage(notifications=await ctx.cases.notifications(user_id))

    @app.post("/notifications/read", status_code=204)
    async def notifications_read(
        body: ReadThrough,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
    ) -> None:
        await ctx.cases.mark_read(user_id, body.through)

    @app.get("/notifications/stream")
    async def notification_stream(
        ctx: Annotated[AppContext, Depends(get_ctx)],
        user_id: Annotated[str, Depends(current_user)],
        identity: Annotated[Identity, Depends(signed_in)],
        last_event_id: Annotated[int, Header()] = 0,
    ) -> EventSourceResponse:
        """Unread notifications, then new ones as they are written. The browser opened this connection, so
        the server can use it. A reconnecting browser sends the last id it saw and misses nothing."""

        async def events() -> AsyncIterator[dict[str, str]]:
            seen = last_event_id
            while dt.datetime.now(dt.UTC) < identity.expires_at:  # then the client signs in and reconnects
                for n in await ctx.cases.notifications(user_id, after=seen):
                    seen = n["id"]
                    data = Notification.model_validate(n).model_dump_json()
                    yield {"event": "notification", "id": str(seen), "data": data}
                await asyncio.sleep(1)  # any instance may have written it, so the database is asked

        return EventSourceResponse(events())

    # -- human agents --------------------------------------------------------------------------------------

    async def current_staff(identity: Annotated[Identity, Depends(signed_in)]) -> str:
        if identity.role != "staff":
            raise HTTPException(403, "Only for staff")
        return identity.id

    @app.get("/staff/tickets")
    async def staff_tickets(
        ctx: Annotated[AppContext, Depends(get_ctx)],
        _staff: Annotated[str, Depends(current_staff)],
        status: Literal["open", "closed"] = "open",
    ) -> dict[str, Any]:
        return {"tickets": await StaffDesk(ctx.pool).tickets(status)}

    @app.get("/staff/tickets/{ticket_id}")
    async def staff_ticket(
        ticket_id: str,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        _staff: Annotated[str, Depends(current_staff)],
    ) -> dict[str, Any]:
        """The handover: what the assistant did, what is open, what was refused and why."""
        found = None if "\x00" in ticket_id else await StaffDesk(ctx.pool).handover(ticket_id)
        if found is None:
            raise HTTPException(404, "Unknown ticket")
        return found

    @app.post("/staff/tickets/{ticket_id}/reply", status_code=204)
    async def staff_reply(
        ticket_id: str,
        body: TicketReply,
        ctx: Annotated[AppContext, Depends(get_ctx)],
        staff_id: Annotated[str, Depends(current_staff)],
    ) -> None:
        """Answer the customer, who gets it as a notification."""
        try:
            known = "\x00" not in ticket_id and await StaffDesk(ctx.pool).reply(
                ticket_id, staff_id, body.text.replace("\x00", ""), close=body.close
            )
        except TicketClosed:
            raise HTTPException(409, "This ticket is closed") from None
        if not known:
            raise HTTPException(404, "Unknown ticket")

    @app.get("/memory")
    async def show_memory(
        ctx: Annotated[AppContext, Depends(get_ctx)], user_id: Annotated[str, Depends(current_user)]
    ) -> CustomerMemory:
        return CustomerMemory(
            **await ctx.profiles.export(user_id), memories=await ctx.long_term.list_all(user_id)
        )

    @app.delete("/memory", status_code=204)
    async def delete_memory(
        ctx: Annotated[AppContext, Depends(get_ctx)], user_id: Annotated[str, Depends(current_user)]
    ) -> None:
        """Forget the customer: facts, profile, notes and memories. Conversations are kept."""
        await ctx.profiles.clear(user_id, ctx.long_term)

    return app


class BadRecording(Exception):
    pass


async def _recording(ws: WebSocket, max_seconds: float) -> AsyncIterator[bytes]:
    """The audio of one recording, up to the client's stop."""
    size, started = 0, time.monotonic()
    while True:
        try:
            async with asyncio.timeout(10):
                message = await ws.receive()
        except TimeoutError:
            raise BadRecording("No audio arrived for 10 seconds.") from None
        if time.monotonic() - started > max_seconds + 10:  # audio that trickles in keeps the provider waiting
            raise BadRecording(f"A recording can last {max_seconds:.0f} seconds.")
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code") or 1005)
        if (chunk := message.get("bytes")) is None:
            return  # {"type": "stop"}
        size += len(chunk)
        if size > max_seconds * BYTES_PER_SECOND:
            raise BadRecording(f"A recording can last {max_seconds:.0f} seconds.")
        if chunk:
            yield chunk


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)

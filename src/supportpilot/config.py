from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str | None = None
    # Production default. Local dev (.env) and CI override it with Haiku to save cost.
    anthropic_model: str = "claude-sonnet-5-5"
    llm_provider: Literal["anthropic", "rule_based"] = "anthropic"

    database_url: str = "postgresql://supportpilot:supportpilot@localhost:5432/supportpilot"
    redis_url: str = "redis://localhost:6379/0"

    # The model sees a rolling summary plus the recent messages in full. Past summary_trigger_messages
    # the oldest are folded into the summary (background call, fast_model) until memory_max_messages
    # are left; memory_hard_limit_messages caps the window if summaries keep failing.
    memory_max_messages: int = 20
    summary_trigger_messages: int = 30
    memory_hard_limit_messages: int = 60
    # Redis: how long the copy of the window and the token count live after the last turn. Conversations
    # themselves are kept in Postgres and do not expire.
    history_cache_ttl_seconds: int = 3600
    memory_ttl_seconds: int = 86_400

    # Upper bound on model <-> tool round trips within a single user turn.
    max_agent_steps: int = 8
    # "single": one agent holds every tool. "routed": a router sends each turn to
    # a specialist agent. Compared in docs/eval-report.md: the single agent completed more tasks,
    # mixed-intent and multi-turn ones above all, at a lower median latency and the same cost.
    # "team" (default): the single agent, plus a lead and three specialists for messages with many problems
    # (graph/team.py, docs/team.md). Without a Jev key it is the same as "single".
    agent_architecture: Literal["routed", "single", "team"] = "team"
    # Jev decides which messages are complex. Without a key, or if it does not answer: the single agent.
    typesafe_api_key: str | None = None
    jev_model: str = "jev-1.16.0"
    jev_url: str = "https://api.typesafe.ai/v1/systemone"
    team_threshold: float = 0.5

    # Small, fast model for query rewriting, agentic-RAG decisions, long-term memory extraction
    # and contextual-retrieval chunk context.
    fast_model: str = "claude-haiku-5-5"

    # Reliability. Transient failures are retried with exponential backoff; if the main model
    # still fails (or does not exist) the call is repeated on fallback_model.
    fallback_model: str = "claude-haiku-5-5"
    # Policy declines (stop_reason "refusal") on Sonnet 5.5 / Opus 5.5 are re-run by the API on its
    # default fallback model (server-side fallback, `fallbacks: "default"`). Haiku has none.
    server_side_fallback: bool = True
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3
    llm_retry_base_delay: float = 0.5
    llm_retry_max_delay: float = 8.0
    # Upper bound on tokens (input + output, including cached input) per conversation. Past it the
    # assistant ends politely and hands the conversation to a human. 0 disables the limit.
    conversation_token_limit: int = 200_000

    # Human-in-the-loop: a pending confirmation expires after this many seconds.
    confirmation_ttl_seconds: int = 900

    # The payment provider and the carrier: MCP servers in another process (supportpilot-commerce).
    commerce_url: str = "http://localhost:8100"
    commerce_timeout_seconds: float = 5.0
    # Refunds the assistant may make on its own (policy.py); anything above goes to a human.
    refund_limit_cents: int = 10_000
    refund_customer_limit_cents: int = 20_000  # per customer in 30 days
    # After this many refunds in a row without an answer from the provider, none is started for a while.
    refund_breaker_failures: int = 3
    refund_breaker_seconds: float = 300.0
    # A change whose sender died is picked up after this time (executor.py).
    action_lease_seconds: float = 30.0

    # Tokens are signed with this. Unset: a random one per process, so tokens end with it.
    jwt_secret: str | None = None
    jwt_minutes: float = 15.0
    # POST /auth/login gives a token to whoever names an id: for demos. A real deployment turns it off and
    # gets its tokens from an identity provider.
    demo_login: bool = True

    # Adds demo customers and orders that are missing at start-up; nothing that exists is changed. A volume
    # from an earlier version would otherwise lack the later ones. Turn it off together with demo_login.
    demo_data: bool = True

    # Speech (speech.py): a provider of its own, because Claude has none. Without a key it is off.
    dashscope_api_key: str | None = None
    speech_url: str = "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference"  # Singapore
    speech_recognition_model: str = "qwen-audio-3.1-asr-flash-streaming"
    speech_synthesis_model: str = "qwen-audio-3.1-tts-flash"
    speech_voice: str = "longanhuan_v3.1"  # speaks English; most other voices do not work in Singapore
    speech_max_seconds: float = 60.0  # of one recording

    # Cases that take days (cases.py). The carrier signs its webhook calls with this secret. A forged call
    # could only make us look at a case early: what the carrier said is always fetched from the carrier.
    webhook_secret: str = "dev-secret"
    case_check_seconds: float = 3600.0  # ask the carrier ourselves this often, if no webhook arrives
    case_remind_after_hours: float = 24.0
    case_give_up_after_hours: float = 72.0  # nobody answers: a human takes over; also how long a refund waits

    # Messages one customer may send per minute; more get a 429 before any model call. 0 disables it.
    rate_limit_per_minute: int = 10

    # Agentic RAG: decide whether to retrieve, grade the passages, rewrite and search again
    # (at most agentic_rag_max_rewrites extra rounds). Off by default: see docs/eval-report.md.
    agentic_rag: bool = False
    agentic_rag_max_rewrites: int = 2

    # Long-term memory (mem0, stored in pgvector): customer preferences and past issues across
    # sessions, extracted with fast_model.
    long_term_memory: bool = True
    # "session_idle": extract once a conversation has been quiet for session_idle_seconds, over all its
    # new turns. "turn": extract after every turn (before 2026-12; gate and cache apply to both).
    long_term_memory_trigger: Literal["session_idle", "turn"] = "session_idle"
    session_idle_seconds: int = 1800
    long_term_memory_top_k: int = 5
    # mem0 extraction (docs/eval-report.md, P5): cache mem0's fixed extraction prompt (default: -61%
    # cost per turn, recall unchanged); "rules" sends only turns that can carry a durable fact
    # (longterm.worth_remembering: a further -28%, but missed 2 of 22 facts, so off by default);
    # sync awaits the per-turn extraction before the reply (only to measure the background against).
    long_term_memory_gate: Literal["rules", "all"] = "all"
    long_term_memory_cache: bool = True
    long_term_memory_sync: bool = False
    mem0_collection: str = "mem0_memories"
    mem0_history_db: str = ".mem0/history.db"

    # Prompt-injection guard on customer messages and tool results.
    injection_guard: bool = True

    @property
    def settle_seconds(self) -> float:
        """Age at which an unanswered turn counts as finished: its confirmation has expired by then,
        with five minutes for an approval that arrived at the last moment to complete."""
        return self.confirmation_ttl_seconds + 300

    # Langfuse tracing: on when both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str | None = None
    langfuse_enabled: bool = True
    app_environment: str = "development"

    # Knowledge-base retrieval. Every stage can be switched off independently.
    retrieval_vector: bool = True
    retrieval_bm25: bool = True
    # "auto" uses ParadeDB pg_search when the extension is available, else Postgres full-text search.
    retrieval_bm25_backend: Literal["auto", "paradedb", "postgres_fts"] = "auto"
    retrieval_rerank: bool = True
    retrieval_contextual: bool = True
    retrieval_query_rewrite: bool = True
    retrieval_top_k: int = 5
    retrieval_candidates: int = 20  # per-retriever candidates before fusion / reranking
    retrieval_rrf_k: int = 60
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Load both models in the background at start-up (on in docker-compose.yml), not at the first question.
    preload_models: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()

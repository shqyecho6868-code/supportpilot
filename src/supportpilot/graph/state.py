from typing import Any, TypedDict


class TurnState(TypedDict, total=False):
    """State for one customer turn. One LangGraph thread == one turn."""

    user_id: str
    session_id: str
    user_message: str
    history: list[dict[str, Any]]  # recent messages of the conversation, plain text
    summary: str | None  # rolling summary of the turns before ``history``
    intent: str
    messages: list[dict[str, Any]]  # order agent transcript, Messages API param form
    pending_action: dict[str, Any] | None  # tool call awaiting human confirmation
    steps: int
    reply: str | None
    retrieval: dict[str, Any] | None  # knowledge agent: the search query and passages it used
    turn_id: str  # the LangGraph thread id; keys this turn's entry in short-term memory
    tokens_used: int  # tokens the conversation had used before this turn
    over_budget: bool  # the conversation token limit was reached during this turn
    injection: dict[str, Any] | None  # injection-guard verdict on the customer's message
    long_term: list[str]  # recalled long-term memories about this customer
    profile: str | None  # the customer's facts and profile
    cases: str | None  # cases that are open or ended lately, and what the customer was told last
    queued: list[dict[str, Any]]  # further changes of the same step, asked about one after the other
    problems: list[dict[str, str]]  # team: what the customer raised, and which specialist looks into it
    reports: list[dict[str, Any]]  # team: what the specialists found

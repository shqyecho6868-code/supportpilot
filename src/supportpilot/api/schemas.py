import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")

    @field_validator("message", mode="before")
    @classmethod
    def _without_nul(cls, value: object) -> object:
        return value.replace("\x00", "") if isinstance(value, str) else value  # Postgres cannot store it


class ConfirmRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=200)
    # Which question is answered: ``action_id`` of the confirmation request. One turn can ask several.
    action_id: str | None = Field(default=None, max_length=200)
    decision: Literal["approve", "reject"]


class ConfirmResponse(BaseModel):
    status: Literal["completed", "confirmation_required"]
    thread_id: str
    decision: Literal["approve", "reject"]
    reply: str | None = None
    confirmation: dict | None = None


class SessionInfo(BaseModel):
    session_id: str
    title: str | None  # start of the first message
    message_count: int
    created_at: dt.datetime
    last_active_at: dt.datetime


class SessionPage(BaseModel):
    sessions: list[SessionInfo]
    next_cursor: str | None = None


class StoredMessage(BaseModel):
    id: int
    turn_id: str
    role: Literal["user", "assistant"]
    content: str
    actions: list[str] = []  # what the system actually did during the turn
    status: Literal["received", "awaiting_confirmation", "completed", "failed"]
    created_at: dt.datetime


class MessagePage(BaseModel):
    session_id: str
    messages: list[StoredMessage]  # oldest first
    next_cursor: int | None = None  # pass as ``before`` for the previous page


class SearchHit(BaseModel):
    id: int
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: dt.datetime


class SearchPage(BaseModel):
    hits: list[SearchHit]
    next_cursor: int | None = None


class CustomerFact(BaseModel):
    key: str
    value: str
    valid_from: dt.datetime
    invalid_at: dt.datetime | None = None


class DailyNote(BaseModel):
    date: dt.date
    content: str


class CustomerMemory(BaseModel):
    profile: str
    facts: list[CustomerFact]  # outdated ones have ``invalid_at``
    daily_notes: list[DailyNote]
    memories: list[dict]


class ActionInfo(BaseModel):
    id: str
    tool: str
    target: str
    status: str
    summary: str | None
    message: str | None
    ticket_id: str | None
    created_at: dt.datetime
    finished_at: dt.datetime | None


class ActionPage(BaseModel):
    actions: list[ActionInfo]


class TicketReply(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    close: bool = False


class LoginRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class LoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    role: Literal["customer", "staff"]
    expires_in: int  # seconds


class ActionAnswer(BaseModel):
    decision: Literal["approve", "reject"]


class ActionAnswered(BaseModel):
    action_id: str
    status: str
    message: str


class CaseInfo(BaseModel):
    id: str
    order_id: str
    status: Literal["open", "closed", "handed_over"]
    waiting_for: Literal["carrier", "customer", "refund"] | None
    ticket_id: str | None
    created_at: dt.datetime
    closed_at: dt.datetime | None


class CasePage(BaseModel):
    cases: list[CaseInfo]


class CaseEvent(BaseModel):
    at: dt.datetime
    source: Literal["customer", "carrier", "agent", "system"]
    text: str


class CaseTimeline(BaseModel):
    case_id: str
    events: list[CaseEvent]  # oldest first


class Notification(BaseModel):
    id: int
    case_id: str | None
    text: str
    action_id: str | None  # to be answered with POST /actions/{action_id}/confirm
    created_at: dt.datetime


class NotificationPage(BaseModel):
    notifications: list[Notification]  # unread, oldest first


class ReadThrough(BaseModel):
    through: int  # id of the last notification the customer has seen


class CarrierWebhook(BaseModel):
    event_id: str = Field(min_length=1, max_length=200)
    tracking_number: str = Field(min_length=1, max_length=200)

-- Cases that take days (cases.py). Between two messages a case is only a row here: nothing runs and nothing
-- is kept in memory. Created by the API at start-up like 05; every statement must be safe to run again.

CREATE SEQUENCE IF NOT EXISTS case_seq START 1001;

CREATE TABLE IF NOT EXISTS cases (
    id           TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL REFERENCES customers(id),
    session_id   TEXT NOT NULL,
    order_id     TEXT NOT NULL REFERENCES orders(id),
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed', 'handed_over')),
    waiting_for  TEXT CHECK (waiting_for IN ('carrier', 'customer', 'refund')),
    action_id    TEXT,                         -- the refund the customer was asked about
    ticket_id    TEXT,
    steps        INTEGER NOT NULL DEFAULT 0,
    planned      JSONB,                        -- the step decided on, stored before it is carried out
    failures     INTEGER NOT NULL DEFAULT 0,   -- in a row, of the current step
    wake_at      TIMESTAMPTZ DEFAULT now(),    -- when to look at it even if nobody writes
    waiting_since TIMESTAMPTZ NOT NULL DEFAULT now(),
    lease_id     TEXT,                         -- one worker at a time; expires if that worker dies
    lease_until  TIMESTAMPTZ,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed_at    TIMESTAMPTZ
);
ALTER TABLE cases ADD COLUMN IF NOT EXISTS outcome TEXT;  -- how it was closed: package_found, refunded, ...
CREATE INDEX IF NOT EXISTS idx_cases_due ON cases(wake_at) WHERE status = 'open';
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_case_per_order ON cases(order_id) WHERE status = 'open';

-- Everything that happened in a case, in order: what the worker reads, and the timeline people see.
CREATE TABLE IF NOT EXISTS case_events (
    id          BIGSERIAL PRIMARY KEY,
    case_id     TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    source      TEXT NOT NULL CHECK (source IN ('customer', 'carrier', 'agent', 'system')),
    text        TEXT NOT NULL,
    external_id TEXT,                          -- the sender's id of a message: the same one counts once
    handled     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (case_id, external_id)
);

-- Webhook calls that were accepted. A repeated one is answered and ignored.
CREATE TABLE IF NOT EXISTS webhook_events (
    id          TEXT PRIMARY KEY,
    received_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Messages for customers who are not in a chat right now. Stored first, pushed if a page is open.
CREATE TABLE IF NOT EXISTS notifications (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES customers(id),
    case_id     TEXT REFERENCES cases(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    action_id   TEXT,                          -- to be confirmed with POST /actions/{id}/confirm
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    read_at     TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_notifications_unread ON notifications(user_id, id) WHERE read_at IS NULL;

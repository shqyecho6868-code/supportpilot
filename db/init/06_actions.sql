-- Every change the assistant makes or tries to make, as a state machine (executor.py). Created by the API
-- at start-up like 05; every statement must be safe to run again.
--
--   proposed -> pending_confirmation -> approved -> executing -> succeeded | failed | unknown
--   proposed -> denied                      (policy: not allowed, or a human has to decide)
--   pending_confirmation -> rejected | expired | superseded
--   pending_confirmation -> denied          (the situation changed between the question and the answer)
--   unknown -> succeeded | failed           (reconciliation)
--
-- "executing" is committed before the request leaves, so a crash can never leave a change that nobody
-- knows about: whatever is still executing after its lease is looked up like an unknown result.

CREATE TABLE IF NOT EXISTS action_requests (
    id             TEXT PRIMARY KEY,           -- also the idempotency key given to the tool and the provider
    user_id        TEXT NOT NULL REFERENCES customers(id),
    session_id     TEXT NOT NULL,
    turn_id        TEXT NOT NULL,
    tool           TEXT NOT NULL,
    target         TEXT NOT NULL,              -- what it is about: the order, or '' for a general ticket
    args           JSONB NOT NULL,             -- what the model asked for
    terms          JSONB NOT NULL DEFAULT '{}',-- what code worked out and the customer agreed to
    status         TEXT NOT NULL CHECK (status IN ('proposed', 'denied', 'pending_confirmation', 'approved',
                       'executing', 'succeeded', 'failed', 'unknown', 'rejected', 'expired', 'superseded')),
    code           TEXT,                       -- why it was denied or failed, for programs
    message        TEXT,                       -- the same in words
    needs_human    BOOLEAN NOT NULL DEFAULT FALSE,
    ticket_id      TEXT,
    result         JSONB,
    summary        TEXT,                       -- how it ended, for the customer
    announce       BOOLEAN NOT NULL DEFAULT FALSE, -- the conversation said "unknown": correct it once settled
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at     TIMESTAMPTZ,                -- of the question to the customer
    started_at     TIMESTAMPTZ,                -- when it was sent for the first time
    finished_at    TIMESTAMPTZ,
    lease_until    TIMESTAMPTZ,                -- one worker at a time sends or looks up
    next_check_at  TIMESTAMPTZ,
    checks         INTEGER NOT NULL DEFAULT 0
);
ALTER TABLE action_requests
    ADD COLUMN IF NOT EXISTS lease_id TEXT,         -- whose lease it is
    ADD COLUMN IF NOT EXISTS tool_call_id TEXT,     -- the model's tool call that asked for it
    ADD COLUMN IF NOT EXISTS staff_note TEXT;       -- for the human who takes over, never for the customer
CREATE INDEX IF NOT EXISTS idx_actions_user ON action_requests(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_actions_turn ON action_requests(turn_id);
CREATE INDEX IF NOT EXISTS idx_actions_open ON action_requests(status) WHERE status IN ('executing', 'unknown');
-- The last line of defence against refunding twice, whatever the code above it does: one refund per order
-- that was made, is being made, or may have been made.
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_refund_per_order ON action_requests(target)
    WHERE tool = 'refund_order' AND status IN ('approved', 'executing', 'unknown', 'succeeded');
-- A second address for the same order has to wait until the first change is settled; sending the first one
-- again would otherwise overwrite the second.
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_open_address_per_order ON action_requests(target)
    WHERE tool = 'update_address' AND status IN ('approved', 'executing', 'unknown');

-- Append-only history of the state machine, written by the trigger below.
CREATE TABLE IF NOT EXISTS action_events (
    id          BIGSERIAL PRIMARY KEY,
    action_id   TEXT NOT NULL REFERENCES action_requests(id) ON DELETE CASCADE,
    from_status TEXT,
    to_status   TEXT NOT NULL,
    code        TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS idx_action_events ON action_events(action_id, id);
CREATE INDEX IF NOT EXISTS idx_action_events_time ON action_events(created_at);

CREATE OR REPLACE FUNCTION guard_action_request() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        -- What the customer agreed to cannot change afterwards.
        IF (NEW.user_id, NEW.turn_id, NEW.tool, NEW.target, NEW.args, NEW.terms)
           IS DISTINCT FROM (OLD.user_id, OLD.turn_id, OLD.tool, OLD.target, OLD.args, OLD.terms) THEN
            RAISE EXCEPTION 'action % is immutable', OLD.id;
        END IF;
        IF NEW.status = OLD.status THEN
            RETURN NEW;
        END IF;
        IF NOT (OLD.status, NEW.status) IN (
            ('proposed', 'pending_confirmation'), ('proposed', 'denied'), ('proposed', 'approved'),
            ('pending_confirmation', 'approved'), ('pending_confirmation', 'rejected'),
            ('pending_confirmation', 'expired'), ('pending_confirmation', 'superseded'),
            ('pending_confirmation', 'denied'), ('approved', 'executing'),
            ('executing', 'succeeded'), ('executing', 'failed'), ('executing', 'unknown'),
            ('unknown', 'succeeded'), ('unknown', 'failed')) THEN
            RAISE EXCEPTION 'action %: % -> % is not allowed', OLD.id, OLD.status, NEW.status;
        END IF;
    END IF;
    INSERT INTO action_events (action_id, from_status, to_status, code)
    VALUES (NEW.id, CASE WHEN TG_OP = 'UPDATE' THEN OLD.status END, NEW.status, NEW.code);
    RETURN NEW;
END $$;
-- After the row is written, so the event's foreign key holds.
CREATE OR REPLACE TRIGGER trg_action_request AFTER INSERT OR UPDATE ON action_requests
    FOR EACH ROW EXECUTE FUNCTION guard_action_request();

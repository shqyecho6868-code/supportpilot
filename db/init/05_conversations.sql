-- Conversations and customer memory. Created by the API at start-up (db.ensure_conversation_schema),
-- so an existing data volume gets the tables too; every statement must be safe to run again.

CREATE TABLE IF NOT EXISTS conversations (
    id                  TEXT PRIMARY KEY,
    user_id             TEXT NOT NULL REFERENCES customers(id),
    -- Bumped by every change to what the next turn will see; a cached window is valid only for the
    -- version it was built from.
    version             BIGINT NOT NULL DEFAULT 0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Long-term memory extraction: turns up to extracted_through are done; extract_after is when the
    -- rest is due (NULL: nothing to do). A worker holds the lease while it calls the model, and
    -- batch_through pins the batch, so a retry after a crash covers exactly the same turns.
    extracted_through   BIGINT NOT NULL DEFAULT 0,
    extract_after       TIMESTAMPTZ,
    extraction_attempts INTEGER NOT NULL DEFAULT 0,
    batch_through       BIGINT,
    lease_id            TEXT,
    lease_until         TIMESTAMPTZ,
    UNIQUE (id, user_id)
);
-- Added later: CREATE TABLE IF NOT EXISTS does not change a table that is already there.
ALTER TABLE conversations
    -- After a failed summary: do not try again before this many turns are uncovered.
    ADD COLUMN IF NOT EXISTS summary_retry_turns INTEGER NOT NULL DEFAULT 0,
    -- Answers in a row the extraction could not use; each one halves the next batch.
    ADD COLUMN IF NOT EXISTS unusable_answers INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, last_active_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_conversations_due ON conversations(extract_after) WHERE extract_after IS NOT NULL;

CREATE TABLE IF NOT EXISTS messages (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    turn_id     TEXT NOT NULL,
    turn_seq    BIGINT NOT NULL,      -- id of the turn's customer message: the order of turns
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    actions     JSONB NOT NULL DEFAULT '[]',
    status      TEXT NOT NULL CHECK (status IN ('received', 'awaiting_confirmation', 'completed', 'failed')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (turn_id, role),           -- one reply per turn, however it ends
    -- A message always belongs to the owner of its conversation.
    FOREIGN KEY (session_id, user_id) REFERENCES conversations(id, user_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_turns ON messages(session_id, turn_seq);
CREATE INDEX IF NOT EXISTS idx_messages_user_time ON messages(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_fts ON messages USING gin (to_tsvector('english', content));

-- Rolling summary of the turns that no longer fit in the window.
CREATE TABLE IF NOT EXISTS conversation_summaries (
    session_id       TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    covered_through  BIGINT NOT NULL,
    content          TEXT NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS daily_notes (
    user_id          TEXT NOT NULL REFERENCES customers(id),
    note_date        DATE NOT NULL,        -- UTC day
    content          TEXT NOT NULL,        -- '' when nothing was worth noting
    covered_through  BIGINT NOT NULL,      -- last turn_seq read; a later turn that day makes it stale
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, note_date)
);

CREATE TABLE IF NOT EXISTS customer_profiles (
    user_id     TEXT PRIMARY KEY REFERENCES customers(id),
    summary     TEXT NOT NULL DEFAULT '',
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    cleared_at  TIMESTAMPTZ                -- the customer deleted their memory: ignore older messages
);

-- Single-valued facts with validity. A change closes the old row instead of deleting it.
CREATE TABLE IF NOT EXISTS customer_facts (
    id           BIGSERIAL PRIMARY KEY,
    user_id      TEXT NOT NULL REFERENCES customers(id),
    key          TEXT NOT NULL,
    value        TEXT NOT NULL,
    valid_from   TIMESTAMPTZ NOT NULL,
    invalid_at   TIMESTAMPTZ,
    source_turn  TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_customer_facts_current
    ON customer_facts(user_id, key) WHERE invalid_at IS NULL;

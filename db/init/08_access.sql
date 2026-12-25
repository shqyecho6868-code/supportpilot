-- Who may see what. Created by the API at start-up like 05; every statement must be safe to run again.
--
-- Requests made for a customer run as the role supportpilot_customer, with the customer's id in the setting
-- app.user_id (db.as_customer). The policies below then hide everybody else's rows, even from a query that
-- forgot its WHERE. The API's own login is the owner of the tables and is not limited: background jobs work
-- for all customers.

DO $$ BEGIN
    CREATE ROLE supportpilot_customer NOLOGIN;
EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL;  -- roles are shared by all databases
END $$;

CREATE TABLE IF NOT EXISTS staff (
    id    TEXT PRIMARY KEY,
    name  TEXT NOT NULL
);
INSERT INTO staff (id, name) VALUES ('staff_001', 'Sam') ON CONFLICT DO NOTHING;

-- What human agents answered. The customer gets each one as a notification.
CREATE TABLE IF NOT EXISTS ticket_replies (
    id          BIGSERIAL PRIMARY KEY,
    ticket_id   TEXT NOT NULL REFERENCES tickets(id) ON DELETE CASCADE,
    staff_id    TEXT NOT NULL REFERENCES staff(id),
    text        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_ticket_replies_ticket ON ticket_replies(ticket_id, id);

DO $$
DECLARE
    rule RECORD;
BEGIN
    FOR rule IN SELECT * FROM (VALUES
        ('customers',              'id = current_setting(''app.user_id'', true)'),
        ('orders',                 'customer_id = current_setting(''app.user_id'', true)'),
        ('tickets',                'customer_id = current_setting(''app.user_id'', true)'),
        ('idempotency_keys',       'user_id = current_setting(''app.user_id'', true)'),
        ('conversations',          'user_id = current_setting(''app.user_id'', true)'),
        ('messages',               'user_id = current_setting(''app.user_id'', true)'),
        ('daily_notes',            'user_id = current_setting(''app.user_id'', true)'),
        ('customer_profiles',      'user_id = current_setting(''app.user_id'', true)'),
        ('customer_facts',         'user_id = current_setting(''app.user_id'', true)'),
        ('action_requests',        'user_id = current_setting(''app.user_id'', true)'),
        ('cases',                  'user_id = current_setting(''app.user_id'', true)'),
        ('notifications',          'user_id = current_setting(''app.user_id'', true)'),
        -- Rows without an owner of their own: visible if what they belong to is.
        ('order_events',           'EXISTS (SELECT 1 FROM orders o WHERE o.id = order_id)'),
        ('case_events',            'EXISTS (SELECT 1 FROM cases c WHERE c.id = case_id)'),
        ('ticket_replies',         'EXISTS (SELECT 1 FROM tickets t WHERE t.id = ticket_id)')
    ) AS rules(tab, visible) LOOP
        IF NOT (SELECT relrowsecurity FROM pg_class WHERE oid = rule.tab::regclass) THEN
            EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', rule.tab);  -- locks the table
        END IF;
        IF NOT EXISTS (SELECT 1 FROM pg_policies
                       WHERE schemaname = current_schema() AND tablename = rule.tab AND policyname = 'own_rows')
        THEN
            EXECUTE format('CREATE POLICY own_rows ON %I TO supportpilot_customer USING (%s)',
                           rule.tab, rule.visible);
        END IF;
        EXECUTE format('GRANT SELECT ON %I TO supportpilot_customer', rule.tab);
    END LOOP;
END $$;

-- What a customer's request may change, and nothing else: no amounts, no states of actions.
GRANT UPDATE (shipping_address, updated_at) ON orders TO supportpilot_customer;
GRANT INSERT ON order_events, idempotency_keys, tickets, cases, case_events TO supportpilot_customer;
GRANT UPDATE (description, priority) ON tickets TO supportpilot_customer;
GRANT UPDATE (wake_at) ON cases TO supportpilot_customer;
GRANT UPDATE (read_at) ON notifications TO supportpilot_customer;
GRANT USAGE ON SEQUENCE ticket_seq, case_seq, case_events_id_seq, order_events_id_seq TO supportpilot_customer;

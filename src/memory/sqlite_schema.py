"""SQLite schema initialization for durable local conversation storage."""

from __future__ import annotations

import sqlite3


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversation_state (
    conversation_id TEXT PRIMARY KEY,
    spec_state TEXT NOT NULL,
    execution_state TEXT NOT NULL,
    micro_state_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    inbound_type TEXT NOT NULL,
    inbound_payload_json TEXT NOT NULL,
    spec_state_before TEXT NOT NULL,
    spec_state_after TEXT NOT NULL,
    micro_state_json TEXT,
    classification_json TEXT,
    compliance_json TEXT,
    policy_json TEXT,
    action_json TEXT,
    outbound_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_conversation_turns_conversation
ON conversation_turns (conversation_id, turn_index);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_events_conversation
ON audit_events (conversation_id, timestamp);

CREATE TABLE IF NOT EXISTS execution_traces (
    trace_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_execution_traces_conversation
ON execution_traces (conversation_id, turn_index);

CREATE TABLE IF NOT EXISTS trace_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    name TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    input_payload_json TEXT NOT NULL,
    output_payload_json TEXT NOT NULL,
    FOREIGN KEY (trace_id) REFERENCES execution_traces(trace_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_trace_steps_trace
ON trace_steps (trace_id, step_index);

CREATE TABLE IF NOT EXISTS model_registry (
    component TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_updates (
    update_id TEXT PRIMARY KEY,
    component TEXT NOT NULL,
    version TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    description TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_model_updates_timestamp
ON model_updates (timestamp);

CREATE TABLE IF NOT EXISTS compliance_examples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(category, text)
);

CREATE INDEX IF NOT EXISTS idx_compliance_examples_category
ON compliance_examples (category);

CREATE TABLE IF NOT EXISTS demo_borrower_profiles (
    conversation_id TEXT PRIMARY KEY,
    borrower_id TEXT NOT NULL,
    full_name TEXT NOT NULL,
    preferred_language TEXT,
    zone TEXT,
    dpd INTEGER,
    pos REAL,
    tos REAL,
    settlement_floor REAL,
    registered_mobile_last4 TEXT,
    aadhaar_last4 TEXT,
    metadata_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_demo_borrower_profiles_borrower
ON demo_borrower_profiles (borrower_id);
"""


_MIGRATIONS = [
    "ALTER TABLE demo_borrower_profiles ADD COLUMN aadhaar_last4 TEXT",
]


def initialize_database(connection: sqlite3.Connection) -> None:
    """Create all durable conversation tables if they do not already exist."""
    connection.executescript(SCHEMA_SQL)
    for stmt in _MIGRATIONS:
        try:
            connection.execute(stmt)
        except sqlite3.OperationalError:
            pass
    connection.commit()

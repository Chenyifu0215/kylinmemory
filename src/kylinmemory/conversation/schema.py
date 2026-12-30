"""Canonical messages, optional replay details and the memory projection."""
from kylinmemory.common.scope import SCOPE_SQL

SCHEMA_SQL = SCOPE_SQL + """
CREATE TABLE IF NOT EXISTS state_meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_ref INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT, timestamp REAL NOT NULL,
    memory_content TEXT, recorded_at_ms INTEGER
);
CREATE INDEX IF NOT EXISTS messages_history ON messages(session_ref,id);
CREATE INDEX IF NOT EXISTS messages_latest ON messages(session_ref,timestamp);
CREATE INDEX IF NOT EXISTS messages_capture ON messages(session_ref,recorded_at_ms)
    WHERE recorded_at_ms IS NOT NULL;
CREATE TABLE IF NOT EXISTS message_details (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS message_imports (
    session_ref INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    external_id TEXT NOT NULL,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    PRIMARY KEY(session_ref,external_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS l0_capture_checkpoints (
    session_ref INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    last_captured_timestamp INTEGER NOT NULL, capture_floor INTEGER NOT NULL,
    last_recorded_at_ms INTEGER NOT NULL
);
CREATE VIEW IF NOT EXISTS l0_conversations AS
    SELECT m.id AS message_id,m.session_ref,s.session_id,team_id,user_id,agent_id,task_id,
           m.role,coalesce(m.memory_content,m.content) AS message_text,m.recorded_at_ms,
           CAST(round(m.timestamp*1000) AS INTEGER) AS timestamp
    FROM messages m JOIN sessions s ON s.id=m.session_ref JOIN l1_scopes USING(scope_id)
    WHERE m.recorded_at_ms IS NOT NULL;

CREATE TEMP VIEW IF NOT EXISTS history_sessions AS
    SELECT s.session_id AS id,s.id AS session_ref,s.source,u.user_id,s.started_at,
           s.parent_session_id,s.title,s.model,s.model_config,s.system_prompt,
           s.input_tokens,s.output_tokens,s.cache_read_tokens,s.cache_write_tokens,s.reasoning_tokens,
           (SELECT count(*) FROM messages WHERE session_ref=s.id) AS message_count,
           (SELECT coalesce(sum(CASE json_type(d.payload,'$.tool_calls')
                  WHEN 'array' THEN json_array_length(d.payload,'$.tool_calls')
                  WHEN 'object' THEN 1 ELSE 0 END),0)
             FROM messages m JOIN message_details d ON m.id=d.message_id WHERE m.session_ref=s.id)
             AS tool_call_count
    FROM sessions s JOIN l1_scopes u USING(scope_id)
    WHERE u.team_id=scope_part(0) AND u.user_id=scope_part(1)
      AND u.agent_id=scope_part(2) AND u.task_id=scope_part(3);
CREATE TEMP VIEW IF NOT EXISTS history_messages AS
    SELECT m.id,s.id AS session_id,m.role,m.content,m.timestamp,d.payload,
           json_extract(d.payload,'$.tool_name') AS tool_name,
           json_extract(d.payload,'$.tool_calls') AS tool_calls
    FROM messages m JOIN history_sessions s ON m.session_ref=s.session_ref
    LEFT JOIN message_details d ON d.message_id=m.id;
"""


def history_index(name, tokenizer):
    return f"""
    CREATE VIRTUAL TABLE IF NOT EXISTS {name} USING fts5(
        content,content='messages',content_rowid='id',tokenize='{tokenizer}');
    CREATE TRIGGER IF NOT EXISTS {name}_insert AFTER INSERT ON messages BEGIN
        INSERT INTO {name}(rowid,content) VALUES(new.id,new.content);
    END;
    CREATE TRIGGER IF NOT EXISTS {name}_delete AFTER DELETE ON messages BEGIN
        INSERT INTO {name}({name},rowid,content) VALUES('delete',old.id,old.content);
    END;
    """

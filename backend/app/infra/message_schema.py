"""首次升级旧库时按原有顺序回填序号。新库由 metadata 创建。"""
from sqlalchemy import inspect


def upgrade_message_schema(engine):
    with engine.begin() as conn:
        pg = conn.dialect.name == "postgresql"
        if pg:
            conn.exec_driver_sql("SELECT pg_advisory_xact_lock(68490121)")
        inspector = inspect(conn)
        if not inspector.has_table("chat_messages"):
            return
        if "message_seq" in {c["name"] for c in inspector.get_columns("chat_messages")}:
            return
        if not pg:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        conn.exec_driver_sql("ALTER TABLE chat_messages ADD COLUMN message_seq BIGINT")
        conn.exec_driver_sql("""
            WITH ranked AS (
                SELECT id, ROW_NUMBER() OVER (
                    PARTITION BY session_id ORDER BY created_at, id
                ) AS seq FROM chat_messages
            )
            UPDATE chat_messages SET message_seq = ranked.seq
            FROM ranked WHERE ranked.id = chat_messages.id
        """)
        if pg:
            conn.exec_driver_sql("ALTER TABLE chat_messages ALTER COLUMN message_seq SET NOT NULL")
        conn.exec_driver_sql(
            "CREATE UNIQUE INDEX uq_chat_messages_seq ON chat_messages(session_id, message_seq)"
        )

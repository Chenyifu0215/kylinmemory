"""Exercise the shared SQLite connection across session features."""
from contextlib import closing

from kylinmemory.conversation.storage import SessionDB


def test_session_features_survive_reopen(tmp_path):
    path = tmp_path / "state.db"
    with closing(SessionDB(path)) as db:
        db.create_session("s", "cli")
        db.append_message("s", "user", "telescope calibration")
        db.start_task_run("run", "s", "calibrate")
        assert db.request_handoff("s", "telegram")
        db.apply_telegram_topic_migration()
        db.bind_telegram_topic(chat_id="1", thread_id="2", user_id="3", session_key="key", session_id="s")

    with closing(SessionDB(path)) as db:
        assert db.search_messages("telescope")[0]["session_id"] == "s"
        assert db.get_task_run("run")["session_id"] == "s"
        assert db.get_handoff_state("s")["state"] == "pending"
        assert db.get_telegram_topic_binding(chat_id="1", thread_id="2")["session_id"] == "s"

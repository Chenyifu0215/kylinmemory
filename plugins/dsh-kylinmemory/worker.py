"""DSH JSONL adapter. The host supplies opaque workspace and session identifiers."""
import json
import re
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

from kylinmemory import MemorySystem
from kylinmemory.retrieval.router import QueryRouter
from kylinmemory.security.redact import redact_sensitive_text


def cleaned(text):
    return redact_sensitive_text(text[:16000], force=True).strip()


def local_matches(db, query, session):
    """Search only original user text in other conversations of this workspace."""
    words = re.findall(r"[a-zA-Z0-9_]{3,}|[\u3400-\u9fff]{2,}", query[:512])
    terms = []
    for word in words:
        if word.isascii():
            if word.lower() not in {"what", "how", "the", "and", "did", "was", "you", "for", "with"}:
                terms.append(word)
        else:
            width = min(len(word), 3)
            terms.extend(word[i:i+width] for i in range(len(word)-width+1))
    hits = {}
    for term in list(dict.fromkeys(terms))[:12]:
        for row in db.search_messages(term, role_filter=["user"], limit=6, sort="newest"):
            if row["session_id"] == session:
                continue
            text = row["snippet"].replace(">>>", "").replace("<<<", "").strip()
            if text:
                hits[text] = hits.get(text, 0) + 1
    return [cleaned(text)[:420] for text in sorted(hits, key=hits.get, reverse=True)[:3]]


class Worker:
    def __init__(self, home):
        self.home = Path(home)
        self.sessions = OrderedDict()
        self.config = {"memory": {"atom": {"enabled": True, "embedding": {"mode": "disabled"}}},
                       "user_profile": {"enabled": False}}
        model_path = self.home / "model.yaml"
        self.online = model_path.is_file()
        if self.online:
            import yaml
            settings = yaml.safe_load(model_path.read_text(encoding="utf-8-sig"))
            if not isinstance(settings, dict) or not settings.get("model"):
                raise ValueError("Missing model configuration")
            self.config.update(settings)

    def dispatch(self, method, workspace, session, **params):
        if not all(re.fullmatch("[a-f0-9]{64}", part) for part in (workspace, session)):
            raise ValueError("Invalid scope")
        key = (workspace, session)
        if method == "release":
            system = self.sessions.pop(key, None)
            if system:
                system.close()
            return True
        if method not in ("observe", "context", "status"):
            raise ValueError("Unknown method")
        if key not in self.sessions:
            if len(self.sessions) >= 6:
                self.sessions.popitem(last=False)[1].close()
            self.sessions[key] = MemorySystem(
                home=self.home / "workspaces" / workspace, config=self.config,
                session_id=session, platform="dsh", user_id="local",
                agent_context="primary" if self.online else "capture_only",
            )
        self.sessions.move_to_end(key)
        system = self.sessions[key]
        if method == "status":
            return system.status()
        if method == "observe":
            user = cleaned(params["user"])
            if not user:
                return False
            system.observe(user, cleaned(params["assistant"]))
            return True
        query = cleaned(params["query"])
        if QueryRouter.route(query) == "skip":
            return ""
        result = {}
        if self.online:
            context = system.context(query)
            if context["system"]:
                result["profile"] = cleaned(context["system"])[:550]
            if context["recall"]:
                result["recall"] = cleaned(context["recall"])[:1000]
        if not result.get("recall"):
            matches = local_matches(system.session_db, query, session)
            if matches:
                result["earlier_user_messages"] = matches
        return json.dumps(result, ensure_ascii=False) if result else ""

    def close(self):
        while self.sessions:
            self.sessions.popitem()[1].close()


def self_test():
    with tempfile.TemporaryDirectory() as home:
        worker = Worker(home)
        try:
            assert worker.dispatch("observe", "a"*64, "1"*64, user="星桥项目首选 PostgreSQL", assistant="收到")
            assert worker.dispatch("status", "a"*64, "1"*64)["l0"] >= 1
            query = "星桥项目用了什么数据库？"
            assert "PostgreSQL" in worker.dispatch("context", "a"*64, "2"*64, query=query)
            assert not worker.dispatch("context", "b"*64, "2"*64, query=query)
        finally:
            worker.close()
    print("KylinMemory DSH offline self-test passed")


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        self_test()
    else:
        worker = Worker(sys.argv[1])
        try:
            for line in sys.stdin:
                request_id = None
                try:
                    request = json.loads(line)
                    request_id = request["id"]
                    result = worker.dispatch(request["method"], **request["params"])
                    response = {"id": request_id, "result": result}
                except Exception as error:
                    response = {"id": request_id, "error": type(error).__name__}
                print(json.dumps(response, ensure_ascii=False), flush=True)
        finally:
            worker.close()

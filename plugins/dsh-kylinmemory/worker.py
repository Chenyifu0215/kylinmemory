"""DSH JSONL adapter. The host supplies opaque workspace and session identifiers."""
import json
import re
import secrets
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

from kylinmemory import MemorySystem
from kylinmemory.atom.extraction import _clean_keywords
from kylinmemory.atom.preprocessing import should_extract_l1
from kylinmemory.retrieval.router import QueryRouter
from kylinmemory.security.redact import redact_sensitive_text


def cleaned(text):
    return redact_sensitive_text(text[:16000], force=True).strip()


def local_context(system, query):
    """Use the same scoped L1 ranking and L0 evidence filters as the SDK."""
    provider = system.provider
    scope = dict(team_id=system.team_id, agent_id=system.agent_id, user_id=provider.user_key,
                 task_id=system.task_id, session_id=None, exact_scope=True)
    pipeline = provider._pipeline
    try:
        hits, evidence = pipeline.recall_bundle(
            query, **scope, limit=12, include_l0=True, l0_limit=24, allow_assist=False,
        )
    except Exception:
        # Keep raw recall available if the fact index fails. Still respect
        # expiration and replacement, even when falling back to L0.
        from kylinmemory.common.timestamps import utc_iso
        rows = system.memory_db.search_l0_scoped(
            query, team_id=system.team_id, agent_id=system.agent_id, user_id=provider.user_key,
            task_id=system.task_id, limit=24,
        )
        evidence = pipeline.atoms.engine._current_evidence(rows, dict(scope, valid_at=utc_iso()))
        hits = []
    facts = [cleaned(atom.content)[:400] for atom, _ in hits if atom.sessionId != system.session_id]
    messages = [cleaned(row.content)[:420] for row in evidence
                if row.role == "user" and row.session_id != system.session_id]
    result = {}
    if facts:
        result["facts"] = facts[:2]
    if messages:
        result["earlier_user_messages"] = list(dict.fromkeys(messages))[:3]
    return result


def labels(fact, field, limit):
    values = fact.get(field)
    if not isinstance(values, list):
        return []
    return [cleaned(value) for value in values[:limit] if isinstance(value, str) and len(value) <= 100]


class Worker:
    def __init__(self, home):
        self.home = Path(home)
        self.sessions = OrderedDict()
        self.jobs = OrderedDict()
        self.config = {"memory": {"atom": {"enabled": True}},
                       "user_profile": {"enabled": False}}
        model_path = self.home / "model.yaml"
        offline = (self.home.parent.parent / "offline.flag").exists()
        self.online = not offline and model_path.is_file()
        self.native = not offline and not self.online
        if not self.online:
            # No independent API call for the conflict resolver or scene generation.
            self.config["memory"]["atom"].update(enable_dedup=False, scenario={"enabled": False})
        if self.online:
            import yaml
            settings = yaml.safe_load(model_path.read_text(encoding="utf-8-sig"))
            if not isinstance(settings, dict) or not settings.get("model"):
                raise ValueError("Missing model configuration")
            self.config.update(settings)

    def persist(self, system, key, ticket, facts):
        # Bind evidence to a previously committed user message, never to model-supplied IDs.
        if not self.native or self.jobs.get(ticket, (None,))[0] != key:
            return False
        _, evidence = self.jobs.pop(ticket)
        if not isinstance(facts, list) or not 1 <= len(facts) <= 3:
            return False
        candidates = []
        for fact in facts:
            content = fact.get("content")
            if fact.get("type") not in ("persona", "episodic") or not isinstance(content, str):
                return False
            if not content.strip() or len(content) > 400:
                return False
            item = dict(type=fact["type"], content=cleaned(content), priority=75)
            item["keywords"] = _clean_keywords(labels(fact, "keywords", 12))
            item["entities"] = labels(fact, "entities", 5)
            scene = fact.get("scene_name")
            if isinstance(scene, str) and len(scene) <= 80:
                item["scene_name"] = cleaned(scene)
            if item not in candidates:
                candidates.append(item)
        provider = system.provider
        result = provider._pipeline.persist_candidates(
            candidates, [evidence], session_id=system.session_id,
            session_key=provider._scheduler_key(system.session_id), user_id=provider.user_key,
            team_id=system.team_id, agent_id=system.agent_id, task_id=system.task_id,
        )
        return bool(result["written"])

    def dispatch(self, method, workspace, session, **params):
        if not all(re.fullmatch("[a-f0-9]{64}", part) for part in (workspace, session)):
            raise ValueError("Invalid scope")
        key = (workspace, session)
        if method == "release":
            system = self.sessions.pop(key, None)
            if system:
                system.close()
            return True
        if method not in ("observe", "context", "status", "persist"):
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
        if method == "persist":
            return self.persist(system, key, **params)
        if method == "status":
            return system.status()
        if method == "observe":
            user = cleaned(params["user"])
            if not user:
                return False
            receipt = system.observe(user, cleaned(params["assistant"]))
            if (self.native and params.get("native") and len(user) >= 6
                    and should_extract_l1(user) and QueryRouter.route(user) != "skip"):
                ticket = secrets.token_hex(16)
                if len(self.jobs) >= 12:
                    self.jobs.popitem(last=False)
                evidence = dict(id=receipt["message_ids"][0], role="user", content=user,
                                session_id=session)
                self.jobs[ticket] = (key, evidence)
                return {"ticket": ticket, "input": user[:4000]}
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
        else:
            result = local_context(system, query)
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

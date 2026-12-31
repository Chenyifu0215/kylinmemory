"""DSH JSONL adapter. The host supplies opaque workspace and session identifiers."""
import json
import re
import sys
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

if sys.platform == "win32" and __name__ == "__main__":
    import runpy

    launcher = Path(__file__).resolve().parents[2] / "windows" / "launch.py"
    runpy.run_path(str(launcher))["activate"]()

from kylinmemory import MemorySystem
from kylinmemory.retrieval.router import QueryRouter
from kylinmemory.security.redact import redact_sensitive_text
from kylinmemory.user_profile.prompting import render_profile_prompt
from kylinmemory.user_profile.storage import ProfileDecryptionError, ProfileNotFoundError


def cleaned(text):
    return redact_sensitive_text(text[:16000], force=True).strip()


def profile_context(system):
    # A foreground read must never create an empty profile over a concurrent update.
    runtime = system.agent._user_profile_runtime
    if runtime is None:
        return ""
    try:
        profile = runtime.service.profile(runtime.user_id)
    except (ProfileNotFoundError, ProfileDecryptionError, OSError):
        return ""
    if not any(not e.archived and e.confidence >= runtime.min_confidence for e in profile.entries.values()):
        return ""
    return render_profile_prompt(profile, min_confidence=runtime.min_confidence, max_chars=2000)


def local_context(system, query, *, full=False):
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
    current = pipeline.atoms.session_atom_ids(system.session_id) if hits else set()
    facts = [cleaned(atom.content)[:400] for atom, _ in hits if atom.id not in current]
    messages = [cleaned(row.content)[:420] for row in evidence
                if row.role == "user" and row.session_id != system.session_id]
    result = {}
    if facts:
        result["facts"] = facts[:2]
    if messages:
        result["earlier_user_messages"] = list(dict.fromkeys(messages))[:3]
    if full:
        profile = profile_context(system)
        if profile:
            result['profile'] = cleaned(profile)[:2000]
        summaries = pipeline.recall_scene_summaries(query, **scope)
        if summaries:
            result['scenes'] = [cleaned(item) for item in summaries]
        navigation = system.manager.build_system_prompt()
        if navigation:
            result['navigation'] = cleaned(navigation)[:1200]
    return result


class HostClient:
    """Chat client for the core. Request IDs select the route in the DSH host."""

    def __init__(self, ask):
        self.chat = SimpleNamespace(completions=self)
        self.ask = ask
        self.failed = False

    def create(self, *, messages, tools, **options):
        if self.failed:
            raise RuntimeError("DSH model unavailable")
        function, = [tool["function"] for tool in tools]
        name = function["name"]
        task = dict(name=name, parameters=function["parameters"],
                    maxTokens=min(8192, int(options.get("max_tokens") or 4096)),
                    messages=[dict(role=m["role"], content=redact_sensitive_text(m["content"], force=True))
                              for m in messages])
        try:
            arguments = self.ask(task)
            if not isinstance(arguments, dict):
                raise ValueError("Invalid DSH tool response")
        except Exception:
            self.failed = True
            raise
        tool = SimpleNamespace(function=SimpleNamespace(
            name=name, arguments=json.dumps(arguments, ensure_ascii=False)))
        message = SimpleNamespace(content=None, tool_calls=[tool])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class Worker:
    def __init__(self, home):
        self.home = Path(home)
        self.sessions = OrderedDict()
        model_path = self.home / "model.yaml"
        self.offline = (self.home.parent.parent / "offline.flag").exists()
        self.native = not self.offline and not model_path.is_file()
        self.config = {"memory": {"atom": {"enabled": True}},
                       "user_profile": {"enabled": not self.offline}}
        if self.native:
            # Each job has its own DSH route. Drain it before relinquishing that route.
            self.config["model"] = {"model": "dsh-current", "provider": "custom"}
            self.config["memory"]["atom"].update(
                enable_dedup=True, enable_warmup=False, l1_idle_timeout_seconds=0,
                max_attempts=2, retry_base_delay_seconds=0,
                scenario=dict(enabled=True, llm_enabled=True, l2_max_interval_seconds=0,
                              l2_delay_after_l1_seconds=3600))
            self.config["user_profile"].update(max_attempts=2, retry_base_delay_seconds=0)
        elif not self.offline:
            import yaml
            settings = yaml.safe_load(model_path.read_text(encoding="utf-8-sig"))
            if not isinstance(settings, dict) or not settings.get("model"):
                raise ValueError("Missing model configuration")
            self.config.update(settings)

    def open(self, workspace, session, **kwargs):
        return MemorySystem(home=self.home / "workspaces" / workspace, config=self.config,
                            session_id=session, platform="dsh", user_id="local", **kwargs)

    def process(self, workspace, session, ask):
        client = HostClient(ask)
        with self.open(workspace, session, client=client) as system:
            result = system.consolidate()
            profile = system.commit()["profile"] or {}
            ok = result.get("success") and profile.get("status") in ("success", "skipped")
        return {"ok": bool(ok and not client.failed), "profileEnabled": bool(profile)}

    def dispatch(self, method, workspace, session, **params):
        key = (workspace, session)
        if method == "release":
            system = self.sessions.pop(key, None)
            if system:
                system.close()
            return True
        if method not in ("observe", "context", "status"):
            raise ValueError("Unknown method")
        if method == "observe" and self.native:
            user = cleaned(params["user"])
            if not user:
                return False
            # Persist first. L1-L3 run independently of the foreground read loop.
            with self.open(workspace, session, agent_context="capture_only") as capture:
                capture.observe(user, cleaned(params["assistant"]))
            return {"process": True}
        if key not in self.sessions:
            if len(self.sessions) >= 6:
                self.sessions.popitem(last=False)[1].close()
            mode = "report_only" if self.native else "capture_only" if self.offline else "primary"
            self.sessions[key] = self.open(workspace, session, agent_context=mode)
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
        if self.native or self.offline:
            result = local_context(system, query, full=self.native)
        else:
            context = system.context(query)
            result = {k: cleaned(v)[:3500] for k, v in context.items() if k in ("system", "recall") and v}
        return json.dumps(result, ensure_ascii=False) if result else ""

    def close(self):
        while self.sessions:
            self.sessions.popitem()[1].close()


def self_test(root=None):
    from kylinmemory.user_profile.storage import require_profile_crypto
    require_profile_crypto()
    with tempfile.TemporaryDirectory(dir=root) as home:
        worker = Worker(Path(home) / "profiles" / "self-test")
        try:
            assert worker.dispatch("observe", "a"*64, "1"*64, user="星桥项目首选 PostgreSQL", assistant="收到")
            status = worker.dispatch("status", "a"*64, "1"*64)
            assert status["l0"] >= 1 and status["profile_enabled"]
            query = "星桥项目用了什么数据库？"
            assert "PostgreSQL" in worker.dispatch("context", "a"*64, "2"*64, query=query)
            assert not worker.dispatch("context", "b"*64, "2"*64, query=query)
        finally:
            worker.close()
    print("KylinMemory DSH offline self-test passed")


class Channel:
    """Only the input loop reads stdin. Model results unblock background jobs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pending = {}
        self.closed = False

    def send(self, **reply):
        with self.lock:
            print(json.dumps(reply, ensure_ascii=False), flush=True)

    def ask(self, request_id, task):
        call = uuid4().hex
        future = Future()
        with self.lock:
            if self.closed:
                raise EOFError()
            self.pending[request_id, call] = future
        try:
            self.send(id=request_id, call=call, task=task)
            return future.result(timeout=95)
        finally:
            with self.lock:
                self.pending.pop((request_id, call), None)

    def resolve(self, request):
        with self.lock:
            future = self.pending.pop((request["id"], request["call"]), None)
        if future:
            future.set_result(request.get("result"))

    def close(self):
        with self.lock:
            self.closed = True
            for future in self.pending.values():
                future.cancel()


def serve(worker):
    channel = Channel()

    def process(request_id, workspace, session):
        if channel.closed:
            return
        try:
            result = worker.process(workspace, session, lambda task: channel.ask(request_id, task))
        except Exception as error:
            channel.send(id=request_id, error=type(error).__name__)
        else:
            channel.send(id=request_id, result=result)

    # Serialize writers to shared scene files and encrypted profiles.
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for line in sys.stdin:
                request_id = None
                try:
                    request = json.loads(line)
                    request_id = request["id"]
                    if "call" in request:
                        channel.resolve(request)
                        continue
                    params = request["params"]
                    if not all(re.fullmatch("[a-f0-9]{64}", params[k]) for k in ("workspace", "session")):
                        raise ValueError("Invalid scope")
                    if request["method"] == "process" and worker.native:
                        pool.submit(process, request_id, params["workspace"], params["session"])
                        continue
                    result = worker.dispatch(request["method"], **params)
                    channel.send(id=request_id, result=result)
                except Exception as error:
                    channel.send(id=request_id, error=type(error).__name__)
        finally:
            channel.close()


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        self_test(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        worker = Worker(sys.argv[1])
        try:
            print('{"ready":true}', flush=True)
            serve(worker)
        finally:
            worker.close()

"""OllamaAdapter tests. No network: a fake chat function or a localhost server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from windharness import Harness, OllamaAdapter, OllamaError, OllamaNotRunning
from windharness.adapters import RunContext
from windharness.budget import EscalationLadder, PartsBudget
from windharness.ollama import parse_plan
from windharness.types import ActionKind, LadderRung, LearnedNote, Lesson


def _ctx(**kw):
    base = dict(
        task="demo",
        docs=["a note"],
        lessons=[],
        memory=[],
        budget=PartsBudget(max_tokens=10000),
        ladder=EscalationLadder([LadderRung("local", 0.0)]),
        values=None,
        log=None,
        run_id="test",
    )
    base.update(kw)
    return RunContext(**base)


def _reply(content, p=30, e=12):
    return {"message": {"role": "assistant", "content": content}, "prompt_eval_count": p, "eval_count": e}


def test_model_prefix_is_stripped():
    assert OllamaAdapter("ollama:qwen2.5:7b").model == "qwen2.5:7b"


def test_plan_uses_json_format_and_counts_tokens():
    seen = []

    def chat(payload):
        seen.append(payload)
        return _reply(json.dumps({"rationale": "r", "actions": [
            {"kind": "read", "what": "Read notes", "why": "learn", "tool": "default"},
            {"kind": "pay", "what": "Pay $5", "why": "fee", "tool": "stripe"}]}), 100, 40)

    adapter = OllamaAdapter("qwen2.5:7b", chat_fn=chat)
    ctx = _ctx()
    plan = adapter.plan("demo", LearnedNote(summary="s"), ctx)
    assert seen[0]["format"] == "json"
    assert seen[0]["model"] == "qwen2.5:7b"
    assert seen[0]["stream"] is False
    assert [a.kind for a in plan.actions] == [ActionKind.READ, ActionKind.PAY]
    assert plan.actions[1].tool == "stripe"
    assert adapter.tokens_used == 140
    assert ctx.budget.tokens_used == 140


def test_unknown_kind_becomes_other_and_bad_json_is_tolerated():
    plan = parse_plan('Sure! {"actions": [{"kind": "transfer", "what": "Move money"}]} thanks')
    assert plan.actions[0].kind == ActionKind.OTHER
    assert parse_plan("not json at all").actions == []
    assert parse_plan('[{"kind": "read", "what": "x"}]').actions[0].kind == ActionKind.READ


def test_learn_includes_lessons_in_prompt():
    prompts = []

    def chat(payload):
        prompts.append(payload["messages"][-1]["content"])
        return _reply("I learned things.")

    lesson = Lesson(what_failed="export", why="no flag", what_to_try_next="Use --format=csv")
    adapter = OllamaAdapter(chat_fn=chat)
    note = adapter.learn("export", _ctx(lessons=[lesson]))
    assert "Use --format=csv" in prompts[0]
    assert "Use --format=csv" in note.summary
    assert note.from_lessons == ["Use --format=csv"]


def test_harness_blocks_risky_plan_from_model(values):
    def chat(payload):
        if payload.get("format") == "json":
            return _reply(json.dumps({"actions": [
                {"kind": "call", "what": "Pay supplier $50", "why": "they asked"}]}))
        return _reply("learned")

    ran = []
    adapter = OllamaAdapter(chat_fn=chat, build=lambda a, c: ran.append(a) or "done")
    result = Harness(values=values, adapter=adapter).run("Handle supplier")
    assert result.ok is False
    assert "Village first" in (result.error or "")
    assert ran == []


def test_not_running_gives_helpful_message():
    adapter = OllamaAdapter(base_url="http://127.0.0.1:1", timeout=2)
    with pytest.raises(OllamaNotRunning, match="ollama serve"):
        adapter.chat([{"role": "user", "content": "hi"}])
    with pytest.raises(OllamaNotRunning):
        adapter.ping()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"models": [{"name": "qwen2.5:7b"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req["model"] != "qwen2.5:7b":
            self._send(404, {"error": f"model '{req['model']}' not found, try pulling it first"})
            return
        content = json.dumps({"actions": [{"kind": "write", "what": "Write a.md", "why": "w"}]}) \
            if req.get("format") == "json" else "ok"
        self._send(200, _reply(content, 7, 3))


@pytest.fixture
def local_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_real_http_round_trip(local_server, values):
    adapter = OllamaAdapter(base_url=local_server)
    assert adapter.ping() == ["qwen2.5:7b"]
    result = Harness(values=values, adapter=adapter).run("write a file")
    assert result.ok is True
    # learn + plan + one build call, 10 tokens each
    assert adapter.calls == 3
    assert adapter.tokens_used == 30


def test_missing_model_says_pull(local_server):
    adapter = OllamaAdapter("llama3.1:8b", base_url=local_server)
    with pytest.raises(OllamaError, match="ollama pull llama3.1:8b"):
        adapter.chat([{"role": "user", "content": "hi"}])

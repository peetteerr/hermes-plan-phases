"""Offline regression suite for the plan-phases Hermes wiring.

The wiring is exercised against a fake context, so the suite needs no Hermes
import and no live agent.
"""

from __future__ import annotations

import json
import time

from plan_phases import core
from plan_phases.plugin import PlanPhases


class FakeState:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class FakeCtx:
    def __init__(
        self,
        config=None,
        *,
        is_child=False,
        fork_origin="",
        session_source="",
        post_card_ok=True,
    ):
        self.state = FakeState()
        self.config = config or {}
        self.tools = {}
        self.hooks = {}
        self.middleware = {}
        self.rpcs = {}
        self.emitted = []
        self.injected = []
        self.posted_cards = []
        self._is_child = is_child
        self._fork_origin = fork_origin
        self._session_source = session_source
        self._post_card_ok = post_card_ok

    def get_config(self, key, default=None):
        return self.config.get(key, default)

    def set_config(self, key, value):
        self.config[key] = value

    def register_tool(self, name, toolset, schema, handler, description="", **kwargs):
        self.tools[name] = (toolset, schema, handler, description)

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def register_middleware(self, kind, callback):
        self.middleware[kind] = callback

    def register_rpc(self, name, handler):
        self.rpcs[name] = handler

    def emit_to_session(self, session_id, event, payload):
        self.emitted.append((session_id, event, payload))
        return True

    def inject_message(self, content, role="user", *, session_key=None, origin=None):
        self.injected.append(content)
        return True

    def post_card(self, card, *, session_key=None, origin=None):
        self.posted_cards.append((session_key, card))
        if self._post_card_ok:
            return {"ok": True, "card_id": card.get("id", "")}
        return {"ok": False, "error": "consent_required"}

    def in_delegated_child(self, **kwargs):
        return self._is_child

    def fork_origin(self):
        return self._fork_origin

    def session_source(self):
        return self._session_source


class FakeLlmResult:
    def __init__(self, parsed, text="", provider="minimax-cn", model="MiniMax-M4"):
        self.parsed = parsed
        self.text = text
        self.provider = provider
        self.model = model


class FakeLlm:
    """Fake ctx.llm for the cross-provider planning branch."""

    def __init__(self, *, parsed=None, exc=None):
        self.parsed = parsed
        self.exc = exc
        self.calls = []

    def complete_structured(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return FakeLlmResult(self.parsed or {}, provider=kwargs.get("provider") or "",
                             model=kwargs.get("model") or "")

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if self.exc is not None:
            raise self.exc
        return FakeLlmResult({}, text=json.dumps(self.parsed or {"plan": "x"}))


def _plugin(config=None):
    ctx = FakeCtx(config)
    return PlanPhases(ctx), ctx


def test_registers_both_tools_and_the_seams():
    from plan_phases.plugin import register

    ctx = FakeCtx()
    register(ctx)
    assert core.HANDOFF_TOOL in ctx.tools
    assert core.RESUME_TOOL in ctx.tools
    assert {"pre_llm_call", "pre_tool_call", "post_tool_call", "pre_api_request"} <= set(ctx.hooks)
    assert "llm_request" in ctx.middleware


def test_handback_records_the_report_and_queues_the_planning_turn():
    plugin, ctx = _plugin()
    result = json.loads(
        plugin.plan_handback(
            {"done": ["a"], "verified": ["b"], "remains": ["c"]},
            session_id="s1",
            turn_id="t1",
        )
    )
    assert result["planning_turn_queued"] is True
    assert ctx.injected and "[plan review]" in ctx.injected[0]
    state = plugin._load("s1")
    assert state["phase"] == core.PHASE_PLANNING
    assert state["report"] == {"done": ["a"], "verified": ["b"], "remains": ["c"]}
    assert state["ended_turn_id"] == "t1"


def test_handback_without_a_report_is_refused():
    plugin, _ = _plugin()
    result = json.loads(plugin.plan_handback({"done": []}, session_id="s1"))
    assert "error" in result


def test_pre_tool_call_blocks_after_the_second_failure():
    plugin, _ = _plugin()
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    sig = core.failure_signature("terminal", {"command": "pytest -q"})
    for _ in range(2):
        plugin.post_tool_call(
            function_name="terminal",
            function_args={"command": "pytest -q"},
            result="boom",
            status="error",
            error_type="tool_error",
            session_id="s1",
        )
    blocked = plugin.pre_tool_call(tool_name="write_file", session_id="s1", turn_id="t1")
    assert blocked and blocked["action"] == "block"
    assert core.HANDOFF_TOOL in blocked["message"]
    allowed = plugin.pre_tool_call(tool_name=core.HANDOFF_TOOL, session_id="s1", turn_id="t1")
    assert allowed is None


def test_plan_mode_approval_starts_the_execution_phase():
    plugin, _ = _plugin()
    plugin.post_tool_call(
        function_name="plan_mode",
        function_args={"action": "submit"},
        result=json.dumps({"message": "approved", "approved": True, "path": "/tmp/plan.md", "revision": 2}),
        session_id="s1",
    )
    state = plugin._load("s1")
    assert state["phase"] == core.PHASE_EXECUTION
    assert state["plan_path"] == "/tmp/plan.md"
    assert state["plan_revision"] == 2


def test_steer_in_the_running_turn_asks_for_a_review():
    plugin, _ = _plugin()
    plugin.post_tool_call(
        function_name="plan_mode",
        function_args={"action": "submit"},
        result=json.dumps({"approved": True, "path": "/tmp/plan.md", "revision": 1}),
        session_id="s1",
    )
    plugin.pre_api_request(
        conversation_history=[{"role": "user", "content": "stop", "display_kind": "steer"}],
        session_id="s1",
    )
    state = plugin._load("s1")
    assert state["handback_pending"] is True
    assert state["handback_reason"] == core.STEER_REASON


def test_middleware_injects_the_hidden_review_line_once_per_turn():
    plugin, _ = _plugin()
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    state["handback_pending"] = True
    plugin._save("s1", state)
    request = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
    out = plugin.before_request(request=request, session_id="s1", turn_id="t1", api_mode="chat_completions")
    assert out is not None
    assert "[plan review due]" in out["request"]["messages"][-1]["content"]
    # The same turn is not injected twice, and an unmodified request returns None.
    again = plugin.before_request(request=request, session_id="s1", turn_id="t1", api_mode="chat_completions")
    assert again is None


def test_dual_model_is_off_by_default_and_never_crosses_providers():
    plugin, _ = _plugin()
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    request = {"model": "session-model", "messages": []}
    out = plugin.before_request(request=request, session_id="s1", turn_id="t1", provider="p")
    assert out is None  # nothing changed, so no replacement request

    plugin2, _ = _plugin({"dual_model": True, "execution_model": "other-model"})
    state = plugin2._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin2._save("s1", state)
    out2 = plugin2.before_request(
        request={"model": "session-model", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="p",
    )
    # "p" has no config here, so the model is not accepted and the request is untouched.
    assert out2 is None


def test_a_due_review_asks_for_a_handback_and_injects_the_hidden_line():
    plugin, _ = _plugin({"review_interval_minutes": 15})
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    state["review_due_at"] = time.time() - 1.0  # the scheduled review came due
    plugin._save("s1", state)
    request = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
    out = plugin.before_request(request=request, session_id="s1", turn_id="t1", api_mode="chat_completions")
    assert out is not None
    assert "[plan review due]" in out["request"]["messages"][-1]["content"]
    assert plugin._load("s1")["handback_reason"] == core.REVIEW_DUE_REASON


def test_dual_model_keeps_the_session_model_when_the_base_url_differs(monkeypatch):
    plugin, _ = _plugin({"dual_model": True, "execution_model": "GLM-5.3-Flash"})
    plugin._provider_entry = lambda provider: {
        "base_url": "https://open.bigmodel.cn/api/v1",
        "models": {"GLM-5.3-Flash": {}},
    }
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "session-model", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="glm-codingplan",
        model="session-model",
        base_url="https://custom.example/v1",
    )
    assert out is None


def test_dual_model_switches_when_provider_base_url_and_listing_match(monkeypatch):
    plugin, _ = _plugin({"dual_model": True, "execution_model": "GLM-5.3-Flash"})
    plugin._provider_entry = lambda provider: {
        "base_url": "https://open.bigmodel.cn/api/v1",
        "models": {"GLM-5.3-Flash": {}},
    }
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "session-model", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="glm-codingplan",
        model="session-model",
        base_url="https://open.bigmodel.cn/api/v1",
    )
    assert out is not None
    assert out["request"]["model"] == "GLM-5.3-Flash"


def test_dual_model_skips_when_the_model_is_not_listed():
    plugin, _ = _plugin({"dual_model": True, "execution_model": "not-listed"})
    plugin._provider_entry = lambda provider: {
        "base_url": "https://open.bigmodel.cn/api/v1",
        "models": {"GLM-5.3-Flash": {}},
    }
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "session-model", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="glm-codingplan",
        model="session-model",
        base_url="https://open.bigmodel.cn/api/v1",
    )
    assert out is None


def test_dual_model_resolves_the_provider_by_base_url_when_the_label_is_synthetic():
    plugin, _ = _plugin({"dual_model": True, "execution_model": "GLM-5.3-Flash"})
    plugin._provider_entry = lambda provider: None
    plugin._provider_entry_for_base_url = lambda base_url: {
        "base_url": "https://open.bigmodel.cn/api/v1",
        "models": {"GLM-5.3-Flash": {}},
    }
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "glm-5.3", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="custom",
        model="glm-5.3",
        base_url="https://open.bigmodel.cn/api/v1",
    )
    assert out is not None
    assert out["request"]["model"] == "GLM-5.3-Flash"


def test_dual_model_switches_with_a_proxy_in_front_of_the_provider():
    """A gateway/proxy rewrites the live base_url, so the endpoint check must not
    veto the swap; the model list of the serving provider is still validated."""
    plugin, _ = _plugin({"dual_model": True, "execution_model": "GLM-5.3-Flash"})
    plugin._provider_entry = lambda provider: None
    plugin._provider_entry_for_base_url = lambda base_url: None
    plugin._provider_entry_by_name = lambda provider: {
        "name": "glm-codingplan",
        "base_url": "https://open.bigmodel.cn/api/v1",
        "models": {"GLM-5.3-Flash": {}},
    }
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "glm-5.3", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="custom",
        model="glm-5.3",
        base_url="http://127.0.0.1:8791/v1",   # the proxy, not the real endpoint
    )
    assert out is not None
    assert out["request"]["model"] == "GLM-5.3-Flash"


def test_dual_model_uses_the_explicit_provider_when_nothing_else_matches():
    plugin, _ = _plugin({
        "dual_model": True,
        "execution_model": "GLM-5.3-Flash",
        "dual_model_provider": "glm-codingplan",
    })
    plugin._provider_entry = lambda provider: (
        {"name": "glm-codingplan", "base_url": "https://open.bigmodel.cn/api/v1",
         "models": {"GLM-5.3-Flash": {}}} if provider == "glm-codingplan" else None
    )
    plugin._provider_entry_for_base_url = lambda base_url: None
    plugin._provider_entry_by_name = lambda provider: None
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "glm-5.3", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="custom",
        model="glm-5.3",
        base_url="https://open.bigmodel.cn/api/v1",   # same endpoint as the override
    )
    assert out is not None
    assert out["request"]["model"] == "GLM-5.3-Flash"


def test_dual_model_refuses_to_send_a_model_to_a_different_endpoint():
    """A session on another endpoint (e.g. codex) must not be switched to a
    model that only the bigmodel provider knows — the request would fail."""
    plugin, _ = _plugin({
        "dual_model": True,
        "execution_model": "GLM-5.3-Flash",
        "dual_model_provider": "glm-codingplan",
    })
    plugin._provider_entry = lambda provider: (
        {"name": "glm-codingplan", "base_url": "https://open.bigmodel.cn/api/v1",
         "models": {"GLM-5.3-Flash": {}}} if provider == "glm-codingplan" else None
    )
    plugin._provider_entry_for_base_url = lambda base_url: None
    plugin._provider_entry_by_name = lambda provider: None
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "gpt-6-luna", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="openai-codex",
        model="gpt-6-luna",
        base_url="https://chatgpt.com/backend-api/codex",
    )
    assert out is None  # keeps the session model


def test_dual_model_skips_when_the_provider_is_unknown():
    plugin, _ = _plugin({"dual_model": True, "execution_model": "GLM-5.3-Flash"})
    plugin._provider_entry = lambda provider: None
    state = plugin._load("s1")
    core.on_plan_approved(state, "/tmp/plan.md", 1, 0.0, 900.0)
    plugin._save("s1", state)
    out = plugin.before_request(
        request={"model": "session-model", "messages": []},
        session_id="s1",
        turn_id="t1",
        provider="nope",
        model="session-model",
        base_url="https://open.bigmodel.cn/api/v1",
    )
    assert out is None


def test_resume_returns_to_execution():
    plugin, ctx = _plugin()
    plugin.plan_handback({"done": [], "verified": [], "remains": ["x"]}, session_id="s1", turn_id="t1")
    plugin.plan_resume({}, session_id="s1", turn_id="t2")
    state = plugin._load("s1")
    assert state["phase"] == core.PHASE_EXECUTION
    assert len(ctx.injected) == 2


def test_auto_plan_eligibility_and_excluded_runtimes():
    cfg = {
        "auto_plan": True,
        "dual_model": True,
        "planning_model": "glm-5.3",
        "execution_model": "GLM-5.3-Flash",
    }
    plugin, _ = _plugin(cfg)
    assert plugin.pre_llm_call(session_id="s1", model="gpt-6.1-sol") is None
    assert plugin.pre_llm_call(session_id="s2", model="gemini-4-carbon-high") is None
    assert plugin._load("s1")["phase"] == core.PHASE_IDLE

    ctx_child = FakeCtx(cfg, is_child=True)
    child_plugin = PlanPhases(ctx_child)
    assert child_plugin.pre_llm_call(session_id="s3", model="GLM-5.3-Flash") is None

    ctx_fork = FakeCtx(cfg, fork_origin="background_review")
    fork_plugin = PlanPhases(ctx_fork)
    assert fork_plugin.pre_llm_call(session_id="s4", model="GLM-5.3-Flash") is None
    assert fork_plugin.before_request(request={"model": "GLM-5.3-Flash"}, session_id="s4", model="GLM-5.3-Flash") is None

    res_glm = plugin.pre_llm_call(session_id="s5", model="GLM-5.3-Flash")
    assert res_glm and "[auto-plan]" in res_glm["context"]
    assert plugin._load("s5")["phase"] == core.PHASE_PLANNING


def test_auto_plan_full_agy_lifecycle_and_handback_guard():
    cfg = {
        "auto_plan": True,
        "dual_model": True,
        "planning_model": "glm-5.3",
        "execution_model": "GLM-5.3-Flash",
        "review_interval_minutes": 15,
    }
    plugin, ctx = _plugin(cfg)
    plugin._provider_entry = lambda provider: {
        "name": "glm-codingplan",
        "base_url": "https://open.bigmodel.cn/api/v1",
        "models": {"glm-5.3": {}, "GLM-5.3-Flash": {}},
    }

    # 1. Fresh user message -> auto starts on planning model glm-5.3
    hook_res = plugin.pre_llm_call(session_id="s_auto", turn_id="t1", model="GLM-5.3-Flash")
    assert hook_res and "[auto-plan]" in hook_res["context"]
    req_plan = plugin.before_request(
        request={"model": "GLM-5.3-Flash", "input": [{"role": "user", "content": "fix bug"}]},
        session_id="s_auto", turn_id="t1", api_mode="codex_responses",
        provider="glm-codingplan", model="GLM-5.3-Flash", base_url="https://open.bigmodel.cn/api/v1",
    )
    assert req_plan is not None and req_plan["request"]["model"] == "glm-5.3"

    # During planning: write_file is blocked, terminal & read_file are allowed; handback refused while already planning
    blk = plugin.pre_tool_call(tool_name="write_file", session_id="s_auto", turn_id="t1")
    assert blk and blk["action"] == "block"
    assert plugin.pre_tool_call(tool_name="terminal", session_id="s_auto", turn_id="t1") is None
    assert plugin.pre_tool_call(tool_name="read_file", session_id="s_auto", turn_id="t1") is None
    hb_err = json.loads(plugin.plan_handback(
        {"done": ["read"], "verified": ["ok"], "remains": ["edit"]}, session_id="s_auto", turn_id="t1"
    ))
    assert "error" in hb_err and "Already in planning" in hb_err["error"]

    # 2. plan_resume(plan=...) performs same-turn handoff with zero queued user turns -> switches to GLM-5.3-Flash
    res_resume = json.loads(plugin.plan_resume({"plan": "Edit a.py and run pytest"}, session_id="s_auto", turn_id="t1"))
    assert res_resume["execution_turn_queued"] is False
    assert res_resume["same_turn_handoff"] is True
    assert ctx.injected == []
    assert plugin.pre_tool_call(tool_name="write_file", session_id="s_auto", turn_id="t1") is None
    assert plugin._load("s_auto")["active_plan"] == "Edit a.py and run pytest"
    req_exec = plugin.before_request(
        request={"model": "glm-5.3", "input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]},
        session_id="s_auto", turn_id="t1", api_mode="codex_responses",
        provider="glm-codingplan", model="glm-5.3", base_url="https://open.bigmodel.cn/api/v1",
    )
    assert req_exec is not None and req_exec["request"]["model"] == "GLM-5.3-Flash"

    # 3. Two failures -> forces plan_handback queueing planning turn
    for _ in range(2):
        plugin.post_tool_call(
            function_name="terminal", function_args={"command": "pytest"},
            status="error", error_type="tool_error", session_id="s_auto",
        )
    assert plugin.pre_tool_call(tool_name="write_file", session_id="s_auto", turn_id="t1")["action"] == "block"
    hb_ok = json.loads(plugin.plan_handback(
        {"done": ["edited"], "verified": ["pytest 2x failed"], "remains": ["fix root cause"]},
        session_id="s_auto", turn_id="t1",
    ))
    assert hb_ok["planning_turn_queued"] is True
    assert len(ctx.injected) == 1 and "[plan review]" in ctx.injected[0]

    # 4. Queued planning turn enters pre_llm_call -> stays on glm-5.3 with review protocol
    rev_hook = plugin.pre_llm_call(session_id="s_auto", turn_id="t2", model="GLM-5.3-Flash")
    assert rev_hook and "[auto-plan review]" in rev_hook["context"]
    req_rev = plugin.before_request(
        request={"model": "GLM-5.3-Flash", "input": [{"role": "user", "content": ctx.injected[0]}]},
        session_id="s_auto", turn_id="t2", api_mode="codex_responses",
        provider="glm-codingplan", model="GLM-5.3-Flash", base_url="https://open.bigmodel.cn/api/v1",
    )
    assert req_rev is not None and req_rev["request"]["model"] == "glm-5.3"

    # 5. Resume again -> execution mode; subsequent fresh user turn resets back to planning on glm-5.3
    plugin.plan_resume({"plan": "Revised step"}, session_id="s_auto", turn_id="t2")
    assert plugin._load("s_auto")["phase"] == core.PHASE_EXECUTION
    next_user = plugin.pre_llm_call(session_id="s_auto", turn_id="t3", model="GLM-5.3-Flash")
    assert next_user and "[auto-plan]" in next_user["context"]
    assert plugin._load("s_auto")["phase"] == core.PHASE_PLANNING


def test_auto_plan_dynamically_pairs_minimax_from_expert_consult_and_swaps_builtin_provider(monkeypatch):
    """Dynamic expert-consult MiniMax-M4 overrides static GLM config & honors built-in minimax-cn without full config.yaml model/base_url."""
    monkeypatch.delenv("MINIMAX_CN_BASE_URL", raising=False)
    monkeypatch.setattr(PlanPhases, "_env_base_url_for_provider", staticmethod(lambda _c: ""))
    cfg = {
        "auto_plan": True,
        "dual_model": True,
        "planning_model": "glm-5.3",
        "execution_model": "GLM-5.3-Flash",
        "dual_model_provider": "glm-codingplan",
    }
    plugin, _ = _plugin(cfg)
    plugin._expert_consult_config = lambda _sid: {
        "backend": "plugin_llm",
        "provider": "minimax-cn",
        "model": "MiniMax-M4",
    }
    # Reproduces real config.yaml where minimax-cn only lists default MiniMax-M3.1-Flash and omits base_url & MiniMax-M4
    plugin._provider_entry = lambda prov: {"models": {"MiniMax-M3.1-Flash": {}}} if prov == "minimax-cn" else None
    plugin._provider_entry_for_base_url = lambda _url: None
    plugin._provider_entry_by_name = lambda _prov: None

    hook_res = plugin.pre_llm_call(session_id="s_mm", turn_id="t1", model="MiniMax-M3.1-Flash")
    assert hook_res and "[auto-plan]" in hook_res["context"]
    st = plugin._load("s_mm")
    assert st["phase"] == core.PHASE_PLANNING
    assert st["session_planning_model"] == "MiniMax-M4"
    assert st["session_execution_model"] == "MiniMax-M3.1-Flash"
    assert st["session_dual_provider"] == "minimax-cn"

    req_plan = plugin.before_request(
        request={"model": "MiniMax-M3.1-Flash", "messages": [{"role": "user", "content": "hi"}]},
        session_id="s_mm",
        turn_id="t1",
        api_mode="anthropic_messages",
        provider="minimax-cn",
        model="MiniMax-M3.1-Flash",
        base_url="https://api.minimaxi.com/anthropic",
    )
    assert req_plan is not None and req_plan["request"]["model"] == "MiniMax-M4"

    plugin.plan_resume({"plan": "Implement change"}, session_id="s_mm", turn_id="t1")
    assert plugin._load("s_mm")["phase"] == core.PHASE_EXECUTION
    req_exec = plugin.before_request(
        request={"model": "MiniMax-M4", "messages": [{"role": "user", "content": "ok"}]},
        session_id="s_mm",
        turn_id="t1",
        api_mode="anthropic_messages",
        provider="minimax-cn",
        model="MiniMax-M4",
        base_url="https://api.minimaxi.com/anthropic",
    )
    assert req_exec is not None and req_exec["request"]["model"] == "MiniMax-M3.1-Flash"

    # Also works even when config.yaml omits providers.minimax-cn completely
    plugin._provider_entry = lambda _prov: None
    req_builtin = plugin.before_request(
        request={"model": "MiniMax-M4", "messages": [{"role": "user", "content": "ok"}]},
        session_id="s_mm",
        turn_id="t1",
        api_mode="anthropic_messages",
        provider="minimax-cn",
        model="MiniMax-M4",
        base_url="https://api.minimaxi.com/anthropic",
    )
    assert req_builtin is not None and req_builtin["request"]["model"] == "MiniMax-M3.1-Flash"


def test_auto_plan_ignores_cross_provider_expert_and_preserves_endpoint_guard():
    """Cross-provider/agy_cli experts fail cleanly without polluting worker state, and mismatched base_url is rejected."""
    cfg = {
        "auto_plan": True,
        "dual_model": True,
        "planning_model": "glm-5.3",
        "execution_model": "GLM-5.3-Flash",
        "dual_model_provider": "glm-codingplan",
    }
    plugin, _ = _plugin(cfg)
    plugin._expert_consult_config = lambda _sid: {
        "backend": "plugin_llm",
        "provider": "minimax-cn",
        "model": "MiniMax-M4",
    }
    plugin._provider_entry = lambda prov: (
        {"name": "glm-codingplan", "base_url": "https://open.bigmodel.cn/api/coding/paas/v4",
         "models": {"glm-5.3": {}, "GLM-5.3-Flash": {}}}
        if prov == "glm-codingplan"
        else None
    )
    plugin._provider_entry_for_base_url = lambda _url: None
    plugin._provider_entry_by_name = lambda _prov: None

    # A: Cross-provider non-GLM model when expert subprocess and ctx.llm fail settles cleanly to IDLE
    plugin._xp_spawn_expert = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
    res_gpt = plugin.pre_llm_call(session_id="s_gpt", turn_id="t1", model="gpt-6-luna")
    assert res_gpt is not None and "[plan-phases waiting]" in res_gpt["context"]
    assert plugin.wait_xp_job("s_gpt", timeout=3.0)
    assert plugin._load("s_gpt")["phase"] == core.PHASE_IDLE
    assert plugin._load("s_gpt")["cross_provider_plan"] is None

    # B: Static GLM session with a cross-provider expert when both channels fail resets to IDLE
    #    and leaves the worker request unmodified.
    res_glm = plugin.pre_llm_call(session_id="s_glm", turn_id="t1", model="GLM-5.3-Flash")
    assert res_glm is not None and "[plan-phases waiting]" in res_glm["context"]
    assert plugin.wait_xp_job("s_glm", timeout=3.0)
    assert plugin._load("s_glm")["phase"] == core.PHASE_IDLE
    assert plugin._load("s_glm")["session_planning_model"] == ""
    req_glm = plugin.before_request(
        request={"model": "GLM-5.3-Flash", "messages": []},
        session_id="s_glm",
        turn_id="t1",
        api_mode="openai_chat",
        provider="glm-codingplan",
        model="GLM-5.3-Flash",
        base_url="https://open.bigmodel.cn/api/coding/paas/v4",
    )
    assert req_glm is None

    # C: Non-HTTP agy_cli backend does not dynamically pair MiniMax
    plugin._expert_consult_config = lambda _sid: {
        "backend": "agy_cli",
        "provider": "agy-acp",
        "model": "gemini-4-carbon-high",
    }
    assert plugin.pre_llm_call(session_id="s_agy", turn_id="t1", model="MiniMax-M3.1-Flash") is None

    # D: Endpoint mismatch guard rejects mismatched base_url even on built-in provider
    plugin._expert_consult_config = lambda _sid: {
        "backend": "plugin_llm",
        "provider": "minimax-cn",
        "model": "MiniMax-M4",
    }
    assert plugin.pre_llm_call(session_id="s_mm2", turn_id="t1", model="MiniMax-M3.1-Flash") is not None
    req_bad_url = plugin.before_request(
        request={"model": "MiniMax-M3.1-Flash", "messages": []},
        session_id="s_mm2",
        turn_id="t1",
        api_mode="anthropic_messages",
        provider="minimax-cn",
        model="MiniMax-M3.1-Flash",
        base_url="https://unexpected-proxy.invalid/v1",
    )
    assert req_bad_url is None


_CROSS_CFG = {
    "auto_plan": True,
    "dual_model": True,
    "planning_model": "glm-5.3",
    "execution_model": "GLM-5.3-Flash",
    "dual_model_provider": "glm-codingplan",
}

_CROSS_EXPERT = {
    "backend": "plugin_llm",
    "provider": "openai-codex",
    "model": "gpt-6-luna",
}


def _cross_plugin(llm=None, *, extra_cfg=None, spawn_raises=True, post_card_ok=True):
    ctx = FakeCtx({**_CROSS_CFG, **(extra_cfg or {})}, post_card_ok=post_card_ok)
    plugin = PlanPhases(ctx)
    if llm is not None:
        ctx.llm = llm
    # Offline suite never spawns the real expert subprocess; stub it.
    if spawn_raises:
        def _raise(*_a, **_k):
            raise RuntimeError("stub: subprocess disabled in offline tests")
        plugin._xp_spawn_expert = _raise
    plugin._expert_consult_config = lambda _sid: dict(_CROSS_EXPERT)
    return plugin, ctx


def test_cross_provider_branch_plans_via_ctx_llm_and_card_or_relay_fallback():
    """pre_llm_call returns immediately (<0.5s), background thread falls back to ctx.llm,
    preserves >4000-char blueprints, posts an inline card (or falls back to internal relay wake),
    keeps editing refused until ack, and never wire-swaps the worker model."""
    long_plan = "1. patch a.py\n2. run pytest\n" + ("详细实现步骤与边界检查说明。" * 350)
    assert len(long_plan) > 4000
    llm = FakeLlm(parsed={"plan": long_plan, "needs_files": True, "confidence": "high"})
    plugin, ctx = _cross_plugin(llm)

    t0 = time.monotonic()
    res = plugin.pre_llm_call(
        session_id="s_xp", turn_id="t1", model="GLM-5.3-Flash",
        user_message="帮我修复 a.py 的导入错误",
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert res is not None and "[plan-phases waiting]" in res["context"]
    assert plugin.wait_xp_job("s_xp", timeout=3.0)

    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["provider"] == "openai-codex"
    assert call["model"] == "gpt-6-luna"
    assert "帮我修复 a.py 的导入错误" in call["input"][0].text

    state = plugin._load("s_xp")
    assert state["phase"] == core.PHASE_PLANNING
    assert state["pending_plan_feedback"] is True
    assert state["xp_job"]["status"] == "done"
    assert state["active_plan"] == long_plan
    assert state["cross_provider_plan"]["provider"] == "openai-codex"
    assert state["cross_provider_plan"]["channel"] == "plugin_llm"
    assert ctx.posted_cards and ctx.posted_cards[-1][1]["directive"]["name"] == "plan-phase-card"
    plan_id = ctx.posted_cards[-1][1]["directive"]["attrs"]["plan_id"]
    body_res = plugin.rpc_card_body({"plan_id": plan_id}, session_id="s_xp")
    assert body_res["ok"] is True and body_res["body"] == long_plan

    # plan_resume is refused while blueprint feedback is still pending.
    blocked_resume = json.loads(plugin.plan_resume({"plan": "bypass"}, session_id="s_xp", turn_id="t_r"))
    assert "error" in blocked_resume

    # Editing tools stay refused while the blueprint awaits confirmation.
    refusal = plugin.pre_tool_call("write_file", {"path": "a.py"}, session_id="s_xp")
    assert refusal and refusal.get("action") == "block"

    # When post_card is rejected/unavailable, background falls back to internal relay sentinel ONCE.
    llm2 = FakeLlm(parsed={"plan": "1. step one", "needs_files": True, "confidence": "high"})
    plugin2, ctx2 = _cross_plugin(llm2, post_card_ok=False)
    plugin2.pre_llm_call(session_id="s_xp_relay", turn_id="t1", model="GLM-5.3-Flash", user_message="修 bug")
    assert plugin2.wait_xp_job("s_xp_relay", timeout=3.0)
    assert plugin2._load("s_xp_relay")["xp_relay_ready"] is True
    assert ctx2.injected and core.is_internal_continuation(ctx2.injected[-1])[0] == "relay"
    relay_turn = plugin2.pre_llm_call(
        session_id="s_xp_relay", turn_id="t2", model="GLM-5.3-Flash", user_message=ctx2.injected[-1],
    )
    assert relay_turn is not None and "[plan feedback]" in relay_turn["context"]
    assert plugin2._load("s_xp_relay")["xp_relay_ready"] is False
    # Duplicate internal relay sentinel is idempotent (at-most-once).
    assert plugin2.pre_llm_call(
        session_id="s_xp_relay", turn_id="t2b", model="GLM-5.3-Flash", user_message=ctx2.injected[-1],
    ) is None

    # The worker's own outbound request must stay untouched.
    req = plugin.before_request(
        request={"model": "GLM-5.3-Flash", "messages": []},
        session_id="s_xp",
        turn_id="t1",
        api_mode="openai_chat",
        provider="glm-codingplan",
        model="GLM-5.3-Flash",
        base_url="https://open.bigmodel.cn/api/coding/paas/v4",
    )
    assert req is None


def test_cross_provider_branch_subprocess_success_and_feedback_paths():
    """Expert subprocess runs async, emits stream updates, supports revision + ack + plan_feedback=False wake."""
    llm = FakeLlm(parsed={"plan": "should-not-be-used"})
    plugin, ctx = _cross_plugin(llm, spawn_raises=False)
    calls = {"n": 0}

    def _spawn(provider, model, prompt, mode="planning"):
        calls["n"] += 1
        return f"v{calls['n']}-stub-plan provider={provider} model={model} mode={mode}"

    plugin._xp_spawn_expert = _spawn
    res = plugin.pre_llm_call(
        session_id="s_xps", turn_id="t1", model="GLM-5.3-Flash", user_message="改文件",
    )
    assert res is not None and "[plan-phases waiting]" in res["context"]
    assert plugin.wait_xp_job("s_xps", timeout=3.0)
    assert len(llm.calls) == 0
    state = plugin._load("s_xps")
    assert state["cross_provider_plan"]["channel"] == "expert_subprocess"
    assert state["active_plan"].startswith("v1-stub-plan")
    assert any(ev == "stream" and p.get("status") == "done" for _s, ev, p in ctx.emitted)

    # User revision reply launches a fresh async expert job and overwrites active_plan.
    rev = plugin.pre_llm_call(
        session_id="s_xps", turn_id="t2", model="GLM-5.3-Flash", user_message="请把第二步改成先跑单元测试",
    )
    assert rev is not None and "[plan-phases waiting]" in rev["context"]
    assert plugin.wait_xp_job("s_xps", timeout=3.0)
    assert calls["n"] == 2
    assert plugin._load("s_xps")["active_plan"].startswith("v2-stub-plan")

    # Ack ("继续") unlocks execution with full blueprint + final_review hint + auto_plan_turn=True.
    ack = plugin.pre_llm_call(
        session_id="s_xps", turn_id="t3", model="GLM-5.3-Flash", user_message="继续",
    )
    assert ack is not None
    assert "[plan feedback acknowledged]" in ack["context"]
    assert "v2-stub-plan" in ack["context"]
    assert core.HANDOFF_TOOL in ack["context"]
    assert plugin._load("s_xps")["auto_plan_turn"] is True
    assert plugin._load("s_xps")["phase"] == core.PHASE_EXECUTION

    # With plan_feedback=False: expert completion wakes execution ONCE via exec sentinel.
    plugin_nofb, ctx_nofb = _cross_plugin(None, extra_cfg={"plan_feedback": False}, spawn_raises=False)
    plugin_nofb._xp_spawn_expert = lambda *a, **k: "direct-exec-blueprint"
    plugin_nofb.pre_llm_call(session_id="s_nofb", turn_id="t1", model="GLM-5.3-Flash", user_message="直接改")
    assert plugin_nofb.wait_xp_job("s_nofb", timeout=3.0)
    assert ctx_nofb.injected and core.is_internal_continuation(ctx_nofb.injected[-1])[0] == "exec"
    exec_turn = plugin_nofb.pre_llm_call(
        session_id="s_nofb", turn_id="t2", model="GLM-5.3-Flash", user_message=ctx_nofb.injected[-1],
    )
    assert exec_turn is not None and "direct-exec-blueprint" in exec_turn["context"]
    st_nofb = plugin_nofb._load("s_nofb")
    assert st_nofb["phase"] == core.PHASE_EXECUTION and st_nofb["auto_plan_turn"] is True
    # Duplicate internal exec wake is ignored (no phantom loop).
    assert plugin_nofb.pre_llm_call(
        session_id="s_nofb", turn_id="t2b", model="GLM-5.3-Flash", user_message=ctx_nofb.injected[-1],
    ) is None


def test_cross_provider_final_review_async_pass_rework_and_limit():
    """Async cross-provider final_review handles 【终审通过】 and 【终审返工】 (max 2 attempts before block)."""
    plugin, ctx = _cross_plugin(None)
    verdicts = iter(["【终审返工】\n请补充边界测试", "【终审通过】\n全部核验通过。"])
    plugin._xp_spawn_expert = lambda provider, model, prompt, mode="planning": (
        next(verdicts) if mode == "review" else "plan-stub"
    )
    plugin.pre_llm_call(session_id="s_xpr", turn_id="t1", model="GLM-5.3-Flash", user_message="做一份讲义")
    assert plugin.wait_xp_job("s_xpr", timeout=3.0)
    ack = plugin.pre_llm_call(session_id="s_xpr", turn_id="t2", model="GLM-5.3-Flash", user_message="继续")
    assert ack is not None and "[plan feedback acknowledged]" in ack["context"]

    plugin._note_deliverable("s_xpr", "write_file", {"path": "C:/proj/lesson/a.pdf"}, '{"ok": true}')
    result = json.loads(plugin.plan_handback(
        {"done": ["改完 a.pdf"], "verified": ["打开核验"], "remains": [], "reason": "final_review"},
        session_id="s_xpr", turn_id="t9",
    ))
    assert result["planning_turn_queued"] is False
    assert result["async_final_review_started"] is True
    assert plugin.wait_xp_job("s_xpr", timeout=3.0)

    # 1st review = 【终审返工】: wakes execution ONCE with rework sentinel.
    st1 = plugin._load("s_xpr")
    assert st1["cross_provider_final_review"]["verdict"] == "rework"
    assert st1["xp_rework_ready"] is True
    assert ctx.injected and core.is_internal_continuation(ctx.injected[-1])[0] == "rework"
    rework_wake = ctx.injected[-1]
    rw = plugin.pre_llm_call(session_id="s_xpr", turn_id="t10", model="GLM-5.3-Flash", user_message=rework_wake)
    assert rw is not None and "[final review rework]" in rw["context"] and "请补充边界测试" in rw["context"]
    assert plugin._load("s_xpr")["auto_plan_turn"] is True
    # Duplicate rework wake ignored.
    assert plugin.pre_llm_call(session_id="s_xpr", turn_id="t10b", model="GLM-5.3-Flash", user_message=rework_wake) is None

    # 2nd review = 【终审通过】: returns to IDLE and clears final_review_blocked.
    res2 = json.loads(plugin.plan_handback(
        {"done": ["补全测试"], "verified": ["pytest 过"], "remains": [], "reason": "final_review"},
        session_id="s_xpr", turn_id="t11",
    ))
    assert res2["async_final_review_started"] is True
    assert plugin.wait_xp_job("s_xpr", timeout=3.0)
    st2 = plugin._load("s_xpr")
    assert st2["phase"] == core.PHASE_IDLE
    assert st2["final_review_blocked"] is False
    assert st2["cross_provider_final_review"]["verdict"] == "pass"
    assert any(
        c[1]["directive"]["attrs"].get("verdict") == "终审通过"
        for c in ctx.posted_cards
    )


def test_cross_provider_final_review_is_fail_closed_on_timeout_and_invalid_verdict():
    """Fail-closed: timeout or unmarked verdict sets final_review_blocked=True and NEVER falls back to worker self-review."""
    for bad_outcome in ("timeout", "unmarked"):
        plugin, ctx = _cross_plugin(None)
        calls = {"n": 0}

        def _spawn(provider, model, prompt, mode="planning", _mode=bad_outcome, _c=calls):
            if mode == "review":
                _c["n"] += 1
                if _mode == "timeout":
                    raise TimeoutError("expert timed out")
                return "我看了一下似乎差不多，但忘了写开头结论标记"
            return "plan-stub"

        plugin._xp_spawn_expert = _spawn
        sid = f"s_fc_{bad_outcome}"
        plugin.pre_llm_call(session_id=sid, turn_id="t1", model="GLM-5.3-Flash", user_message="改文件")
        assert plugin.wait_xp_job(sid, timeout=3.0)
        ack = plugin.pre_llm_call(session_id=sid, turn_id="t2", model="GLM-5.3-Flash", user_message="继续")
        assert ack is not None and "[plan feedback acknowledged]" in ack["context"]
        plugin._note_deliverable(sid, "write_file", {"path": "C:/proj/b.pdf"}, '{"ok": true}')
        res = json.loads(plugin.plan_handback(
            {"done": ["x"], "verified": ["y"], "remains": [], "reason": "final_review"},
            session_id=sid, turn_id="t9",
        ))
        assert res["planning_turn_queued"] is False
        assert plugin.wait_xp_job(sid, timeout=3.0)
        state = plugin._load(sid)
        assert calls["n"] == 1
        assert state["final_review_blocked"] is True
        assert state["phase"] == core.PHASE_PLANNING
        assert state["xp_rework_ready"] is False
        assert state["cross_provider_final_review"]["verdict"] == "invalid"
        assert not any(core.is_internal_continuation(m)[0] == "rework" for m in ctx.injected)


def test_cross_provider_branch_fails_cleanly_to_idle_when_all_channels_fail():
    """If both async subprocess and ctx.llm fail, state resets cleanly to IDLE and future turns are unblocked."""
    llm = FakeLlm(exc=TimeoutError("planning call timed out"))
    plugin, ctx = _cross_plugin(llm)
    res = plugin.pre_llm_call(
        session_id="s_xp", turn_id="t1", model="GLM-5.3-Flash",
        user_message="改文件任务",
    )
    assert res is not None and "[plan-phases waiting]" in res["context"]
    assert plugin.wait_xp_job("s_xp", timeout=3.0)
    state = plugin._load("s_xp")
    assert state["phase"] == core.PHASE_IDLE
    assert state["auto_plan_turn"] is False
    assert state["cross_provider_plan"] is None
    assert state["xp_job"]["status"] == "error"
    assert any(ev == "stream" and p.get("status") == "error" for _s, ev, p in ctx.emitted)

    # No ctx.llm at all: same clean recovery.
    plugin2, _ = _cross_plugin(None)
    res2 = plugin2.pre_llm_call(
        session_id="s_xp2", turn_id="t1", model="GLM-5.3-Flash", user_message="x",
    )
    assert res2 is not None and "[plan-phases waiting]" in res2["context"]
    assert plugin2.wait_xp_job("s_xp2", timeout=3.0)
    assert plugin2._load("s_xp2")["phase"] == core.PHASE_IDLE
    assert plugin2._load("s_xp2")["cross_provider_plan"] is None


def test_cross_provider_branch_can_be_disabled_by_config():
    """cross_provider_planning=False restores the old refuse-and-fallback behaviour:
    the cross-provider expert no longer pairs, so the static GLM pool takes over."""
    plugin, _ = _cross_plugin(FakeLlm(parsed={"plan": "x"}), extra_cfg={"cross_provider_planning": False})
    res = plugin.pre_llm_call(
        session_id="s_xp", turn_id="t1", model="GLM-5.3-Flash", user_message="x",
    )
    # The static glm-5.3 pair still auto-plans (old behaviour preserved).
    assert res is not None and "[auto-plan]" in res["context"]
    state = plugin._load("s_xp")
    assert state["phase"] == core.PHASE_PLANNING
    assert state["session_planning_model"] == ""


def test_cross_provider_branch_status_snapshot_reports_pair():
    """The UI snapshot names the cross-provider pair and its source."""
    llm = FakeLlm(parsed={"plan": "p"})
    plugin, _ = _cross_plugin(llm)
    snap = plugin.rpc_state({"worker_model": "GLM-5.3-Flash"}, session_id="s_xp")
    assert snap["pair_source"] == "cross_provider_branch"
    assert snap["planning_model"] == "gpt-6-luna"
    assert snap["execution_model"] == "GLM-5.3-Flash"
    assert snap["pair_ready"] is True


def test_builtin_provider_honors_env_base_url_override_for_minimax_cn(monkeypatch):
    """Cleaned MINIMAX_CN_BASE_URL (even with tabs/quotes) lets built-in minimax-cn swap on that live endpoint while rejecting foreign ones."""
    monkeypatch.setenv("MINIMAX_CN_BASE_URL", '"\thttps://api.minimax.cn/v1"')
    cfg = {"auto_plan": True}
    plugin, _ = _plugin(cfg)
    plugin._expert_consult_config = lambda _sid: {
        "backend": "plugin_llm",
        "provider": "minimax-cn",
        "model": "MiniMax-M4",
    }
    plugin._provider_entry = lambda prov: {"models": {"MiniMax-M3.1-Flash": {}}} if prov == "minimax-cn" else None
    plugin._provider_entry_for_base_url = lambda _url: None
    plugin._provider_entry_by_name = lambda _prov: None

    res = plugin.pre_llm_call(session_id="s_env", turn_id="t1", model="MiniMax-M3.1-Flash")
    assert res and "planning / expert model" in res["context"]

    req_ok = plugin.before_request(
        request={"model": "MiniMax-M3.1-Flash", "messages": [{"role": "user", "content": "hi"}]},
        session_id="s_env",
        turn_id="t1",
        api_mode="openai_chat",
        provider="minimax-cn",
        model="MiniMax-M3.1-Flash",
        base_url="https://api.minimax.cn/v1",
    )
    assert req_ok is not None and req_ok["request"]["model"] == "MiniMax-M4"

    req_bad = plugin.before_request(
        request={"model": "MiniMax-M3.1-Flash", "messages": [{"role": "user", "content": "hi"}]},
        session_id="s_env",
        turn_id="t1",
        api_mode="openai_chat",
        provider="minimax-cn",
        model="MiniMax-M3.1-Flash",
        base_url="https://evil-proxy.invalid/v1",
    )
    assert req_bad is None


def test_plan_status_rpc_toggle_and_live_event_emission():
    """Verify state/toggle RPCs, unready_reason diagnostics, register hooks, and live emit_to_session updates."""
    from plan_phases.plugin import register

    ctx_reg = FakeCtx({"auto_plan": False})
    register(ctx_reg)
    assert {"state", "toggle"} <= set(ctx_reg.rpcs)

    cfg = {"auto_plan": True}
    plugin, ctx = _plugin(cfg)
    plugin._provider_entry = lambda _prov: None
    plugin._expert_consult_config = lambda _sid: {
        "backend": "agy_cli",
        "provider": "agy-acp",
        "model": "gemini-4-carbon-high",
    }

    st_cross = plugin.rpc_state({"session_id": "s_ui", "worker_model": "MiniMax-M3.1-Flash"})
    assert st_cross["ok"] is True
    assert st_cross["auto_plan"] is True
    assert st_cross["pair_ready"] is False
    assert "跨供应商专家" in st_cross["unready_reason"]

    plugin._expert_consult_config = lambda _sid: {
        "backend": "plugin_llm",
        "provider": "minimax-cn",
        "model": "MiniMax-M4",
    }
    st_ready = plugin.rpc_state({"session_id": "s_ui", "worker_model": "MiniMax-M3.1-Flash"})
    assert st_ready["pair_ready"] is True
    assert st_ready["planning_model"] == "MiniMax-M4"
    assert st_ready["execution_model"] == "MiniMax-M3.1-Flash"
    assert st_ready["pair_source"] == "dynamic_expert"

    toggled_off = plugin.rpc_toggle({"enabled": False, "session_id": "s_ui", "worker_model": "MiniMax-M3.1-Flash"})
    assert toggled_off["ok"] is True and toggled_off["auto_plan"] is False
    assert toggled_off["unready_reason"] == "已关闭自动 Plan"
    assert any(ev == "state" and pl["auto_plan"] is False for _s, ev, pl in ctx.emitted)

    plugin.rpc_toggle({"enabled": True, "session_id": "s_ui", "worker_model": "MiniMax-M3.1-Flash"})
    ctx.emitted.clear()
    plugin.pre_llm_call(session_id="s_ui", turn_id="t1", model="MiniMax-M3.1-Flash")
    assert any(ev == "state" and pl["phase"] == core.PHASE_PLANNING for _s, ev, pl in ctx.emitted)
    ctx.emitted.clear()
    plugin.plan_resume({"plan": "Step A"}, session_id="s_ui", turn_id="t1")
    assert any(
        ev == "state" and pl["phase"] == core.PHASE_EXECUTION and pl["active_plan_preview"] == "Step A"
        for _s, ev, pl in ctx.emitted
    )


def test_ui_snapshot_prefers_session_db_model_over_stale_global_and_detects_native_agy(monkeypatch):
    """Per-session DB model overrides stale global UI worker_model; slash-prefixed drafts work; native AGY returns engine='native_agy'."""
    from plan_phases import plugin as plugin_mod

    db_map = {
        "sess_minimax": ("minimax-cn", "https://api.minimax.cn/v1", "MiniMax-M3.1-Flash"),
        "sess_agy": ("agy-acp", "acp://agy", "gemini-pro-orchestrator-neon"),
    }
    monkeypatch.setattr(plugin_mod, "_read_session_route_from_db", lambda sid: db_map.get(sid, ("", "", "")))
    plugin, _ = _plugin({"auto_plan": True})
    plugin._expert_consult_config = lambda _sid: {
        "backend": "plugin_llm",
        "provider": "minimax-cn",
        "model": "MiniMax-M4",
    }

    # Stale AGY model passed from another tab's global $currentModel must not override sess_minimax's DB model
    plugin.plan_resume({"plan": "# Unified Full Plan\n1. Step X"}, session_id="sess_minimax", turn_id="t1")
    st_mm = plugin.rpc_state({"session_id": "sess_minimax", "worker_model": "gemini-pro-orchestrator-neon"})
    assert st_mm["engine"] == "plan_phases"
    assert st_mm["pair_ready"] is True
    assert st_mm["planning_model"] == "MiniMax-M4"
    assert st_mm["execution_model"] == "MiniMax-M3.1-Flash"
    assert st_mm["active_plan"] == "# Unified Full Plan\n1. Step X"

    # Native AGY session reports native_agy cleanly without '未配对'
    st_agy = plugin.rpc_state({"session_id": "sess_agy", "worker_model": "gemini-pro-orchestrator-neon"})
    assert st_agy["engine"] == "native_agy"
    assert st_agy["pair_ready"] is True
    assert st_agy["pair_source"] == "native_agy"
    assert st_agy["unready_reason"] == ""

    # Draft session with provider/model slash prefix pairs cleanly
    st_draft = plugin.rpc_state({"session_id": "", "worker_model": "minimax-cn/MiniMax-M3.1-Flash"})
    assert st_draft["engine"] == "plan_phases"
    assert st_draft["pair_ready"] is True
    assert st_draft["planning_model"] == "MiniMax-M4"
    assert st_draft["execution_model"] == "MiniMax-M3.1-Flash"


def _execution_state(plugin, sid="sf", **extra):
    state = core.new_state()
    state["phase"] = core.PHASE_EXECUTION
    state.update(extra)
    plugin._save(sid, state)


_REPORT = {"done": ["a"], "verified": ["b"], "remains": []}


def test_deliverable_path_ignores_scaffolding_and_bookkeeping():
    assert core.is_deliverable_path("C:\\proj\\lesson\\a.typ")
    assert core.is_deliverable_path("C:/Users/x/AppData/Local/hermes/plugins/p/__init__.py")
    assert not core.is_deliverable_path("C:/Users/x/AppData/Local/hermes/cache/scratch/probe.py")
    assert not core.is_deliverable_path("C:/Users/x/AppData/Local/hermes/skills/k/SKILL.md")
    assert not core.is_deliverable_path("/home/u/.hermes/memories/USER.md")
    assert not core.is_deliverable_path("")


def test_final_review_needs_a_deliverable_and_runs_at_most_twice():
    plugin, ctx = _plugin()
    _execution_state(plugin)
    handback = {**_REPORT, "reason": "final_review"}

    plugin.post_tool_call(
        function_name="write_file", function_args={"path": "C:/h/cache/scratch/x.py"},
        result='{"bytes_written": 3}', status="ok", session_id="sf",
    )
    assert plugin._load("sf")["deliverable_files"] == []
    refused = json.loads(plugin.plan_handback(handback, session_id="sf", turn_id="t1"))
    assert "nothing to review" in refused["error"]
    assert plugin._load("sf")["phase"] == core.PHASE_EXECUTION

    plugin.post_tool_call(
        function_name="patch", function_args={"path": "C:/proj/a.py"},
        result='{"success": true}', status="ok", session_id="sf",
    )
    plugin.post_tool_call(
        function_name="write_file", function_args={"path": "C:/proj/b.py"},
        result='{"error": "denied"}', status="ok", session_id="sf",
    )
    assert plugin._load("sf")["deliverable_files"] == ["C:/proj/a.py"]

    queued = json.loads(plugin.plan_handback(handback, session_id="sf", turn_id="t1"))
    assert queued["planning_turn_queued"] is True
    assert "final review" in ctx.injected[0]
    state = plugin._load("sf")
    assert state["final_review_turn"] is True and state["final_review_count"] == 1
    first = plugin.pre_llm_call(session_id="sf", turn_id="t2", model="m")
    assert "[final review]" in first["context"] and "[final review - last]" not in first["context"]

    plugin.plan_resume({"plan": "fix a.py"}, session_id="sf", turn_id="t2")
    assert plugin._load("sf")["final_review_turn"] is False
    json.loads(plugin.plan_handback(handback, session_id="sf", turn_id="t3"))
    last = plugin.pre_llm_call(session_id="sf", turn_id="t4", model="m")
    assert "[final review - last]" in last["context"]

    plugin.plan_resume({"plan": "again"}, session_id="sf", turn_id="t4")
    third = json.loads(plugin.plan_handback(handback, session_id="sf", turn_id="t5"))
    assert "already ran twice" in third["error"]


def test_final_review_is_locked_on_and_ignores_legacy_config():
    """Final review is a locked-on stage: the legacy config value is ignored."""
    on, _ = _plugin()
    _execution_state(on, deliverable_files=["C:/proj/a.py"])
    assert "final_review" in json.loads(on.plan_resume({"plan": "x"}, session_id="sf", turn_id="t1"))["message"]

    # Even a stale final_review=False in config cannot switch the review off:
    # the handback proceeds and the review happens.
    locked, _ = _plugin({"final_review": False})
    _execution_state(locked, deliverable_files=["C:/proj/a.py"])
    ok = json.loads(locked.plan_handback(
        {**_REPORT, "reason": "final_review"}, session_id="sf", turn_id="t1",
    ))
    assert "error" not in ok
    assert ok["report"]["done"] == _REPORT["done"]
    assert "final_review" in json.loads(locked.plan_resume({"plan": "x"}, session_id="sf", turn_id="t2"))["message"]


def test_final_review_hidden_line_is_injected_once_per_turn_after_a_deliverable():
    plugin, _ = _plugin()
    _execution_state(plugin, deliverable_files=["C:/proj/a.py"])
    request = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
    kwargs = dict(request=request, session_id="sf", turn_id="t1", api_mode="chat_completions", provider="p", model="m")
    first = plugin.before_request(**kwargs)
    assert first and "[final review]" in first["request"]["messages"][-1]["content"]
    assert plugin.before_request(**kwargs) is None

    bare, _ = _plugin()
    _execution_state(bare)
    assert bare.before_request(**kwargs) is None


def test_toggle_rpc_rejects_final_review_and_toggles_plan_feedback():
    """final_review toggle is refused (locked stage); plan_feedback toggles normally."""
    plugin, ctx = _plugin({"auto_plan": False})
    out = plugin.rpc_toggle({"setting": "final_review", "enabled": False}, session_id="sf")
    assert out["ok"] is False
    assert out["final_review"] is True
    assert "不可关闭" in out["error"]
    assert ctx.config.get("final_review") is None  # nothing was persisted
    assert ctx.config.get("auto_plan") is False    # auto_plan untouched

    flipped = plugin.rpc_toggle({"setting": "plan_feedback"}, session_id="sf")
    assert flipped["ok"] is True
    assert flipped["plan_feedback"] is False  # default True flipped off
    assert ctx.config.get("plan_feedback") is False
    assert plugin.rpc_state({}, session_id="sf")["final_review"] is True


def test_native_agy_route_short_circuits_before_cross_provider():
    """Native AGY routes must short-circuit before cross_provider_branch even with an expert configured."""
    plugin, _ = _cross_plugin(None)
    for sid in ("", "nonexistent-agy-session-id"):
        detail = plugin._resolve_auto_plan_pair_detail(sid, "agy-acp/gemini-3-neon")
        assert detail["source"] == "native_agy"
        assert detail["provider"] == "agy-acp"
    assert plugin.pre_llm_call(session_id="s_agy_native", turn_id="t1", model="agy-acp/gemini-3-neon") is None
    assert plugin._load("s_agy_native")["xp_job"] is None


def test_expert_session_source_is_excluded_and_write_blocked(monkeypatch):
    """Subprocesses tagged with plan-phases-expert bypass phase automation and are strictly read-only."""
    ctx = FakeCtx({"auto_plan": True}, session_source=core.XP_EXPERT_SOURCE)
    plugin = PlanPhases(ctx)
    plugin._expert_consult_config = lambda _sid: dict(_CROSS_EXPERT)
    assert plugin._is_excluded_runtime() is True
    assert plugin.pre_llm_call(session_id="s_exp", turn_id="t1", model="gpt-6.1-sol", user_message="hi") is None
    blocked_w = plugin.pre_tool_call("write_file", {"path": "x.py"}, session_id="s_exp")
    blocked_p = plugin.pre_tool_call("patch", {"path": "x.py"}, session_id="s_exp")
    assert blocked_w and blocked_w["action"] == "block"
    assert blocked_p and blocked_p["action"] == "block"
    assert plugin.pre_tool_call("read_file", {"path": "x.py"}, session_id="s_exp") is None


def test_cross_provider_target_model_is_empty_during_xp_job():
    """_target_model must return '' whenever cross_provider_plan or xp_job is active."""
    plugin, _ = _cross_plugin(None)
    st_xp = core.new_state()
    st_xp["phase"] = core.PHASE_PLANNING
    st_xp["cross_provider_plan"] = {"provider": "openai-codex", "model": "gpt-6.1-sol"}
    assert plugin._target_model(st_xp, "glm-codingplan", "GLM-5.3-Flash") == ""
    st_job = core.new_state()
    st_job["phase"] = core.PHASE_EXECUTION
    st_job["xp_job"] = {"id": "j1", "status": "running", "model": "gpt-6.1-sol"}
    assert plugin._target_model(st_job, "glm-codingplan", "GLM-5.3-Flash") == ""


def test_real_plugins_dispatch_pre_llm_call_non_blocking_under_slow_expert(monkeypatch, tmp_path):
    """Real PluginManager dispatch executes pre_llm_call <0.5s with no timeout skip while expert sleeps 1.2s."""
    import hermes_cli.plugins as plugins_mod

    plugin, _ = _cross_plugin(None, spawn_raises=False)

    def _slow_spawn(*_a, **_k):
        time.sleep(1.2)
        return "slow-blueprint-result"

    plugin._xp_spawn_expert = _slow_spawn
    mgr = plugins_mod.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    mgr._hooks["pre_llm_call"] = [plugin.pre_llm_call]
    mgr._hook_owners[("pre_llm_call", id(plugin.pre_llm_call))] = "plan-phases"
    monkeypatch.setattr(plugins_mod, "_resolve_hook_callback_timeout", lambda: 0.5)

    t0 = time.monotonic()
    results = mgr.invoke_hook(
        "pre_llm_call",
        session_id="s_dispatch",
        turn_id="t1",
        model="GLM-5.3-Flash",
        user_message="做一下规划",
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert results and "[plan-phases waiting]" in results[0]["context"]
    assert not mgr._hook_timeout_suppressed_until
    assert not mgr._hook_failures_reported
    assert plugin.wait_xp_job("s_dispatch", timeout=4.0)
    assert plugin._load("s_dispatch")["active_plan"] == "slow-blueprint-result"


def test_real_plugin_cards_validate_long_cards_and_rpc_note_agy_handoff():
    """Real gateway.plugin_cards.validate accepts plan/review/handoff cards and rpc_note_agy_handoff posts cleanly."""
    from gateway.plugin_cards import validate
    from plan_phases import xp_runner

    long_cjk = ("架构设计与文件验证清单：请仔细检查第1至第8步；" * 240)
    assert len(long_cjk) > 5000
    for card in (
        xp_runner.build_phase_card(
            "plan", card_id="plan-8k", model="gpt-6.1-sol", provider="openai-codex",
            status="待确认", elapsed_s=12.4, tools_n=5, plan_id="plan-8k", body=long_cjk,
        ),
        xp_runner.build_phase_card(
            "review", card_id="rev-8k", model="gpt-6.1-sol", provider="openai-codex",
            status="done", verdict="终审通过", elapsed_s=6.1, tools_n=2, plan_id="rev-8k", body=long_cjk,
        ),
        xp_runner.build_phase_card(
            "handoff", card_id="hoff-1", from_role="planning", from_model="Neon",
            to_role="execution", to_model="Hydrogen", reason="原生计划已交执行",
        ),
    ):
        norm, err = validate(card, "plan-phases")
        assert err is None, f"plugin_cards.validate rejected {card['id']}: {err}"
        assert norm is not None and norm["plugin_id"] == "plan-phases"

    plugin, ctx = _plugin({"auto_plan": True})
    out = plugin.rpc_note_agy_handoff(
        {"session_id": "local-agy-1", "tool": "exit_plan_mode", "planning_model": "Neon", "execution_model": "Hydrogen"},
        session_id="local-agy-1",
    )
    assert out == {"ok": True}
    assert ctx.posted_cards
    posted_card = ctx.posted_cards[-1][1]
    norm, err = validate(posted_card, "plan-phases")
    assert err is None and norm["directive"]["attrs"]["from_model"] == "Neon"
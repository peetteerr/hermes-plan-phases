"""Offline regression suite for the plan-phases decision logic."""

from __future__ import annotations

import time

from plan_phases import core


def test_new_state_is_idle_and_silent():
    state = core.new_state()
    assert state["phase"] == core.PHASE_IDLE
    assert state["handback_pending"] is False
    assert core.tool_refusal(state, "write_file") is None


def test_report_normalizes_three_parts():
    report = core.normalize_report({"done": ["step 1"], "verified": "tests pass", "remains": []})
    assert report == {"done": ["step 1"], "verified": ["tests pass"], "remains": []}
    assert core.report_is_valid(report)


def test_report_requires_all_three_parts():
    assert not core.report_is_valid({"done": [], "verified": []})
    assert "Done:" in core.format_report(core.normalize_report({"done": [], "verified": [], "remains": ["x"]}))


def test_first_failure_is_the_execution_models():
    state = core.new_state()
    core.on_plan_approved(state, "/tmp/plan.md", 1, time.time(), 900.0)
    sig = core.failure_signature("terminal", {"command": "pytest -q"})
    assert core.note_failure(state, sig) == 1
    assert state["handback_pending"] is False
    assert core.tool_refusal(state, "write_file") is None


def test_second_failure_forces_the_handback():
    state = core.new_state()
    core.on_plan_approved(state, "/tmp/plan.md", 1, time.time(), 900.0)
    sig = core.failure_signature("terminal", {"command": "pytest -q"})
    core.note_failure(state, sig)
    core.note_failure(state, sig)
    assert state["handback_pending"] is True
    assert state["handback_reason"] == core.FAILURE_REASON
    refusal = core.tool_refusal(state, "write_file")
    assert refusal and core.HANDOFF_TOOL in refusal
    # The handback tool itself stays callable.
    assert core.tool_refusal(state, core.HANDOFF_TOOL) is None


def test_different_verifications_do_not_accumulate():
    state = core.new_state()
    core.on_plan_approved(state, "/tmp/plan.md", 1, time.time(), 900.0)
    core.note_failure(state, core.failure_signature("terminal", {"command": "pytest -q"}))
    core.note_failure(state, core.failure_signature("terminal", {"command": "ruff check"}))
    assert state["handback_pending"] is False


def test_planning_turn_refuses_editing_tools_until_resume():
    state = core.new_state()
    core.on_handback(state, {"done": [], "verified": [], "remains": ["x"]}, time.time())
    refusal = core.tool_refusal(state, "write_file")
    assert refusal and core.RESUME_TOOL in refusal
    assert core.tool_refusal(state, "read_file") is None
    assert core.tool_refusal(state, core.RESUME_TOOL) is None


def test_after_handback_the_turn_ends():
    state = core.new_state()
    core.on_handback(state, {"done": [], "verified": [], "remains": []}, time.time())
    state["ended_turn_id"] = "turn-7"
    refusal = core.tool_refusal(state, "read_file", turn_id="turn-7")
    assert refusal and "End this turn" in refusal
    # A later turn is not blocked by the previous turn's end.
    assert core.tool_refusal(state, "read_file", turn_id="turn-8") is None


def test_zero_interval_disables_the_timed_review():
    now = time.time()
    state = core.new_state()
    core.on_plan_approved(state, "/tmp/plan.md", 1, now, 0.0)
    assert state["review_due_at"] == 0.0
    assert core.review_due(state, now + 10000) is False


def test_review_interval_and_steer_trigger():
    now = time.time()
    state = core.new_state()
    core.on_plan_approved(state, "/tmp/plan.md", 1, now, 60.0)
    assert core.review_due(state, now + 10) is False
    assert core.review_due(state, now + 61) is True


def test_steer_rows_are_detected():
    history = [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "[OUT-OF-BAND USER MESSAGE]\nstop\n[/OUT-OF-BAND USER MESSAGE]",
         "display_kind": "steer"},
    ]
    assert core.steer_seen(history) is True
    assert core.steer_seen([{"role": "user", "content": "hi"}]) is False


def test_hidden_line_injects_into_codex_responses_input():
    payload = {
        "model": "m",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "go"}]},
        ],
    }
    out = core.inject_hidden_line(payload, "[plan review due] ping", api_mode="codex_responses")
    assert out is not None
    content = out["input"][-1]["content"]
    assert content[-1] == {"type": "input_text", "text": "[plan review due] ping"}
    # 原始 payload 不被就地修改
    assert payload["input"][-1]["content"] == [{"type": "input_text", "text": "go"}]


def test_hidden_line_injects_into_codex_responses_string_content():
    payload = {"model": "m", "input": [{"role": "user", "content": "go"}]}
    out = core.inject_hidden_line(payload, "LINE", api_mode="codex_responses")
    assert out is not None
    assert out["input"][-1]["content"].endswith("go\n\nLINE")


def test_hidden_line_skips_unknown_shapes():
    assert core.inject_hidden_line({"model": "m"}, "LINE") is None
    assert core.inject_hidden_line({"model": "m", "input": []}, "LINE") is None
    assert core.inject_hidden_line(
        {"model": "m", "input": [{"role": "assistant", "content": "x"}]}, "LINE"
    ) is None


def test_hidden_line_injects_into_messages_shape():
    payload = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
    out = core.inject_hidden_line(payload, "LINE", api_mode="chat_completions")
    assert out is not None
    assert out["messages"][-1]["content"] == "go\n\nLINE"


def test_planning_turn_message_carries_the_report():
    message = core.planning_turn_message({"done": ["a"], "verified": ["b"], "remains": ["c"]},
                                          core.FAILURE_REASON)
    assert "[plan review]" in message
    assert "Done: a" in message and "Verified: b" in message and "Remains: c" in message


def test_auto_plan_start_uses_lightweight_write_only_refusals():
    state = core.new_state()
    core.on_auto_plan_start(state)
    assert state["phase"] == core.PHASE_PLANNING
    assert state["auto_plan_turn"] is True
    # Only write_file and patch are refused by default during auto-plan planning.
    assert core.tool_refusal(state, "write_file")
    assert core.tool_refusal(state, "patch")
    assert core.tool_refusal(state, "terminal") is None
    assert core.tool_refusal(state, "read_file") is None
    assert core.tool_refusal(state, core.RESUME_TOOL) is None

    # Legacy manual handback still blocks terminal during planning.
    legacy = core.new_state()
    core.on_handback(legacy, {"done": [], "verified": [], "remains": ["x"]}, time.time())
    assert legacy["auto_plan_turn"] is False
    assert core.tool_refusal(legacy, "terminal")


def test_hidden_line_injects_into_trailing_function_call_output_without_mutating_prefix():
    user_item = {"role": "user", "content": [{"type": "input_text", "text": "go"}]}
    req_str = {
        "model": "m",
        "input": [
            user_item,
            {"type": "function_call", "call_id": "c1", "name": "terminal", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": '{"exit_code": 0}'},
        ],
    }
    out_str = core.inject_hidden_line(req_str, "[plan review due] ping", api_mode="codex_responses")
    assert out_str is not None
    # Prefix items (including user_item) remain byte-identical.
    assert out_str["input"][0] is req_str["input"][0]
    assert out_str["input"][0]["content"] == [{"type": "input_text", "text": "go"}]
    assert out_str["input"][-1]["output"] == '{"exit_code": 0}\n\n[plan review due] ping'
    assert req_str["input"][-1]["output"] == '{"exit_code": 0}'

    req_list = {
        "model": "m",
        "input": [
            user_item,
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "ok"}]},
        ],
    }
    out_list = core.inject_hidden_line(req_list, "REVIEW_LINE", api_mode="codex_responses")
    assert out_list is not None
    assert out_list["input"][0] is req_list["input"][0]
    assert out_list["input"][-1]["output"] == [
        {"type": "input_text", "text": "ok"},
        {"type": "input_text", "text": "REVIEW_LINE"},
    ]


def test_internal_continuation_markers_round_trip():
    for kind in ("exec", "rework", "relay"):
        msg = core.make_internal_continuation(kind, "job123")
        assert core.is_internal_continuation(msg + "\n请继续") == (kind, "job123")
    assert core.is_internal_continuation("继续") == ("", "")
    assert core.is_internal_continuation("请修改蓝图第2步") == ("", "")


def test_parse_final_review_verdict_is_fail_closed():
    assert core.parse_final_review_verdict("【终审通过】\n一切核验无误") == ("pass", "一切核验无误")
    assert core.parse_final_review_verdict("【终审返工】\n第2页图表溢出") == ("rework", "第2页图表溢出")
    assert core.parse_final_review_verdict("") == ("invalid", "")
    assert core.parse_final_review_verdict("没有写通过或返工标记的正文") == ("invalid", "没有写通过或返工标记的正文")
    assert core.parse_final_review_verdict("【终审通过】\n但又有【终审返工】") == ("invalid", "【终审通过】\n但又有【终审返工】")


def test_on_resume_preserves_long_blueprint_up_to_60000_chars():
    state = core.new_state()
    long_plan = "步骤一：" + ("详细设计要点与验证命令。" * 800)
    assert len(long_plan) > 8000
    core.on_resume(state, 100.0, 900.0, plan=long_plan, queue_turn=False)
    assert len(state["active_plan"]) == len(long_plan)
    assert state["active_plan"] == long_plan

"""Pure decision logic for the plan-phases plugin.

Nothing here imports Hermes: every decision the plugin makes about phase,
refusal and review timing is computed in this module so it can be exercised
offline. ``plan_phases.plugin`` only wires these decisions to the seams.

The phase machine mirrors agy's two-phase architecture (Antigravity CLI):

* ``planning``   -- the planning turn: editing tools are refused until the
                    exit tool (``plan_resume``) is called.
* ``execution``  -- the execution turn: the approved plan is carried out.
                    A handback (``plan_handback``) returns to ``planning``.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Iterable, Mapping

PHASE_IDLE = "idle"
PHASE_PLANNING = "planning"
PHASE_EXECUTION = "execution"

HANDOFF_TOOL = "plan_handback"
RESUME_TOOL = "plan_resume"

#: agy refuses "editing tools" during a planning turn. Hermes' equivalent set:
#: the tools that change the working tree or run commands.
DEFAULT_PLANNING_REFUSALS = (
    "write_file",
    "patch",
    "terminal",
    "execute_code",
    "code_execution",
    "delegate_task",
    "browser",
)

DEFAULT_AUTO_PLAN_REFUSALS = ("write_file", "patch")

AUTO_PLAN_START_PROTOCOL = (
    "[auto-plan] You are the stronger planning / expert model; Plan mode is on. "
    "A weaker execution model sits downstream and cannot ask you questions once handed off, "
    "so make all design, root-cause, and file-edit decisions now. File-edit tools ({refused}) "
    "are refused until you call {resume_tool} (directly or via tool_call).\n"
    "- Pure questions, reviews, or read-only diagnosis needing no file edits: investigate "
    "read-only if needed, answer directly, and stop (do NOT call {resume_tool}).\n"
    "- Small settled edits: skip deep investigation and call {resume_tool}(plan=...) at once "
    "with 1-2 sentences.\n"
    "- Complex edits/fixes: investigate read-only, decide exact files/steps/verification and "
    "a short 'Re-plan if:' list, then call {resume_tool}(plan=...) immediately (unless the "
    "user asked to approve the plan first). Do NOT wait for approval; the execution model "
    "takes over right after {resume_tool} returns (and hands back via {handoff_tool} if blocked)."
)

AUTO_PLAN_REVIEW_PROTOCOL = (
    "[auto-plan review] Plan mode is back on — you are the stronger planning / expert "
    "reviewer. Compare the execution report with the plan, resolve any blockers or design "
    "decisions, and either answer directly if done or call {resume_tool}(plan=...) to resume execution."
)

AUTO_PLAN_EXECUTION_HANDOFF = (
    "Plan mode is off. Execution model is now active in this same conversation; editing "
    "tools are unlocked. Carry out the plan step by step and verify as specified. Call "
    "{handoff_tool}(done=[...], verified=[...], remains=[...], reason=...) if a verification "
    "fails twice, an assumption breaks, or you need a new design decision."
)

#: agy's "Re-plan if:" family -- the handback reasons we can detect.
REVIEW_DUE_REASON = "review_due"
FAILURE_REASON = "verification_failed_twice"
STEER_REASON = "user_wrote_while_working"

HANDOFF_REFUSAL = (
    "[plan review due] Call {tool} now, with a status report as its reason: "
    "which plan steps are done, what verifications ran and what they showed, and "
    "what remains; do not act on the message yourself. Do not call any other tool "
    "first; other tools are refused until you have handed back."
)

PLANNING_REFUSAL = (
    "[plan review] Plan mode is on: this turn runs on the planning model. "
    "Editing tools are refused until {tool} is called."
)

TURN_ENDED_REFUSAL = (
    "The handback is recorded. End this turn now with one line: what is done, "
    "what was verified, what remains. Do not call any more tools."
)

#: The hidden line agy injects into the outbound request when a review comes due.
REVIEW_DUE_LINE = (
    "[plan review due] The user sent the message above while you were working. "
    "Every user message is handled by the planning model, so call {tool} now, with "
    "a status report as its reason: which plan steps are done, what verifications "
    "ran and what they showed, and what remains; do not act on the message "
    "yourself. Do not call any other tool first; other tools are refused until you "
    "have handed back."
)

#: The hidden line the planning turn opens with (agy "[plan review]").
PLANNING_TURN_LINE = (
    "[plan review] Plan mode is on: this turn runs on the planning model. The "
    "execution model handed back with the report below because it needed a "
    "decision, because a scheduled review came due, or because the user wrote "
    "while it was working. Editing tools are refused until {tool} is called."
)

REPORT_FIELDS = ("done", "verified", "remains")

#: Final review of a finished product by the paired planning model. It runs only when the
#: execution model wrote deliverable files this user turn, and sends work back at most once.
FINAL_REVIEW_REASON = "final_review"
FINAL_REVIEW_MAX = 2  # reviews per user turn: the first may bounce once, the second must conclude
DELIVERABLE_WRITE_TOOLS = ("write_file", "patch")
_NON_DELIVERABLE_PARTS = frozenset({
    "scratch", "tmp", "temp", "cache", "probe", "probes", "__pycache__", "backups",
    "node_modules", "skills", "memories", "plugin-data", "logs",
})

FINAL_REVIEW_EXECUTION_HINT = (
    "\nProduct delivery: when the work is finished AND you wrote deliverable files this turn, "
    "do not deliver to the user yourself; call {handoff_tool}(done=[...], verified=[...], "
    "remains=[...], reason=\"final_review\") so the planning model checks the finished product "
    "first. Pure Q&A, read-only work, or a turn with no deliverable file: just answer."
)

FINAL_REVIEW_HIDDEN_LINE = (
    "[final review] You have written deliverable files this turn. When the work is finished, "
    "call {tool}(done=[...], verified=[...], remains=[...], reason=\"final_review\") instead of "
    "replying with the delivery yourself; the planning model checks the product first."
)

FINAL_REVIEW_PROTOCOL = (
    "[final review] You are the stronger planning / expert model. The execution model says the "
    "product is finished and hands it over for a check before the user sees it. Verify against "
    "the plan and its status report, judging facts, not taste: (1) the claimed files really "
    "changed (read them), (2) the verification really ran and passed (re-run the cheapest "
    "decisive check yourself), (3) no requested scope was silently dropped, (4) like items "
    "across the whole deliverable are consistent (when the user pointed at one instance, check "
    "its siblings).\n"
    "- All sound: reply to the user directly with the final delivery (what was done, what was "
    "verified, residual risk) and do NOT call {resume_tool}.\n"
    "- Something real is wrong: call {resume_tool}(plan=...) with the exact fixes and the check "
    "to rerun. This review can send work back only once."
)

FINAL_REVIEW_LAST_PROTOCOL = (
    "[final review - last] This is the second and last final review for this user turn. Do NOT "
    "call {resume_tool}. Verify the product the same way (read the files, re-run the decisive "
    "check), then deliver to the user now: state what is verified and list any remaining defect "
    "or risk plainly so the user can decide."
)


# ---------------------------------------------------------------------------
# Plan feedback (计划反馈): the expert's blueprint is shown to the user and the
# turn stops until the user replies, so the two sides align BEFORE any edit.
# ---------------------------------------------------------------------------

PLAN_FEEDBACK_REASON = "plan_feedback"

#: Appended to the expert's plan hand-off when the feedback switch is on. The
#: worker relays the blueprint, states its own understanding of the user's need,
#: and ends the turn WITHOUT touching tools.
PLAN_FEEDBACK_RELAY_PROTOCOL = (
    "[plan feedback] 规划侧已产出（或按用户意见修订）本回合的执行蓝图（附在下方）。你现在的唯一任务是把它反馈给用户做开工前对齐，"
    "然后结束回合等待用户回复：\n"
    "1. 逐字转述「专家蓝图正文」部分的全部内容，不要改写、不要总结、不要增删（可加小标题，但内容不许动）；\n"
    "2. 用你自己的话补一段「我对需求的理解」：用户要什么、达到什么效果算完成、哪些是自己的理解而非用户原话，"
    "有不确定或多种做法的地方明确列出来让用户拍板；\n"
    "3. 说明：回复「继续」（或提出修改意见）后即按蓝图开工；\n"
    "4. 本回合到此为止：不要调用任何工具，不要开始执行，不要预做任何准备动作。\n"
    "专家蓝图正文：\n{plan}"
)

#: The user answered the blueprint feedback. Turn starts in EXECUTION phase:
#: editing tools are unlocked, the plan is authoritative, no re-planning.
PLAN_FEEDBACK_CONTINUATION_LINE = (
    "[plan feedback acknowledged] 用户已看过蓝图并回复（未提异议或仅作澄清）。按专家蓝图直接开工执行，"
    "不要重新规划、不要再次向用户转述蓝图或索要确认；把用户的回复当作开工确认与补充要求一并执行。"
)

#: The user's reply raised objections or change requests: go back to the expert
#: for a revised blueprint (planning turn), not straight into execution.
PLAN_FEEDBACK_REVISION_PROTOCOL = (
    "[plan feedback revision] 用户已看过蓝图并提出了修改意见。你是规划模型：请结合用户的意见修订蓝图，"
    "修订后的蓝图会再次反馈给用户确认（计划反馈环节重复，直到用户认可）。"
)

#: Plain go-ahead replies to the blueprint (exact match, lowercased, punctuation stripped).
PLAN_FEEDBACK_ACKS = frozenset({
    "继续", "继续吧", "继续干", "继续执行", "开工", "开工吧", "好的", "好", "好嘞", "可以",
    "可以了", "行", "行吧", "嗯", "嗯嗯", "ok", "okay", "没问题", "同意", "确认", "收到",
    "就这样", "按这个来", "就这么干", "就这么办", "是的", "对的", "对", "没错",
    "通过", "批准", "执行吧", "开始吧", "开始", "干吧", "go", "go ahead", "continue", "yes",
    "y", "fine",
})


def plan_feedback_is_ack(text: Any) -> bool:
    """Whether the user's reply to the blueprint is a plain go-ahead.

    Anything that is not clearly an approval counts as revision feedback:
    the safe default is one more alignment round, never silent execution.
    """
    clean = str(text or "").strip().strip("。，！!？?.,、~～…—- \t\n").lower()
    if not clean:
        return False
    if clean in PLAN_FEEDBACK_ACKS:
        return True
    if len(clean) <= 12 and any(
        key in clean for key in ("继续", "开工", "同意", "没问题", "确认", "收到", "ok", "通过", "批准", "可以", "行", "好")
    ):
        return not any(
            key in clean for key in ("不", "别", "先不", "暂停", "等等", "等一下", "一下", "改", "换", "质疑", "但是", "但", "不过")
        )
    return False


# ---------------------------------------------------------------------------
# Cross-provider async streaming, internal wakes, and fail-closed verdict parsing
# ---------------------------------------------------------------------------

XP_EXPERT_SOURCE = "plan-phases-expert"
INTERNAL_EXEC_PREFIX = "[plan-phases-internal:exec:"
INTERNAL_REWORK_PREFIX = "[plan-phases-internal:rework:"
INTERNAL_RELAY_PREFIX = "[plan-phases-internal:relay:"

FINAL_REVIEW_PASS_MARKERS = ("【终审通过】", "[终审通过]", "【通过】")
FINAL_REVIEW_REWORK_MARKERS = ("【终审返工】", "[终审返工]", "【返工】")

XP_WAITING_PROTOCOL = (
    "[plan-phases waiting] 跨供应商规划专家（{provider}/{model}）正在后台调研并流式产出本回合蓝图，"
    "实时进度与正文已直接推送到桌面端顶部 Plan 横幅。你现在的唯一动作：不要调用任何工具，"
    "只用 1 句简短中文告诉用户「规划专家 {model} 正在后台流式产出方案，上方 Plan 横幅可实时查看」，然后结束本回合。"
)

XP_REWORK_HANDOFF = (
    "[final review rework] 终审专家（{provider}/{model}）核验后要求返工，编辑工具已解锁。"
    "请严格按下方终审返工意见修改并完成验证；完成后务必调用 {handoff_tool}(done=[...], verified=[...], "
    "remains=[...], reason=\"final_review\") 交回终审，不要直接向用户交付。\n\n终审返工意见：\n{feedback}"
)


def make_internal_continuation(kind: str, job_id: str) -> str:
    """Internal wake sentinel injected once by background cross-provider jobs."""
    return f"[plan-phases-internal:{kind}:{job_id}]"


def is_internal_continuation(text: Any) -> tuple[str, str]:
    """Return ``(kind, job_id)`` when *text* is an internal plan-phases continuation wake."""
    s = str(text or "")
    for kind, prefix in (
        ("exec", INTERNAL_EXEC_PREFIX),
        ("rework", INTERNAL_REWORK_PREFIX),
        ("relay", INTERNAL_RELAY_PREFIX),
    ):
        idx = s.find(prefix)
        if idx >= 0:
            rest = s[idx + len(prefix) :]
            end = rest.find("]")
            if end >= 0:
                return kind, rest[:end].strip()
    return "", ""


def parse_final_review_verdict(text: Any) -> tuple[str, str]:
    """Parse an explicit fail-closed review verdict from the expert output.

    Returns ``("pass" | "rework" | "invalid", body)``. Any empty response, missing
    marker, or ambiguous marker combination is treated strictly as ``"invalid"``.
    """
    clean = str(text or "").strip()
    if not clean:
        return "invalid", ""
    non_empty = [line.strip() for line in clean.splitlines() if line.strip()]
    head = "\n".join(non_empty[:3])[:220]
    has_pass = any(m in head for m in FINAL_REVIEW_PASS_MARKERS)
    has_rework = any(m in head for m in FINAL_REVIEW_REWORK_MARKERS)
    if has_pass and not has_rework:
        body = clean
        for m in FINAL_REVIEW_PASS_MARKERS:
            body = body.replace(m, "", 1)
        return "pass", body.strip() or clean
    if has_rework and not has_pass:
        body = clean
        for m in FINAL_REVIEW_REWORK_MARKERS:
            body = body.replace(m, "", 1)
        return "rework", body.strip() or clean
    return "invalid", clean


def new_state() -> dict:
    """A fresh per-session state record."""
    return {
        "phase": PHASE_IDLE,
        "plan_path": "",
        "plan_revision": 0,
        "approved_at": 0.0,
        "review_due_at": 0.0,
        "handback_pending": False,
        "handback_reason": "",
        "report": None,
        "failures": {},
        "ended_turn_id": "",
        "injected_turn_id": "",
        "steer_seen": False,
        "auto_plan_turn": False,
        "pending_planning_turn": False,
        "pending_execution_turn": False,
        "active_plan": "",
        "session_planning_model": "",
        "session_execution_model": "",
        "session_dual_provider": "",
        "deliverable_files": [],
        "final_review_count": 0,
        "final_review_turn": False,
        "final_review_hint_turn": "",
        "pending_plan_feedback": False,
        "plan_feedback_origin": "",
        "plan_feedback_count": 0,
        "plan_feedback_relay_turn": "",
        "xp_job": None,
        "xp_execution_ready": False,
        "xp_rework_ready": False,
        "xp_relay_ready": False,
        "cross_provider_plan": None,
        "cross_provider_final_review": None,
        "final_review_blocked": False,
        "final_review_blocked_reason": "",
        "card_bodies": {},
    }


def is_deliverable_path(path: Any) -> bool:
    """Whether a written path is a product file rather than scaffolding or bookkeeping."""
    parts = [p.lower() for p in str(path or "").replace("\\", "/").split("/") if p]
    if not parts:
        return False
    return not any(p in _NON_DELIVERABLE_PARTS for p in parts[:-1])


def write_succeeded(result: Any) -> bool:
    """A tool result that names an error (or ``success: false``) is not a write."""
    payload = result
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return True
    if isinstance(payload, Mapping):
        if payload.get("error") or payload.get("success") is False:
            return False
    return True


def note_deliverable(state: dict, path: str) -> bool:
    """Remember a deliverable file written this user turn; True when it is new."""
    files = list(state.get("deliverable_files") or [])
    clean = str(path).replace("\\", "/")
    if clean in files:
        return False
    files.append(clean)
    state["deliverable_files"] = files[-20:]
    return True


def wants_final_review(reason: Any) -> bool:
    return str(reason or "").strip().lower().startswith(FINAL_REVIEW_REASON)


def on_auto_plan_start(state: dict) -> None:
    """Start a fresh user turn in lightweight planning phase (AGY-style)."""
    state["phase"] = PHASE_PLANNING
    state["auto_plan_turn"] = True
    state["handback_pending"] = False
    state["handback_reason"] = ""
    state["ended_turn_id"] = ""
    state["injected_turn_id"] = ""
    state["pending_planning_turn"] = False
    state["pending_execution_turn"] = False
    state["failures"] = {}
    state["session_planning_model"] = ""
    state["session_execution_model"] = ""
    state["session_dual_provider"] = ""
    state["deliverable_files"] = []
    state["final_review_count"] = 0
    state["final_review_turn"] = False
    state["final_review_hint_turn"] = ""
    state["pending_plan_feedback"] = False
    state["plan_feedback_origin"] = ""
    state["plan_feedback_count"] = 0
    state["plan_feedback_relay_turn"] = ""
    state["xp_job"] = None
    state["xp_execution_ready"] = False
    state["xp_rework_ready"] = False
    state["xp_relay_ready"] = False
    state["cross_provider_plan"] = None
    state["cross_provider_final_review"] = None
    state["final_review_blocked"] = False
    state["final_review_blocked_reason"] = ""


def normalize_report(args: Mapping[str, Any]) -> dict:
    """Normalize a status report into ``done`` / ``verified`` / ``remains`` lists."""
    report: dict[str, list[str]] = {}
    for field in REPORT_FIELDS:
        value = args.get(field)
        if value is None:
            items: list[str] = []
        elif isinstance(value, str):
            items = [value.strip()] if value.strip() else []
        elif isinstance(value, (list, tuple)):
            items = [str(item).strip() for item in value if str(item).strip()]
        else:
            items = [str(value).strip()]
        report[field] = items
    return report


def report_is_valid(report: Mapping[str, Any]) -> bool:
    """A report needs all three parts present (they may be empty lists)."""
    return all(field in report for field in REPORT_FIELDS)


def report_parts_present(args: Mapping[str, Any]) -> bool:
    """Whether the caller supplied all three report parts.

    Checked against the RAW arguments, not the normalized report: normalizing
    fills a missing part with an empty list, so a handback that carried no
    status report at all would otherwise look valid.
    """
    return all(field in args for field in REPORT_FIELDS)


def format_report(report: Mapping[str, Any]) -> str:
    """Render a status report the way the planning model should read it."""
    labels = {"done": "Done", "verified": "Verified", "remains": "Remains"}
    lines = []
    for field in REPORT_FIELDS:
        items = list(report.get(field) or [])
        lines.append(f"{labels[field]}: " + ("; ".join(items) if items else "(nothing)"))
    return "\n".join(lines)


def failure_signature(tool_name: str, args: Any) -> str:
    """A stable identity for "the same verification".

    agy hands back when "a verification the plan specified has failed twice".
    The plugin cannot read the plan's verification list, so it approximates the
    verification with the failing tool call's own identity: same tool, same
    payload. Reruns of one command therefore count twice, which is the case
    agy describes.
    """
    payload: Any = args
    if isinstance(args, Mapping):
        for key in ("command", "code", "script", "path", "file_path"):
            if key in args:
                payload = {key: args[key]}
                break
        else:
            payload = dict(args)
    try:
        blob = json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError):
        blob = str(payload)
    digest = hashlib.sha256(f"{tool_name}|{blob}".encode("utf-8")).hexdigest()[:16]
    return f"{tool_name}:{digest}"


def note_failure(state: dict, signature: str, limit: int = 2) -> int:
    """Count one failure of ``signature``; return the new count.

    The first failure is the execution model's to fix; the second one belongs to
    the planning model (agy: "The first failed attempt at a step is yours to fix;
    the second is the planning model's").
    """
    failures = dict(state.get("failures") or {})
    count = int(failures.get(signature, 0)) + 1
    failures[signature] = count
    state["failures"] = failures
    if count >= max(1, limit):
        state["handback_pending"] = True
        state["handback_reason"] = FAILURE_REASON
    return count


def clear_failures(state: dict) -> None:
    state["failures"] = {}


def on_plan_approved(state: dict, plan_path: str, revision: Any, now: float, interval: float) -> None:
    """plan-mode reported an approved plan: the execution phase starts."""
    state["phase"] = PHASE_EXECUTION
    state["plan_path"] = str(plan_path or "")
    try:
        state["plan_revision"] = int(revision)
    except (TypeError, ValueError):
        state["plan_revision"] = 0
    state["approved_at"] = float(now)
    state["review_due_at"] = _due_at(now, interval)
    state["handback_pending"] = False
    state["handback_reason"] = ""
    state["report"] = None
    state["failures"] = {}
    state["ended_turn_id"] = ""
    state["injected_turn_id"] = ""
    state["auto_plan_turn"] = False
    state["pending_planning_turn"] = False
    state["pending_execution_turn"] = False


def on_handback(state: dict, report: Mapping[str, Any], now: float) -> None:
    """The execution model handed back: the next turn is a planning turn."""
    state["phase"] = PHASE_PLANNING
    state["handback_pending"] = False
    state["handback_reason"] = ""
    state["report"] = dict(report)
    state["review_due_at"] = float(now)
    state["pending_planning_turn"] = True
    state["pending_execution_turn"] = False


def on_resume(
    state: dict, now: float, interval: float, *, plan: str = "", queue_turn: bool = True,
) -> None:
    """The exit tool was called: execution continues."""
    state["phase"] = PHASE_EXECUTION
    state["handback_pending"] = False
    state["handback_reason"] = ""
    state["report"] = None
    state["failures"] = {}
    state["approved_at"] = float(now)
    state["review_due_at"] = _due_at(now, interval)
    state["ended_turn_id"] = ""
    state["injected_turn_id"] = ""
    state["pending_planning_turn"] = False
    state["pending_execution_turn"] = bool(queue_turn)
    state["final_review_turn"] = False
    state["pending_plan_feedback"] = False
    state["plan_feedback_origin"] = ""
    state["xp_execution_ready"] = False
    state["xp_rework_ready"] = False
    state["xp_relay_ready"] = False
    if plan and str(plan).strip():
        state["active_plan"] = str(plan).strip()[:60000]


def _due_at(now: float, interval: float) -> float:
    """When the next scheduled review is due. ``interval <= 0`` disables it (0.0)."""
    try:
        interval = float(interval)
    except (TypeError, ValueError):
        interval = 0.0
    return float(now) + interval if interval > 0 else 0.0


def review_due(state: dict, now: float) -> bool:
    """Whether a scheduled review has come due for this session."""
    if state.get("phase") != PHASE_EXECUTION:
        return False
    if state.get("handback_pending"):
        return True
    due_at = float(state.get("review_due_at") or 0.0)
    return bool(due_at) and now >= due_at


def steer_seen(conversation_history: Iterable[Any]) -> bool:
    """Whether the user wrote into the running turn (agy: a steer row).

    Hermes delivers a mid-turn user message as a ``role: user`` row carrying
    ``display_kind == "steer"``.
    """
    for row in conversation_history or ():
        if not isinstance(row, Mapping):
            continue
        if row.get("role") != "user":
            continue
        if str(row.get("display_kind") or "") == "steer":
            return True
    return False


def tool_refusal(
    state: dict,
    tool_name: str,
    turn_id: str = "",
    planning_refusals: Iterable[str] = DEFAULT_PLANNING_REFUSALS,
    auto_plan_refusals: Iterable[str] = DEFAULT_AUTO_PLAN_REFUSALS,
) -> str | None:
    """The refusal text for a tool call, or ``None`` to let the call through.

    Order matters: a pending handback outranks the planning gate, and a turn
    that already handed back refuses every further tool so the turn ends.
    """
    if state.get("ended_turn_id") and turn_id and state["ended_turn_id"] == turn_id:
        return TURN_ENDED_REFUSAL
    if state.get("handback_pending"):
        if tool_name == HANDOFF_TOOL:
            return None
        return HANDOFF_REFUSAL.format(tool=HANDOFF_TOOL)
    if state.get("phase") == PHASE_PLANNING:
        refused = set(auto_plan_refusals) if state.get("auto_plan_turn") else set(planning_refusals)
        if tool_name in refused:
            return PLANNING_REFUSAL.format(tool=RESUME_TOOL)
    return None


def inject_hidden_line(payload: Mapping[str, Any], line: str, api_mode: str = "") -> dict | None:
    """Append a hidden line to the outbound request copy, never to the transcript.

    Two wire shapes are supported:

    * ``messages`` -- chat_completions / anthropic_messages.
    * ``input`` -- codex_responses (the Responses API).

    Any other shape returns ``None``: a malformed request is worse than a missing
    hint, and the tool-refusal text carries the same instruction to the model.
    """
    if not isinstance(payload, Mapping):
        return None

    items = payload.get("input")
    if isinstance(items, list) and items:
        return _inject_into_input(payload, items, line)

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, Mapping):
        return None
    roles = {"user"} if api_mode == "anthropic_messages" else {"user", "tool"}
    if last.get("role") not in roles:
        return None
    content = last.get("content")
    if isinstance(content, str):
        updated = content + "\n\n" + line
    elif isinstance(content, list):
        updated = [*content, {"type": "text", "text": line}]
    else:
        return None
    return {**payload, "messages": [*messages[:-1], {**last, "content": updated}]}


def _inject_into_input(payload: Mapping[str, Any], items: list, line: str) -> dict | None:
    """Append the hidden line into the tail of a Responses-API input array, preserving prefix KV cache."""
    if items and isinstance(items[-1], Mapping) and items[-1].get("type") == "function_call_output":
        tail = items[-1]
        output = tail.get("output")
        if isinstance(output, str):
            new_items = [*items[:-1], {**tail, "output": output + "\n\n" + line}]
            return {**payload, "input": new_items}
        if isinstance(output, list):
            new_items = [*items[:-1], {**tail, "output": [*output, {"type": "input_text", "text": line}]}]
            return {**payload, "input": new_items}
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if not isinstance(item, Mapping) or item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str):
            updated = content + "\n\n" + line
        elif isinstance(content, list):
            updated = [*content, {"type": "input_text", "text": line}]
        else:
            continue
        new_items = [*items]
        new_items[index] = {**item, "content": updated}
        return {**payload, "input": new_items}
    return None


def planning_turn_message(report: Mapping[str, Any] | None, reason: str = "") -> str:
    """The message that opens the planning turn after a handback."""
    reason_text = {
        REVIEW_DUE_REASON: "because a scheduled review came due",
        FAILURE_REASON: "because a verification failed twice",
        STEER_REASON: "because the user wrote while it was working",
        FINAL_REVIEW_REASON: "because the product is finished and awaits your final review",
        PLAN_FEEDBACK_REASON: "to let the user review the blueprint before work starts",
    }.get(reason, "because it needed a decision")
    body = PLANNING_TURN_LINE.format(tool=RESUME_TOOL)
    body += f" It handed back {reason_text}."
    if report:
        body += "\n\nStatus report:\n" + format_report(report)
    return body


def execution_turn_message(plan_path: str) -> str:
    """The message that opens the execution turn after a planning turn."""
    target = f" at {plan_path}" if plan_path else ""
    return f"Continue the approved plan{target}. Work through its steps in order and verify each as the plan says."

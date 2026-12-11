"""Hermes wiring for plan-phases.

The plugin owns three of agy's four mechanisms and borrows the fourth from the
community plan-mode plugin:

* forced handback with a status report (agy "enter_plan_mode"),
* due review with a hidden "[plan review due]" line,
* an optional same-provider planning/execution model split.

It never re-implements plan-mode's write gate, approval card or progress card.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home
from . import core, xp_runner

logger = logging.getLogger(__name__)

_BUILTIN_PROVIDERS_FALLBACK: dict[str, dict[str, Any]] = {
    "minimax-cn": {"base_url": "https://api.minimaxi.com/anthropic", "prefixes": ("minimax-",)},
    "minimax": {"base_url": "https://api.minimax.io/anthropic", "prefixes": ("minimax-",)},
    "minimax-oauth": {"base_url": "https://api.minimax.io/anthropic", "prefixes": ("minimax-",)},
    "glm-codingplan": {"base_url": "https://open.bigmodel.cn/api/coding/paas/v4", "prefixes": ("glm-",)},
    "glm": {"base_url": "https://open.bigmodel.cn/api/paas/v4", "prefixes": ("glm-",)},
    "zai": {"base_url": "https://api.z.ai/api/paas/v4", "prefixes": ("glm-",)},
}

_MODEL_PREFIX_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("minimax-", "minimax-cn"),
    ("glm-", "glm-codingplan"),
)

_NATIVE_AGY_PROVIDERS = frozenset({"agy-acp", "agy", "antigravity-acp"})


def _strip_model_prefix(model: str) -> tuple[str, str]:
    """Split 'provider/model-name' into (provider, model), else ('', model)."""
    clean = str(model or "").strip()
    if "/" not in clean:
        return "", clean
    prefix, rest = clean.split("/", 1)
    prefix_clean = prefix.strip()
    rest_clean = rest.strip()
    if prefix_clean and rest_clean and " " not in prefix_clean:
        return prefix_clean, rest_clean
    return "", clean


def _is_native_agy_route(provider: str = "", base_url: str = "", model: str = "") -> bool:
    """Return True when the session runs on native Antigravity (agy) Orchestrator."""
    prov = str(provider or "").strip().lower()
    url = str(base_url or "").strip().lower()
    mod = str(model or "").strip().lower()
    if prov in _NATIVE_AGY_PROVIDERS or url.startswith("acp://agy"):
        return True
    if mod.startswith(("gemini-pro-orchestrator", "agy/")):
        return True
    return False


def _safe_rpc_handler(method: str) -> Any:
    """Resolve a live plugin JSON-RPC handler safely without hard dependencies."""
    try:
        from hermes_cli.plugin_rpc import plugin_rpc_handler

        return plugin_rpc_handler(method)
    except Exception:
        return None


def _read_session_route_from_db(session_id: str) -> tuple[str, str, str]:
    """Read (provider, base_url, model) for *session_id* from state.db if present."""
    clean_sid = str(session_id or "").strip()
    if not clean_sid:
        return "", "", ""
    db_path = Path(get_hermes_home()) / "state.db"
    if not db_path.is_file():
        return "", "", ""
    try:
        uri = f"file:{db_path.as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
            row = conn.execute(
                "SELECT COALESCE(billing_provider, ''), COALESCE(billing_base_url, ''), "
                "COALESCE(model, ''), COALESCE(model_config, '') "
                "FROM sessions WHERE id=? OR session_key=? LIMIT 1",
                (clean_sid, clean_sid),
            ).fetchone()
        if not row:
            return "", "", ""
        prov = str(row[0] or "").strip()
        base_url = str(row[1] or "").strip()
        model = str(row[2] or "").strip()
        raw_mc = str(row[3] or "").strip()
        if prov.lower() in {"", "custom"} and raw_mc:
            mc = json.loads(raw_mc)
            if isinstance(mc, dict):
                rt = mc.get("gateway_runtime") if isinstance(mc.get("gateway_runtime"), dict) else {}
                mc_prov = str(rt.get("provider") or mc.get("provider") or "").strip()
                if mc_prov and mc_prov.lower() != "custom":
                    prov = mc_prov
                if not base_url:
                    base_url = str(rt.get("base_url") or mc.get("base_url") or "").strip()
        return prov, base_url, model
    except Exception:
        return "", "", ""

TOOLSET = "plan-phases"

_HANDBACK_SCHEMA = {
    "name": core.HANDOFF_TOOL,
    "description": (
        "Turn plan mode back on and hand back to the planning model. This turn ends "
        "and the next one runs on the planning model in this same conversation, which "
        "sees everything so far. Use it when carrying out the plan needs a design "
        "decision the plan did not make, and whenever a hidden \"[plan review due]\" "
        "message asks you to, with a status report as the reason. A new user message "
        "starts in plan mode on its own. "
        "Call this only while EXECUTING an approved plan: during planning it is "
        "refused, because there is no approved plan to hand back yet."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "done": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Which plan steps are done.",
            },
            "verified": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What verifications ran and what they showed.",
            },
            "remains": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What remains.",
            },
            "reason": {
                "type": "string",
                "description": "Why the handback is needed (one line).",
            },
        },
        "required": ["done", "verified", "remains"],
    },
}

_RESUME_SCHEMA = {
    "name": core.RESUME_TOOL,
    "description": (
        "Leave plan mode and transition to execution (execution model). Editing tools are "
        "refused during a planning turn until this is called."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "plan": {
                "type": "string",
                "description": (
                    "Concise plan: exact files/steps to change, how to verify, and a short "
                    "'Re-plan if:' list (required when handing off from auto-plan)."
                ),
            },
            "note": {"type": "string", "description": "One line on what changed."},
        },
        "required": [],
    },
}


class PlanPhases:
    """The plugin object registered into Hermes."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ state

    def _key(self, session_id: str) -> str:
        digest = hashlib.sha1((session_id or "default").encode("utf-8")).hexdigest()[:16]
        return f"s:{digest}"

    def _load(self, session_id: str) -> dict:
        value = self.ctx.state.get(self._key(session_id), None)
        if isinstance(value, dict):
            state = core.new_state()
            state.update(value)
            return state
        return core.new_state()

    def _save(self, session_id: str, state: dict) -> None:
        self.ctx.state.set(self._key(session_id), state)

    def _config(self, key: str, default: Any) -> Any:
        try:
            value = self.ctx.get_config(key, default)
        except Exception:
            return default
        return default if value is None else value

    def _interval_seconds(self) -> float:
        minutes = self._config("review_interval_minutes", 15)
        try:
            minutes = float(minutes)
        except (TypeError, ValueError):
            minutes = 15.0
        return max(0.0, minutes) * 60.0

    def _planning_refusals(self) -> tuple:
        raw = self._config("planning_refusals", None)
        if isinstance(raw, (list, tuple)) and raw:
            return tuple(str(item) for item in raw)
        return core.DEFAULT_PLANNING_REFUSALS

    def _auto_plan_refusals(self) -> tuple:
        raw = self._config("auto_plan_refusals", None)
        if isinstance(raw, (list, tuple)) and raw:
            return tuple(str(item) for item in raw)
        return core.DEFAULT_AUTO_PLAN_REFUSALS

    def _auto_plan_eligible(self, model: str) -> bool:
        if not bool(self._config("auto_plan", False)):
            return False
        if not bool(self._config("dual_model", False)):
            return False
        p_mod = str(self._config("planning_model", "") or "").strip()
        e_mod = str(self._config("execution_model", "") or "").strip()
        if not p_mod or not e_mod or p_mod.lower() == e_mod.lower():
            return False
        clean_model = str(model or "").strip().lower()
        if clean_model and clean_model not in {p_mod.lower(), e_mod.lower()}:
            return False
        return True

    def _cross_provider_planning_enabled(self) -> bool:
        """Whether cross-provider expert pairing may plan via the ctx.llm side channel."""
        return bool(self._config("cross_provider_planning", True))

    def _plan_feedback_enabled(self) -> bool:
        """Whether the expert's blueprint must be relayed to the user for alignment."""
        return bool(self._config("plan_feedback", True))

    def _xp_write_plan_feedback_audit(self, session_id: str, event: dict[str, Any]) -> None:
        """Audit line for the plan-feedback loop (same redacted format as the expert events)."""
        self._xp_write_audit(session_id, {"event": "plan_feedback", **event})

    @staticmethod
    def _user_text(user_message: Any) -> str:
        """The plain text of a user message across the wire shapes Hermes uses."""
        if isinstance(user_message, str):
            return user_message.strip()
        if isinstance(user_message, dict):
            content = user_message.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return " ".join(
                    item.get("text") for item in content
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                ).strip()
        return ""

    # ------------------------------------------------------------ cross-provider branch

    _XP_PLAN_SYSTEM = (
        "You are the planning model in a two-phase agent pipeline. The execution model "
        "cannot ask questions once planning ends, so make every design, root-cause and "
        "file-edit decision now. Respond ONLY with a JSON object: "
        '{"plan": "<concise executable plan: exact steps/files/verification, '
        "or a direct answer if no file edits are needed\", "
        '"needs_files": <bool>, "confidence": "high"|"medium"|"low"}'
    )

    _XP_PLAN_HANDOFF = (
        "[auto-plan] 跨供应商规划档（{provider}/{model}）已完成规划，本回合交由执行模型 {worker} 继续。"
        "重要：你不是那个规划模型，也不要复述它的身份或自我介绍——你的身份与回答风格始终是你自己。"
        "按下方计划直接执行，编辑工具已解锁；完成或受阻时按常规交付/汇报，"
        "不要再次调用 {resume_tool}。计划：\n{plan}"
    )

    # Bounded defaults for the spawned one-shot expert process. The expert is a FULL
    # agent (own tools, own turn loop) — generous by design; knobs stay in config.
    _XP_DEFAULTS = {
        "timeout": 600,          # cross_provider_expert_timeout
        "toolsets": "web,search,file,terminal,skills,session_search,vision",
        "max_output_chars": 60000,
    }

    def _xp_spawn_expert(
        self, provider: str, model: str, prompt: str, *, mode: str = "planning",
    ) -> str:
        """Blocking compatibility wrapper around ``xp_runner.run_streaming_expert_subprocess``."""
        toolsets = str(self._config("cross_provider_expert_toolsets", self._XP_DEFAULTS["toolsets"]) or "").strip()
        timeout = int(self._config("cross_provider_expert_timeout", self._XP_DEFAULTS["timeout"]) or 600)
        max_chars = int(self._config("cross_provider_expert_max_output_chars", self._XP_DEFAULTS["max_output_chars"]) or 60000)
        res = xp_runner.run_streaming_expert_subprocess(
            provider,
            model,
            prompt,
            mode=mode,
            timeout=timeout,
            toolsets=toolsets,
            max_output_chars=max_chars,
            owner_home=xp_runner.owner_home_of(self.ctx),
        )
        if not res["ok"]:
            raise RuntimeError(res["error"] or "专家子进程失败")
        return res["text"]

    def _xp_run_expert(
        self, provider: str, model: str, prompt: str, *, mode: str = "planning",
        job_id: str = "", on_progress: Any = None,
    ) -> dict[str, Any]:
        """Dispatch to custom test stub ``_xp_spawn_expert`` if overridden, else streaming Popen."""
        if "_xp_spawn_expert" in self.__dict__:
            started = time.monotonic()
            text = self._xp_spawn_expert(provider, model, prompt, mode=mode)
            return {
                "ok": True,
                "text": str(text or ""),
                "error": "",
                "exit_code": 0,
                "elapsed_s": round(time.monotonic() - started, 2),
                "tools_n": 0,
                "tools": [],
            }
        toolsets = str(self._config("cross_provider_expert_toolsets", self._XP_DEFAULTS["toolsets"]) or "").strip()
        timeout = int(self._config("cross_provider_expert_timeout", self._XP_DEFAULTS["timeout"]) or 600)
        max_chars = int(self._config("cross_provider_expert_max_output_chars", self._XP_DEFAULTS["max_output_chars"]) or 60000)
        return xp_runner.run_streaming_expert_subprocess(
            provider,
            model,
            prompt,
            mode=mode,
            job_id=job_id,
            timeout=timeout,
            toolsets=toolsets,
            max_output_chars=max_chars,
            owner_home=xp_runner.owner_home_of(self.ctx),
            on_progress=on_progress,
        )

    @staticmethod
    def _xp_read_prompt_arg(prompt_file: Path) -> str:
        """Read the prompt from the file: avoids shell re-parsing of quotes."""
        try:
            return prompt_file.read_text(encoding="utf-8")
        except Exception:
            return "请诊断当前请求。"

    _XP_PLANNING_PROMPT = (
        "你是跨供应商双模型流水线中的【规划专家】（只读模式，禁止修改或写入任何工作区文件）。"
        "客户的需求与近期上下文在下方。请先只读调研（读文件、搜索、查看日志等）弄清事实，然后用清晰的 Markdown 输出蓝图：\n"
        "1) **对需求的理解与目标效果**\n"
        "2) **执行蓝图**（精确到文件路径、改造步骤与验证命令）\n"
        "3) **待确认点/风险**（若无则略过）\n"
        "不要输出 JSON，不要寒暄。\n\n"
        "=== 客户需求与上下文 ===\n{dossier}"
    )

    _XP_REVIEW_PROMPT = (
        "你是跨供应商双模型流水线中的【终审专家】（只读核验，禁止修改工作区文件）。"
        "执行模型已按计划完成交付，交付物路径与执行报告在下方。请实际打开关键交付物并按需运行只读校验命令核实。\n"
        "**第一行必须且只能输出以下两个标记之一**（顶格输出）：\n"
        "- `【终审通过】`（紧接着给出给用户的完整最终交付总结与验证结果）\n"
        "- `【终审返工】`（紧接着明确列出未通过项、涉及文件与具体返工要求）\n\n"
        "=== 原始需求 ===\n{goal}\n\n=== 计划 ===\n{plan}\n\n=== 执行报告 ===\n{report}\n\n"
        "=== 交付物路径 ===\n{deliverables}"
    )

    _XP_PLAN_LIMITS = {"timeout": 90.0, "max_tokens": 8192}

    def _xp_plan_dossier(self, session_id: str, user_message: Any, *, prev_plan: str = "") -> str:
        """Bounded planning dossier: latest user message, previous blueprint on revision, and digest."""
        sections: list[str] = []
        latest = self._user_text(user_message)
        sections.append(f"用户最新消息：\n{latest[:6000] or '（无文本）'}")
        if prev_plan:
            sections.append(f"上一版待修订蓝图（供对照用户意见修改）：\n{prev_plan[:12000]}")
        try:
            import sqlite3
            from pathlib import Path as _P

            db_path = xp_runner.owner_home_of(self.ctx) / "state.db"
            if session_id and db_path.is_file():
                uri = f"file:{db_path.as_posix()}?mode=ro"
                with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
                    rows = conn.execute(
                        'SELECT role, substr(COALESCE(content, \'\'), 1, 400) FROM messages '
                        'WHERE session_id=? ORDER BY id DESC LIMIT 18',
                        (session_id,),
                    ).fetchall()
                digest = [f'- {role}: {text}' for role, text in reversed(rows) if str(text).strip()]
                if digest:
                    sections.append('近期会话摘要（旧→新）：\n' + '\n'.join(digest[-14:]))
        except Exception:
            pass
        return '\n\n'.join(sections)[:30000]

    def _xp_call_planning_model(self, provider: str, model: str, dossier: str) -> dict[str, Any]:
        """Bounded read-only planning fallback via ctx.llm (cross-provider safe)."""
        llm = getattr(self.ctx, 'llm', None)
        if llm is None:
            raise RuntimeError('ctx.llm 不可用')
        from agent.plugin_llm import PluginLlmTextInput

        res = llm.complete_structured(
            instructions=(
                '阅读用户最新消息与近况摘要，产出一份可直接执行的简洁计划 JSON。'
                '若无需改文件，plan 字段直接给最终回答。'
            ),
            input=[PluginLlmTextInput(text=dossier)],
            json_mode=True,
            json_schema={
                'type': 'object',
                'additionalProperties': False,
                'required': ['plan'],
                'properties': {
                    'plan': {'type': 'string'},
                    'needs_files': {'type': 'boolean'},
                    'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
                },
            },
            schema_name='cross_provider_plan',
            system_prompt=self._XP_PLAN_SYSTEM,
            provider=provider.strip() or None,
            model=model.strip(),
            max_tokens=self._XP_PLAN_LIMITS['max_tokens'],
            timeout=self._XP_PLAN_LIMITS['timeout'],
            purpose='plan_phases_cross_provider',
        )
        parsed = res.parsed if isinstance(res.parsed, dict) else {}
        plan_text = str(parsed.get('plan') or res.text or '').strip()
        if not plan_text:
            raise ValueError('规划模型返回空计划')
        return {
            'plan': plan_text[:60000],
            'confidence': str(parsed.get('confidence') or 'medium'),
            'needs_files': bool(parsed.get('needs_files')),
            'provider': res.provider or provider,
            'model': res.model or model,
        }

    @staticmethod
    def _store_card_body(state: dict, plan_id: str, body: str) -> None:
        bodies = dict(state.get('card_bodies') or {})
        bodies[str(plan_id)] = str(body or '')[:60000]
        if len(bodies) > 8:
            for stale_key in list(bodies.keys())[:-8]:
                del bodies[stale_key]
        state['card_bodies'] = bodies

    def _emit_stream(self, session_id: str, payload: dict[str, Any]) -> None:
        emitter = getattr(self.ctx, 'emit_to_session', None)
        if session_id and callable(emitter):
            try:
                emitter(session_id, 'stream', {'session_id': session_id, **payload})
            except Exception:
                pass

    def _post_phase_card(self, session_id: str, card: dict[str, Any], owner_home: Path | None = None) -> bool:
        poster = getattr(self.ctx, 'post_card', None)
        if not callable(poster) or not session_id:
            return False
        home = owner_home or xp_runner.owner_home_of(self.ctx)
        skey = xp_runner.resolve_session_key(session_id, home)
        if not skey:
            return False
        try:
            with xp_runner._home_scope(home):
                res = poster(card, session_key=skey)
            return bool(isinstance(res, dict) and res.get('ok'))
        except Exception:
            logger.debug('plan-phases: post_card skipped/failed', exc_info=True)
            return False

    def _post_handoff_divider(
        self, session_id: str, from_role: str, from_model: str,
        to_role: str, to_model: str, reason: str = '',
    ) -> None:
        if not session_id or not callable(getattr(self.ctx, 'post_card', None)):
            return
        home = xp_runner.owner_home_of(self.ctx)
        card = xp_runner.build_phase_card(
            'handoff', from_role=from_role, from_model=from_model,
            to_role=to_role, to_model=to_model, reason=reason,
        )

        def _bg() -> None:
            self._post_phase_card(session_id, card, owner_home=home)

        t = threading.Thread(target=_bg, daemon=True, name=f'plan-phases-handoff-{session_id[:8]}')
        t.start()

    def _queue_session_wake(self, session_id: str, content: str, owner_home: Path | None = None) -> bool:
        inject = getattr(self.ctx, 'inject_message', None)
        if not callable(inject) or not session_id:
            return False
        home = owner_home or xp_runner.owner_home_of(self.ctx)
        skey = xp_runner.resolve_session_key(session_id, home)
        try:
            with xp_runner._home_scope(home):
                return bool(inject(content, session_key=skey) if skey else inject(content))
        except Exception:
            logger.warning('plan-phases: background inject_message failed', exc_info=True)
            return False

    def _cross_provider_plan_turn(
        self, session_id: str, state: dict, pair: dict[str, Any],
        user_message: Any, worker_model: str, turn_id: str = '',
    ) -> dict[str, Any]:
        """Launch async streaming expert planning (<50ms non-blocking hook return)."""
        prev_plan = str(state.get('active_plan') or '') if state.get('pending_plan_feedback') else ''
        feedback_count = int(state.get('plan_feedback_count') or 0) if state.get('pending_plan_feedback') else 0
        pending_fb = bool(state.get('pending_plan_feedback'))
        dossier = self._xp_plan_dossier(session_id, user_message, prev_plan=prev_plan)

        core.on_auto_plan_start(state)
        if pending_fb:
            state['pending_plan_feedback'] = True
            state['plan_feedback_origin'] = 'cross_provider_branch'
            state['plan_feedback_count'] = feedback_count
        state['ended_turn_id'] = turn_id
        job_id = uuid.uuid4().hex[:10]
        prov = str(pair.get('provider') or '')
        plan_mod = str(pair.get('planning_model') or '')
        exec_mod = str(worker_model or pair.get('execution_model') or '')
        state['cross_provider_plan'] = {
            'provider': prov, 'model': plan_mod, 'confidence': 'medium',
            'needs_files': True, 'channel': 'async_stream',
        }
        state['xp_job'] = {
            'id': job_id, 'mode': 'planning', 'provider': prov,
            'model': plan_mod, 'worker_model': exec_mod,
            'started_at': time.time(), 'status': 'running',
        }
        self._save(session_id, state)
        self._emit_stream(session_id, {
            'job_id': job_id, 'kind': 'planning', 'role': 'planning',
            'model': plan_mod, 'provider': prov, 'status': 'running',
            'text': '', 'tools': [], 'tools_n': 0, 'elapsed_s': 0.0,
        })
        self._emit_state(session_id, worker_model=exec_mod)

        owner_home = xp_runner.owner_home_of(self.ctx)
        prompt = self._XP_PLANNING_PROMPT.format(dossier=dossier)
        plan_feedback_on = self._plan_feedback_enabled()

        xp_runner.start_async_planning_job(
            self,
            session_id,
            job_id=job_id,
            provider=prov,
            plan_mod=plan_mod,
            exec_mod=exec_mod,
            prompt=prompt,
            dossier=dossier,
            owner_home=owner_home,
            feedback_on=plan_feedback_on,
        )
        return {'context': core.XP_WAITING_PROTOCOL.format(provider=prov, model=plan_mod)}

    def wait_xp_job(self, session_id: str, timeout: float = 5.0) -> bool:
        """Join any active background cross-provider job for *session_id* (tests/diagnostics)."""
        return xp_runner.wait_for_session_job(self._key(session_id), timeout=timeout)

    def _xp_write_audit(self, session_id: str, event: dict[str, Any]) -> None:
        """Append a redacted audit line to $HERMES_HOME/logs/plan-phases.jsonl (best effort)."""
        try:
            event = {**event, 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'session_id': session_id}
            log_path = xp_runner.owner_home_of(self.ctx) / 'logs' / 'plan-phases.jsonl'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(event, ensure_ascii=False, default=str) + '\n')
        except Exception:
            pass

    def _xp_pair_active(self, session_id: str) -> bool:
        """Whether THIS session currently runs a cross_provider_branch expert pair."""
        state = self._load(session_id)
        return bool(state.get('cross_provider_plan'))

    def _xp_start_final_review(self, session_id: str, state: dict, report: dict, turn_id: str = '') -> str:
        """Start fail-closed async cross-provider final review; return job_id."""
        xp = state.get('cross_provider_plan') or {}
        provider = str(xp.get('provider') or '')
        model = str(xp.get('model') or '')
        job_id = uuid.uuid4().hex[:10]
        exec_mod = str((state.get('xp_job') or {}).get('worker_model') or self._default_worker_model_for_ui(session_id, state))

        state['phase'] = core.PHASE_PLANNING
        state['auto_plan_turn'] = True
        state['final_review_turn'] = True
        state['final_review_count'] = int(state.get('final_review_count') or 0) + 1
        state['ended_turn_id'] = turn_id
        state['final_review_blocked'] = False
        state['final_review_blocked_reason'] = ''
        state['pending_planning_turn'] = False
        state['xp_job'] = {
            'id': job_id, 'mode': 'review', 'provider': provider,
            'model': model, 'worker_model': exec_mod,
            'started_at': time.time(), 'status': 'running',
        }
        self._save(session_id, state)
        self._emit_stream(session_id, {
            'job_id': job_id, 'kind': 'review', 'role': 'review',
            'model': model, 'provider': provider, 'status': 'running',
            'text': '', 'tools': [], 'tools_n': 0, 'elapsed_s': 0.0,
        })
        self._emit_state(session_id, worker_model=exec_mod)
        self._post_handoff_divider(
            session_id, 'execution', exec_mod or '执行模型',
            'review', model or '终审专家', '交付物已提交，等待终审',
        )

        goal = next((str(row) for row in (report.get('done') or []) if row), '')
        deliverables = '\n'.join(str(p) for p in (state.get('deliverable_files') or []))
        report_lines = []
        if isinstance(report, dict):
            norm = core.normalize_report(report)
            report_lines = [f'- {k}: {v}' for k, v in norm.items()]
        prompt = self._XP_REVIEW_PROMPT.format(
            goal=goal[:2000] or '（见计划）',
            plan=str(state.get('active_plan') or '')[:12000],
            report='\n'.join(report_lines) or str(report)[:2000],
            deliverables=deliverables or '（未登记交付物）',
        )
        xp_runner.start_async_review_job(
            self,
            session_id,
            job_id=job_id,
            provider=provider,
            model=model,
            exec_mod=exec_mod,
            prompt=prompt,
            owner_home=xp_runner.owner_home_of(self.ctx),
        )
        return job_id

    def _expert_consult_config(self, session_id: str) -> dict[str, Any] | None:
        """Fetch resolved expert-consult configuration for *session_id*, if loaded."""
        handler = _safe_rpc_handler("plugin.expert-consult.config")
        if not callable(handler):
            return None
        try:
            res = handler({"action": "get", "session_id": session_id}, session_id=session_id)
        except Exception:
            return None
        if isinstance(res, dict) and isinstance(res.get("config"), dict):
            return res["config"]
        return None

    @staticmethod
    def _env_base_url_for_provider(canon: str) -> str:
        """Read clean base_url override from process env or $HERMES_HOME/.env for a built-in provider."""
        clean_canon = str(canon or "").strip().lower()
        if not clean_canon:
            return ""
        env_var = ""
        try:
            from hermes_cli.providers import HERMES_OVERLAYS

            overlay = HERMES_OVERLAYS.get(clean_canon)
            if overlay is not None:
                env_var = str(getattr(overlay, "base_url_env_var", None) or "").strip()
        except Exception:
            env_var = ""
        if not env_var:
            env_var = f"{clean_canon.upper().replace('-', '_')}_BASE_URL"
        raw = str(os.environ.get(env_var) or "")
        if not raw.strip():
            try:
                from hermes_cli.config import load_env

                raw = str((load_env() or {}).get(env_var) or "")
            except Exception:
                raw = ""
        cleaned = raw.strip().strip('"').strip("'").strip().rstrip("/")
        if cleaned.startswith(("http://", "https://")):
            return cleaned
        return ""

    @classmethod
    def _builtin_provider_info(cls, provider: str) -> dict[str, Any] | None:
        """Return {'name', 'base_url'} for a built-in provider profile, honoring *_BASE_URL env overrides."""
        clean = str(provider or "").strip()
        if not clean:
            return None
        low = clean.lower()
        canonical_name = low
        base = ""
        matched = False
        try:
            from providers import get_provider_profile

            profile = get_provider_profile(clean)
            if profile is not None:
                matched = True
                canonical_name = str(getattr(profile, "name", None) or clean).strip().lower()
                base = str(getattr(profile, "base_url", None) or "").rstrip("/")
        except Exception:
            pass
        if not matched and low in _BUILTIN_PROVIDERS_FALLBACK:
            matched = True
            canonical_name = low
        if not matched:
            return None
        if not base:
            meta = _BUILTIN_PROVIDERS_FALLBACK.get(canonical_name) or _BUILTIN_PROVIDERS_FALLBACK.get(low)
            if meta:
                base = str(meta.get("base_url") or "").rstrip("/")
        env_base = cls._env_base_url_for_provider(canonical_name)
        if env_base:
            base = env_base
        return {"name": canonical_name, "base_url": base}

    @classmethod
    def _is_builtin_provider(cls, provider: str) -> bool:
        """Whether *provider* resolves to a built-in Hermes provider profile."""
        return cls._builtin_provider_info(provider) is not None

    def _canonical_provider(self, provider: str) -> str:
        """Canonical lowercase provider identifier resolving built-in aliases."""
        clean = str(provider or "").strip()
        if not clean:
            return ""
        info = self._builtin_provider_info(clean)
        if info and info.get("name"):
            return str(info["name"]).strip().lower()
        return clean.lower()

    @staticmethod
    def _provider_model_known(provider: str, wanted: str) -> bool:
        """Check built-in fallback prefixes/catalog when config.yaml omits full model lists."""
        clean_wanted = str(wanted or "").strip().lower()
        low_prov = str(provider or "").strip().lower()
        if not clean_wanted or not low_prov:
            return False
        meta = _BUILTIN_PROVIDERS_FALLBACK.get(low_prov)
        if meta and any(clean_wanted.startswith(pfx) for pfx in meta.get("prefixes") or ()):
            return True
        try:
            from hermes_cli.models_catalog_static import static_models_for_provider

            models = static_models_for_provider(low_prov) or []
            return any(str(m).strip().lower() == clean_wanted for m in models)
        except Exception:
            return False

    def _infer_worker_route(self, session_id: str, model: str) -> tuple[str, str]:
        """Infer (provider, base_url) for the active worker session/model without overwriting config."""
        pref_prov, clean_model = _strip_model_prefix(model)
        w_prov = ""
        w_base = ""
        if session_id:
            db_prov, db_base, db_model = _read_session_route_from_db(session_id)
            if not db_model or not clean_model or db_model.lower() == clean_model.lower():
                w_prov = db_prov
                w_base = db_base
        if w_prov.lower() == "custom":
            w_prov = ""
        if not w_prov and pref_prov:
            w_prov = pref_prov
        if not w_prov or not w_base:
            try:
                from hermes_cli.config import load_config

                cfg = load_config() or {}
            except Exception:
                cfg = {}
            model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
            cfg_model = str(model_cfg.get("default") or model_cfg.get("model") or "").strip()
            cfg_prov = str(model_cfg.get("provider") or "").strip()
            cfg_base = str(model_cfg.get("base_url") or "").strip()
            if not w_prov and cfg_prov and clean_model and cfg_model.lower() == clean_model.lower():
                w_prov = cfg_prov
                if not w_base:
                    w_base = cfg_base
            providers = cfg.get("providers") or {}
            if w_prov and not w_base and isinstance(providers.get(w_prov), dict):
                w_base = str(providers[w_prov].get("base_url") or "").strip()
            if not w_prov and clean_model and isinstance(providers, dict):
                matches: list[str] = []
                for pname, pentry in providers.items():
                    if not isinstance(pentry, dict):
                        continue
                    pmodels = pentry.get("models")
                    if (isinstance(pmodels, dict) and clean_model in pmodels) or (
                        isinstance(pmodels, (list, tuple)) and clean_model in [str(m) for m in pmodels]
                    ):
                        matches.append(str(pname))
                if len(matches) == 1:
                    w_prov = matches[0]
                    if not w_base and isinstance(providers.get(w_prov), dict):
                        w_base = str(providers[w_prov].get("base_url") or "").strip()
        if not w_prov and clean_model:
            low_model = clean_model.lower()
            for prefix, provider_name in _MODEL_PREFIX_PROVIDERS:
                if low_model.startswith(prefix):
                    w_prov = provider_name
                    break
        return w_prov, w_base

    def _providers_compatible(self, exp_prov: str, w_prov: str, w_base_url: str = "") -> bool:
        """Whether expert and worker share a compatible provider or verified endpoint."""
        exp_canon = self._canonical_provider(exp_prov)
        w_canon = self._canonical_provider(w_prov)
        if not exp_canon:
            return False
        if w_canon and w_canon != "custom":
            return exp_canon == w_canon
        if w_base_url:
            cand = self._provider_entry(exp_prov) or self._builtin_provider_info(exp_prov)
            if cand and self._serves_endpoint(cand, w_base_url):
                return True
        return False

    def _resolve_auto_plan_pair_detail(self, session_id: str, model: str) -> dict[str, Any]:
        """Resolve dynamic or static dual-model pairing plus human-readable status reason."""
        if not bool(self._config("auto_plan", False)):
            return {
                "planning_model": "",
                "execution_model": "",
                "provider": "",
                "source": "none",
                "reason": "已关闭自动 Plan",
            }
        _pref, clean_model = _strip_model_prefix(model)
        db_prov, db_base, db_model = _read_session_route_from_db(session_id) if session_id else ("", "", "")
        if _is_native_agy_route(db_prov or _pref, db_base, db_model or clean_model):
            return {
                "planning_model": "",
                "execution_model": "",
                "provider": "agy-acp",
                "source": "native_agy",
                "reason": "",
            }
        exp_reason = ""
        exp_cfg = self._expert_consult_config(session_id)
        if isinstance(exp_cfg, dict):
            exp_backend = str(exp_cfg.get("backend") or "").strip()
            exp_prov = str(exp_cfg.get("provider") or "").strip()
            exp_model = str(exp_cfg.get("model") or "").strip()
            if not exp_model or exp_backend == "none":
                exp_reason = "未配置专家模型"
            elif exp_backend != "plugin_llm" or not exp_prov:
                exp_reason = "跨供应商专家（仅用于会诊）"
            elif not clean_model:
                exp_reason = "等待选择主模型"
            elif exp_model.lower() == clean_model.lower():
                exp_reason = "专家与主模型相同"
            else:
                w_prov, w_base = self._infer_worker_route(session_id, clean_model)
                if self._providers_compatible(exp_prov, w_prov, w_base):
                    return {
                        "planning_model": exp_model,
                        "execution_model": clean_model,
                        "provider": exp_prov,
                        "source": "dynamic_expert",
                        "reason": "",
                    }
                # Cross-provider HTTP expert: keep the main request on the worker and
                # run the planning phase as a bounded side-call via ctx.llm
                # (route stays on the worker; only planning_model/provider name the
                # remote expert). The branch executor lives in _cross_provider_plan.
                if self._cross_provider_planning_enabled():
                    return {
                        "planning_model": exp_model,
                        "execution_model": clean_model,
                        "provider": exp_prov,
                        "source": "cross_provider_branch",
                        "reason": "",
                    }
                exp_reason = "跨供应商专家（仅用于会诊）"
        if self._auto_plan_eligible(model):
            p_mod = str(self._config("planning_model", "") or "").strip()
            e_mod = str(self._config("execution_model", "") or "").strip()
            prov = str(self._config("dual_model_provider", "") or "").strip()
            return {
                "planning_model": p_mod,
                "execution_model": e_mod,
                "provider": prov,
                "source": "static_config",
                "reason": "",
            }
        return {
            "planning_model": "",
            "execution_model": "",
            "provider": "",
            "source": "none",
            "reason": exp_reason or "未匹配同供应商双模型",
        }

    def _resolve_auto_plan_pair(self, session_id: str, model: str) -> tuple[str, str, str]:
        """Resolve (planning_model, execution_model, provider) for auto_plan, else ('', '', '')."""
        detail = self._resolve_auto_plan_pair_detail(session_id, model)
        return detail["planning_model"], detail["execution_model"], detail["provider"]

    def _default_worker_model_for_ui(self, session_id: str, state: dict, explicit_model: str = "") -> str:
        """Resolve the owning session's worker model BEFORE falling back to global UI atoms."""
        _pref, clean_explicit = _strip_model_prefix(explicit_model)
        if session_id:
            _prov, _base, db_model = _read_session_route_from_db(session_id)
            _db_pref, clean_db = _strip_model_prefix(db_model)
            if clean_db:
                return clean_db
            sess_exec = str(state.get("session_execution_model") or "").strip()
            if sess_exec:
                return sess_exec
        if clean_explicit:
            return clean_explicit
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
            mcfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
            _c_pref, clean_cfg = _strip_model_prefix(str(mcfg.get("default") or mcfg.get("model") or ""))
            return clean_cfg
        except Exception:
            return ""

    def _build_status_snapshot(self, session_id: str = "", worker_model: str = "") -> dict[str, Any]:
        """Build a UI-friendly status snapshot describing Plan engine, toggle, pairing, and phase."""
        state = self._load(session_id) if session_id else core.new_state()
        db_prov, db_base, db_model = _read_session_route_from_db(session_id) if session_id else ("", "", "")
        exp_pref_prov, _ = _strip_model_prefix(worker_model)
        resolved_worker = self._default_worker_model_for_ui(session_id, state, worker_model)
        route_prov = db_prov or (exp_pref_prov if not db_model else "")
        route_base = db_base if db_model or db_base else ""

        if _is_native_agy_route(route_prov, route_base, resolved_worker):
            return {
                "engine": "native_agy",
                "auto_plan": bool(self._config("auto_plan", False)),
                "phase": core.PHASE_IDLE,
                "auto_plan_turn": False,
                "handback_pending": False,
                "handback_reason": "",
                "pair_ready": True,
                "planning_model": resolved_worker,
                "execution_model": resolved_worker,
                "active_model": resolved_worker,
                "provider": "agy-acp",
                "pair_source": "native_agy",
                "unready_reason": "",
                "active_plan": "",
                "active_plan_preview": "",
                "report": None,
                "session_id": str(session_id or ""),
            }

        pair = self._resolve_auto_plan_pair_detail(session_id, resolved_worker)
        sess_plan = str(state.get("session_planning_model") or "").strip()
        sess_exec = str(state.get("session_execution_model") or "").strip()
        sess_prov = str(state.get("session_dual_provider") or "").strip()
        planning_model = pair["planning_model"] or sess_plan
        execution_model = pair["execution_model"] or sess_exec or resolved_worker
        provider = pair["provider"] or sess_prov
        pair_source = pair["source"] if pair["planning_model"] else ("dynamic_expert" if sess_plan else "none")
        phase = str(state.get("phase") or core.PHASE_IDLE)
        active_model = planning_model if phase == core.PHASE_PLANNING and planning_model else (execution_model or resolved_worker)
        active_plan_raw = str(state.get("active_plan") or "").strip()
        rep = state.get("report")
        xp_job = state.get("xp_job") if isinstance(state.get("xp_job"), dict) else None
        if xp_job and xp_job.get("status") == "running" and xp_job.get("mode") == "review":
            speaker_role = "review"
            speaker_model = str(xp_job.get("model") or planning_model)
        elif state.get("final_review_turn") or state.get("final_review_blocked"):
            speaker_role = "review"
            speaker_model = planning_model
        elif phase == core.PHASE_EXECUTION:
            speaker_role = "execution"
            speaker_model = execution_model or resolved_worker
        else:
            speaker_role = "planning"
            speaker_model = planning_model or resolved_worker
        return {
            "engine": "plan_phases",
            "auto_plan": bool(self._config("auto_plan", False)),
            "final_review": True,
            "final_review_locked": True,
            "plan_feedback": self._plan_feedback_enabled(),
            "plan_feedback_pending": bool(state.get("pending_plan_feedback")),
            "plan_feedback_count": int(state.get("plan_feedback_count") or 0),
            "final_review_turn": bool(state.get("final_review_turn")),
            "final_review_count": int(state.get("final_review_count") or 0),
            "final_review_blocked": bool(state.get("final_review_blocked")),
            "final_review_blocked_reason": str(state.get("final_review_blocked_reason") or ""),
            "deliverable_count": len(state.get("deliverable_files") or []),
            "phase": phase,
            "auto_plan_turn": bool(state.get("auto_plan_turn")),
            "handback_pending": bool(state.get("handback_pending")),
            "handback_reason": str(state.get("handback_reason") or ""),
            "pair_ready": bool(pair["planning_model"] and pair["execution_model"]),
            "planning_model": planning_model,
            "execution_model": execution_model,
            "active_model": active_model,
            "speaker_role": speaker_role,
            "speaker_model": speaker_model,
            "provider": provider,
            "pair_source": pair_source,
            "unready_reason": pair["reason"],
            "active_plan": active_plan_raw[:60000],
            "active_plan_preview": active_plan_raw[:240],
            "xp_job": xp_job,
            "report": dict(rep) if isinstance(rep, dict) else None,
            "session_id": str(session_id or ""),
        }

    def _emit_state(self, session_id: str = "", worker_model: str = "") -> None:
        """Best-effort live state push to Desktop subscribers (never raises)."""
        try:
            snapshot = self._build_status_snapshot(session_id, worker_model=worker_model)
            emitter = getattr(self.ctx, "emit_to_session", None)
            if session_id and callable(emitter):
                try:
                    if emitter(session_id, "state", snapshot):
                        return
                except Exception:
                    pass
            if "tui_gateway.server" in sys.modules:
                from hermes_cli.plugin_events import broadcast_plugin_event

                broadcast_plugin_event("plan-phases", "state", snapshot)
        except Exception:
            pass

    def _pick_effective_session_id(self, session_id: str = "", runtime_session_id: str = "") -> str:
        """Pick whichever stored/runtime session id holds live phase state."""
        sid = str(session_id or "").strip()
        rt_sid = str(runtime_session_id or "").strip()
        if sid and rt_sid and sid != rt_sid:
            st_a = self._load(sid)
            st_b = self._load(rt_sid)
            if st_a.get("phase") == core.PHASE_IDLE and st_b.get("phase") != core.PHASE_IDLE:
                return rt_sid
        return sid or rt_sid

    def rpc_state(self, params: Any = None, *, session_id: str | None = None, **_: Any) -> dict[str, Any]:
        """Return live Plan status snapshot for Desktop status pill hydration."""
        p = params if isinstance(params, dict) else {}
        sid = self._pick_effective_session_id(
            str(p.get("session_id") or session_id or ""),
            str(p.get("runtime_session_id") or ""),
        )
        w_model = str(p.get("worker_model") or "").strip()
        return {"ok": True, **self._build_status_snapshot(sid, worker_model=w_model)}

    def rpc_toggle(self, params: Any = None, *, session_id: str | None = None, **_: Any) -> dict[str, Any]:
        """Persist auto_plan boolean in config.yaml and broadcast updated live state."""
        p = params if isinstance(params, dict) else {}
        if str(p.get("setting") or "") == "final_review":
            # Final review is a locked-on stage: the execution model delivers
            # through the paired planning model's audit, never around it.
            sid = self._pick_effective_session_id(
                str(p.get("session_id") or session_id or ""),
                str(p.get("runtime_session_id") or ""),
            )
            snapshot = self._build_status_snapshot(sid, worker_model=str(p.get("worker_model") or ""))
            return {"ok": False, "error": "终审为强制环节，不可关闭", **snapshot}
        key = "plan_feedback" if str(p.get("setting") or "") == "plan_feedback" else "auto_plan"
        enabled = bool(p["enabled"]) if "enabled" in p else not bool(self._config(key, key == "plan_feedback"))
        set_cfg = getattr(self.ctx, "set_config", None)
        if callable(set_cfg):
            set_cfg(key, enabled)
        else:
            from hermes_cli.plugins_state import save_plugin_setting

            save_plugin_setting("plan-phases", (key,), enabled)
        sid = self._pick_effective_session_id(
            str(p.get("session_id") or session_id or ""),
            str(p.get("runtime_session_id") or ""),
        )
        w_model = str(p.get("worker_model") or "").strip()
        snapshot = self._build_status_snapshot(sid, worker_model=w_model)
        broadcasted = False
        if "tui_gateway.server" in sys.modules:
            try:
                from hermes_cli.plugin_events import broadcast_plugin_event

                broadcast_plugin_event("plan-phases", "state", snapshot)
                broadcasted = True
            except Exception:
                broadcasted = False
        if not broadcasted:
            emitter = getattr(self.ctx, "emit_to_session", None)
            if sid and callable(emitter):
                try:
                    emitter(sid, "state", snapshot)
                except Exception:
                    pass
        return {"ok": True, **snapshot}

    def rpc_card_body(self, params: Any = None, *, session_id: str | None = None, **_: Any) -> dict[str, Any]:
        """Return the untruncated Markdown body stored for a plan/review transcript card."""
        p = params if isinstance(params, dict) else {}
        sid = self._pick_effective_session_id(
            str(p.get("session_id") or session_id or ""),
            str(p.get("runtime_session_id") or ""),
        )
        plan_id = str(p.get("plan_id") or "").strip()
        state = self._load(sid) if sid else core.new_state()
        bodies = state.get("card_bodies") if isinstance(state.get("card_bodies"), dict) else {}
        body = str(bodies.get(plan_id) or "")
        if not body and plan_id.startswith("plan-"):
            body = str(state.get("active_plan") or "")
        return {"ok": True, "plan_id": plan_id, "body": body}

    def rpc_note_agy_handoff(self, params: Any = None, *, session_id: str | None = None, **_: Any) -> dict[str, Any]:
        """Post a compact native-AGY phase handoff card (Neon <-> Hydrogen) when allowed."""
        p = params if isinstance(params, dict) else {}
        sid = str(p.get("session_id") or session_id or "").strip()
        tool_name = str(p.get("tool") or "").strip()
        plan_mod = str(p.get("planning_model") or "Neon").strip()
        exec_mod = str(p.get("execution_model") or "Hydrogen").strip()
        if not sid or tool_name not in ("exit_plan_mode", "enter_plan_mode"):
            return {"ok": False, "error": "invalid_params"}
        if tool_name == "exit_plan_mode":
            card = xp_runner.build_phase_card(
                "handoff", from_role="planning", from_model=plan_mod,
                to_role="execution", to_model=exec_mod, reason="原生计划已交执行",
            )
        else:
            card = xp_runner.build_phase_card(
                "handoff", from_role="execution", from_model=exec_mod,
                to_role="planning", to_model=plan_mod, reason="执行交回规划复审",
            )
        posted = self._post_phase_card(sid, card)
        return {"ok": posted}

    def pre_llm_call(self, *, session_id: str = "", turn_id: str = "", model: str = "",
                     user_message: Any = None, **kwargs: Any) -> dict | None:
        """Initiate or consume automatic two-phase transitions on user-turn entry."""
        if self._is_excluded_runtime() or not session_id:
            return None
        with self._lock:
            state = self._load(session_id)
            raw_msg_text = self._user_text(user_message)
            wake_kind, _wake_job = core.is_internal_continuation(raw_msg_text)

            # 1) Consume internal background wake sentinels FIRST (strictly at-most-once).
            if wake_kind:
                if wake_kind == "exec" and state.get("xp_execution_ready"):
                    pass
                elif wake_kind == "rework" and state.get("xp_rework_ready"):
                    pass
                elif wake_kind == "relay" and state.get("xp_relay_ready"):
                    pass
                else:
                    return None
            if (wake_kind == "exec" or not user_message) and state.get("xp_execution_ready"):
                xp = state.get("cross_provider_plan") or {}
                state["xp_execution_ready"] = False
                state["pending_execution_turn"] = False
                state["ended_turn_id"] = ""
                state["injected_turn_id"] = ""
                state["phase"] = core.PHASE_EXECUTION
                state["auto_plan_turn"] = True
                self._save(session_id, state)
                self._emit_state(session_id, worker_model=model)
                plan_body = str(state.get("active_plan") or "")
                return {
                    "context": self._XP_PLAN_HANDOFF.format(
                        provider=xp.get("provider") or "",
                        model=xp.get("model") or "",
                        worker=model or "execution_model",
                        resume_tool=core.RESUME_TOOL,
                        plan=plan_body,
                    ) + self._execution_hint()
                }
            if (wake_kind == "rework" or not user_message) and state.get("xp_rework_ready"):
                xp = state.get("cross_provider_plan") or {}
                rev = state.get("cross_provider_final_review") or {}
                state["xp_rework_ready"] = False
                state["ended_turn_id"] = ""
                state["injected_turn_id"] = ""
                state["phase"] = core.PHASE_EXECUTION
                state["auto_plan_turn"] = True
                self._save(session_id, state)
                self._emit_state(session_id, worker_model=model)
                return {
                    "context": core.XP_REWORK_HANDOFF.format(
                        provider=xp.get("provider") or rev.get("provider") or "",
                        model=xp.get("model") or rev.get("model") or "",
                        handoff_tool=core.HANDOFF_TOOL,
                        feedback=str(rev.get("answer") or "请按终审意见修正交付物。"),
                    )
                }
            if (wake_kind == "relay" or not user_message) and state.get("xp_relay_ready"):
                state["xp_relay_ready"] = False
                state["phase"] = core.PHASE_PLANNING
                state["auto_plan_turn"] = True
                state["pending_plan_feedback"] = True
                state["plan_feedback_origin"] = "cross_provider_branch"
                state["plan_feedback_relay_turn"] = str(turn_id or "")
                state["ended_turn_id"] = str(turn_id or "")
                self._save(session_id, state)
                self._emit_state(session_id, worker_model=model)
                return {"context": core.PLAN_FEEDBACK_RELAY_PROTOCOL.format(plan=str(state.get("active_plan") or ""))}

            # 2) Guard against duplicate spawns while an async background job is actively streaming.
            xp_job = state.get("xp_job") if isinstance(state.get("xp_job"), dict) else None
            if xp_job and xp_job.get("status") == "running":
                timeout_budget = int(self._config("cross_provider_expert_timeout", self._XP_DEFAULTS["timeout"]) or 600) + 30
                if (time.time() - float(xp_job.get("started_at") or 0.0)) < timeout_budget:
                    state["ended_turn_id"] = turn_id
                    self._save(session_id, state)
                    return {
                        "context": core.XP_WAITING_PROTOCOL.format(
                            provider=xp_job.get("provider") or "",
                            model=xp_job.get("model") or "专家模型",
                        )
                    }

            if (
                state.get("pending_plan_feedback")
                and state.get("phase") == core.PHASE_PLANNING
                and str(state.get("active_plan") or "").strip()
                and turn_id
                and turn_id != str(state.get("plan_feedback_relay_turn") or "")
                and user_message
            ):
                if core.plan_feedback_is_ack(raw_msg_text):
                    xp = state.get("cross_provider_plan") or {}
                    core.on_resume(state, time.time(), self._interval_seconds(), queue_turn=False)
                    state["auto_plan_turn"] = True
                    self._save(session_id, state)
                    self._emit_state(session_id, worker_model=model)
                    self._xp_write_plan_feedback_audit(session_id, {
                        "status": "ack", "turn_id": turn_id,
                        "reply": str(raw_msg_text)[:120],
                    })
                    self._post_handoff_divider(
                        session_id, "planning", str(xp.get("model") or "规划专家"),
                        "execution", model or "执行模型", "用户确认蓝图，开始执行",
                    )
                    return {
                        "context": (
                            core.PLAN_FEEDBACK_CONTINUATION_LINE
                            + "\n\n专家蓝图正文：\n"
                            + str(state.get("active_plan") or "")
                            + self._execution_hint()
                        )
                    }
                self._xp_write_plan_feedback_audit(session_id, {
                    "status": "revision", "turn_id": turn_id,
                    "reply": str(raw_msg_text)[:120],
                })
            if state.get("pending_planning_turn") and state.get("phase") == core.PHASE_PLANNING:
                state["pending_planning_turn"] = False
                state["ended_turn_id"] = ""
                state["injected_turn_id"] = ""
                self._save(session_id, state)
                self._emit_state(session_id, worker_model=model)
                if state.get("final_review_turn"):
                    last = int(state.get("final_review_count") or 0) >= core.FINAL_REVIEW_MAX
                    protocol = core.FINAL_REVIEW_LAST_PROTOCOL if last else core.FINAL_REVIEW_PROTOCOL
                    return {"context": protocol.format(resume_tool=core.RESUME_TOOL)}
                if state.get("auto_plan_turn"):
                    return {
                        "context": core.AUTO_PLAN_REVIEW_PROTOCOL.format(
                            resume_tool=core.RESUME_TOOL,
                        )
                    }
                return None
            if state.get("pending_execution_turn") and state.get("phase") == core.PHASE_EXECUTION:
                state["pending_execution_turn"] = False
                state["ended_turn_id"] = ""
                state["injected_turn_id"] = ""
                self._save(session_id, state)
                self._emit_state(session_id, worker_model=model)
                return None
            detail = self._resolve_auto_plan_pair_detail(session_id, model)
            if detail.get("source") == "native_agy":
                self._emit_state(session_id, worker_model=model)
                return None
            plan_model = detail["planning_model"]
            exec_model = detail["execution_model"]
            dual_provider = detail["provider"]
            if not plan_model or not exec_model:
                if (
                    state.get("session_planning_model")
                    or state.get("session_execution_model")
                    or state.get("session_dual_provider")
                ):
                    state["session_planning_model"] = ""
                    state["session_execution_model"] = ""
                    state["session_dual_provider"] = ""
                    self._save(session_id, state)
                self._emit_state(session_id, worker_model=model)
                return None
            if detail.get("source") == "cross_provider_branch":
                return self._cross_provider_plan_turn(
                    session_id, state, detail,
                    user_message=user_message,
                    worker_model=model,
                    turn_id=turn_id,
                )
            core.on_auto_plan_start(state)
            static_match = (
                bool(self._config("dual_model", False))
                and plan_model == str(self._config("planning_model", "") or "").strip()
                and exec_model == str(self._config("execution_model", "") or "").strip()
                and dual_provider == str(self._config("dual_model_provider", "") or "").strip()
            )
            if not static_match:
                state["session_planning_model"] = plan_model
                state["session_execution_model"] = exec_model
                state["session_dual_provider"] = dual_provider
            self._save(session_id, state)
            self._emit_state(session_id, worker_model=model)
            return {
                "context": core.AUTO_PLAN_START_PROTOCOL.format(
                    refused=", ".join(self._auto_plan_refusals()),
                    resume_tool=core.RESUME_TOOL,
                    handoff_tool=core.HANDOFF_TOOL,
                )
            }

    # ------------------------------------------------------------------ tools

    def plan_handback(self, args: Any = None, **kwargs: Any) -> str:
        """The agy "enter_plan_mode" equivalent: hand back to the planning model."""
        call_args = args if isinstance(args, dict) else {}
        if not core.report_parts_present(call_args):
            return json.dumps(
                {
                    "error": "plan_handback needs a status report: done, verified and remains.",
                    "required": list(core.REPORT_FIELDS),
                },
                ensure_ascii=False,
            )
        report = core.normalize_report(call_args)
        if not core.report_is_valid(report):
            return json.dumps(
                {
                    "error": "plan_handback needs a status report: done, verified and remains.",
                    "required": list(core.REPORT_FIELDS),
                },
                ensure_ascii=False,
            )
        session_id = str(kwargs.get("session_id") or "")
        turn_id = str(kwargs.get("turn_id") or "")
        state = self._load(session_id)
        if state.get("phase") == core.PHASE_PLANNING:
            return json.dumps(
                {
                    "error": (
                        "Already in planning phase; call plan_resume to hand off to execution, "
                        "or answer the user directly."
                    )
                },
                ensure_ascii=False,
            )
        reason = str(call_args.get("reason") or "").strip()
        final_review = core.wants_final_review(reason)
        if final_review:
            refusal = self._final_review_refusal(state)
            if refusal:
                return json.dumps({"error": refusal}, ensure_ascii=False)
        # Cross-provider final review runs asynchronously without queuing a duplicate worker planning turn.
        if final_review and self._xp_pair_active(session_id):
            with self._lock:
                cur = self._load(session_id)
                job_id = self._xp_start_final_review(session_id, cur, report, turn_id=turn_id)
            return json.dumps(
                {
                    "message": (
                        "Cross-provider expert final review started in the background. "
                        "This turn ends now: reply with one line stating the work submitted "
                        "for final review, and call no further tools."
                    ),
                    "report": report,
                    "planning_turn_queued": False,
                    "async_final_review_started": True,
                    "job_id": job_id,
                },
                ensure_ascii=False,
            )

        core.on_handback(state, report, time.time())
        state["ended_turn_id"] = turn_id
        if final_review:
            state["handback_reason"] = core.FINAL_REVIEW_REASON
            state["final_review_count"] = int(state.get("final_review_count") or 0) + 1
            state["final_review_turn"] = True
        else:
            state["final_review_turn"] = False
            if reason:
                state["handback_reason"] = reason
        self._save(session_id, state)
        self._emit_state(session_id)
        if final_review:
            snap = self._build_status_snapshot(session_id)
            self._post_handoff_divider(
                session_id, "execution", str(snap.get("execution_model") or "执行模型"),
                "review", str(snap.get("planning_model") or "终审模型"), "提交成品终审",
            )

        queued = self._queue_turn(
            core.planning_turn_message(report, state.get("handback_reason") or "")
        )
        if not queued:
            logger.info(
                "plan-phases: could not queue the planning turn; the next user message "
                "opens it instead (session=%s)",
                session_id or "none",
            )
        return json.dumps(
            {
                "message": (
                    "Handed back to the planning model. This turn ends now: reply with one "
                    "line naming what is done, what was verified and what remains, and call "
                    "no further tools. The next turn runs on the planning model and sees "
                    "your status report."
                ),
                "report": report,
                "planning_turn_queued": queued,
            },
            ensure_ascii=False,
        )

    def _final_review_refusal(self, state: dict) -> str:
        """Why a final-review handback is not allowed now (empty when it is)."""
        if not state.get("deliverable_files"):
            return (
                "No deliverable file was written this turn, so there is nothing to review; "
                "deliver to the user directly."
            )
        if int(state.get("final_review_count") or 0) >= core.FINAL_REVIEW_MAX:
            return (
                "Final review already ran twice this turn; deliver to the user directly and "
                "list any remaining risk."
            )
        return ""

    def _execution_hint(self) -> str:
        return core.FINAL_REVIEW_EXECUTION_HINT.format(handoff_tool=core.HANDOFF_TOOL)

    def plan_resume(self, args: Any = None, **kwargs: Any) -> str:
        """The exit tool: leave the planning turn and continue executing."""
        call_args = args if isinstance(args, dict) else {}
        session_id = str(kwargs.get("session_id") or "")
        state = self._load(session_id)
        if state.get("pending_plan_feedback"):
            return json.dumps(
                {
                    "error": (
                        "Blueprint confirmation is pending user reply; end this turn without "
                        "calling tools and wait for the user to confirm or revise."
                    )
                },
                ensure_ascii=False,
            )
        plan_text = str(call_args.get("plan") or "").strip()
        if state.get("auto_plan_turn"):
            core.on_resume(state, time.time(), self._interval_seconds(), plan=plan_text, queue_turn=False)
            self._save(session_id, state)
            self._emit_state(session_id)
            snap = self._build_status_snapshot(session_id)
            self._post_handoff_divider(
                session_id, "planning", str(snap.get("planning_model") or "规划模型"),
                "execution", str(snap.get("execution_model") or "执行模型"), "计划已交执行",
            )
            return json.dumps(
                {
                    "message": core.AUTO_PLAN_EXECUTION_HANDOFF.format(
                        handoff_tool=core.HANDOFF_TOOL,
                    ) + self._execution_hint(),
                    "execution_turn_queued": False,
                    "same_turn_handoff": True,
                    "phase": core.PHASE_EXECUTION,
                },
                ensure_ascii=False,
            )
        core.on_resume(state, time.time(), self._interval_seconds(), plan=plan_text, queue_turn=True)
        self._save(session_id, state)
        self._emit_state(session_id)
        queued = self._queue_turn(core.execution_turn_message(str(state.get("plan_path") or "")))
        if not queued:
            logger.info(
                "plan-phases: could not queue the execution turn; the next user message "
                "starts it instead (session=%s)",
                session_id or "none",
            )
        return json.dumps(
            {
                "message": (
                    "Plan mode is off. Continue the approved plan; editing tools work again. "
                    "Hand back with plan_handback when a decision is needed."
                    + self._execution_hint()
                ),
                "execution_turn_queued": queued,
            },
            ensure_ascii=False,
        )

    def _queue_turn(self, content: str) -> bool:
        """Queue the next turn through the same seam plan-mode uses."""
        inject = getattr(self.ctx, "inject_message", None)
        if not callable(inject):
            return False
        session_key = ""
        try:
            from gateway.session_context import get_session_env

            session_key = str(get_session_env("HERMES_SESSION_KEY", "") or "")
        except Exception:
            session_key = str(os.environ.get("HERMES_SESSION_KEY") or "")
        try:
            if session_key:
                return bool(inject(content, session_key=session_key))
            return bool(inject(content))
        except Exception:
            logger.warning("plan-phases: inject_message failed", exc_info=True)
            return False

    # ------------------------------------------------------------------ hooks

    def pre_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "",
                      turn_id: str = "", **kwargs: Any) -> dict | None:
        """Refuse edits in expert subprocesses, planning turns, and after handbacks."""
        if self._session_source_value() == core.XP_EXPERT_SOURCE:
            if tool_name in core.DELIVERABLE_WRITE_TOOLS:
                return {"action": "block", "message": "Read-only planning/review expert cannot edit workspace files."}
            return None
        if self._is_excluded_runtime():
            return None
        state = self._load(session_id)
        refusal = core.tool_refusal(
            state,
            tool_name,
            turn_id=turn_id,
            planning_refusals=self._planning_refusals(),
            auto_plan_refusals=self._auto_plan_refusals(),
        )
        if not refusal:
            return None
        return {"action": "block", "message": refusal}

    def post_tool_call(self, function_name: str = "", function_args: Any = None, result: Any = None,
                       status: str = "", error_type: str = "", error_message: str = "",
                       session_id: str = "", tool_name: str = "", **kwargs: Any) -> None:
        """Notice plan-mode's approval and count repeated failures.

        The host names the tool argument differently across hook flavours
        (``function_name`` vs ``tool_name``), so accept both: dropping it left
        the failure signature without a tool name.
        """
        effective_name = str(function_name or tool_name or "")
        if self._is_excluded_runtime():
            return
        if function_name == "plan_mode":
            self._on_plan_mode_result(session_id, result)
            return
        failed = status == "error" or bool(error_type)
        if not failed:
            self._note_deliverable(session_id, effective_name, function_args, result)
            return
        state = self._load(session_id)
        if state.get("phase") != core.PHASE_EXECUTION:
            return
        signature = core.failure_signature(effective_name, function_args)
        count = core.note_failure(state, signature)
        self._save(session_id, state)
        if count >= 2:
            self._emit_state(session_id)
        if count == 2:
            logger.info(
                "plan-phases: verification %s failed twice; the execution model must hand back "
                "(session=%s)",
                signature,
                session_id or "none",
            )

    def _note_deliverable(self, session_id: str, tool_name: str, args: Any, result: Any) -> None:
        """Remember product files the execution model wrote, for the final-review gate."""
        if tool_name not in core.DELIVERABLE_WRITE_TOOLS or not isinstance(args, dict):
            return
        path = str(args.get("path") or "").strip()
        if not core.is_deliverable_path(path) or not core.write_succeeded(result):
            return
        state = self._load(session_id)
        if state.get("phase") != core.PHASE_EXECUTION:
            return
        if core.note_deliverable(state, path):
            self._save(session_id, state)

    def pre_api_request(self, conversation_history: Any = None, session_id: str = "", **kwargs: Any) -> None:
        """A user message written into the running turn asks for a review."""
        if self._is_excluded_runtime():
            return
        if not core.steer_seen(conversation_history or ()):
            return
        state = self._load(session_id)
        if state.get("phase") != core.PHASE_EXECUTION:
            return
        if state.get("handback_pending"):
            return
        state["handback_pending"] = True
        state["handback_reason"] = core.STEER_REASON
        self._save(session_id, state)
        self._emit_state(session_id)

    def _on_plan_mode_result(self, session_id: str, result: Any) -> None:
        """Read plan-mode's public result: an approved plan starts execution."""
        payload: Any = result
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                return
        if not isinstance(payload, dict):
            return
        approved = payload.get("approved") is True
        phase = str(payload.get("phase") or "")
        if not approved and phase != core.PHASE_EXECUTION:
            return
        plan_path = str(payload.get("path") or "")
        revision = payload.get("revision")
        if not plan_path:
            state = self._load(session_id)
            plan_path = str(state.get("plan_path") or "")
        state = self._load(session_id)
        core.on_plan_approved(state, plan_path, revision, time.time(), self._interval_seconds())
        self._save(session_id, state)
        self._emit_state(session_id)

    def _is_child(self) -> bool:
        try:
            return bool(self.ctx.in_delegated_child())
        except Exception:
            return False

    def _session_source_value(self) -> str:
        src_fn = getattr(self.ctx, "session_source", None)
        if callable(src_fn):
            try:
                val = str(src_fn() or "").strip()
                if val:
                    return val
            except Exception:
                pass
        return str(os.environ.get("HERMES_SESSION_SOURCE") or "").strip()

    def _is_excluded_runtime(self) -> bool:
        if self._is_child():
            return True
        if self._session_source_value() == core.XP_EXPERT_SOURCE:
            return True
        fork_fn = getattr(self.ctx, "fork_origin", None)
        if callable(fork_fn):
            try:
                if fork_fn():
                    return True
            except Exception:
                pass
        return False

    # -------------------------------------------------------------- middleware

    def before_request(self, request: Any = None, session_id: str = "", turn_id: str = "",
                       api_mode: str = "", provider: str = "", model: str = "",
                       base_url: str = "", **kwargs: Any) -> dict | None:
        """The outbound request: inject the hidden review line and pick the model."""
        if self._is_excluded_runtime() or not isinstance(request, dict):
            return None
        state = self._load(session_id)
        payload = dict(request)

        # A scheduled review that came due asks for a handback just like a steer does.
        if (core.review_due(state, time.time())
                and not state.get("handback_pending")
                and state.get("phase") == core.PHASE_EXECUTION):
            state["handback_pending"] = True
            state["handback_reason"] = core.REVIEW_DUE_REASON
            self._save(session_id, state)
            self._emit_state(session_id, worker_model=model)

        if state.get("handback_pending") and state.get("injected_turn_id") != turn_id:
            injected = self._inject_line(payload, api_mode, core.REVIEW_DUE_LINE.format(tool=core.HANDOFF_TOOL))
            if injected is not None:
                payload = injected
                state["injected_turn_id"] = turn_id
                self._save(session_id, state)

        if (
            state.get("phase") == core.PHASE_EXECUTION
            and not state.get("handback_pending")
            and state.get("deliverable_files")
            and int(state.get("final_review_count") or 0) < core.FINAL_REVIEW_MAX
            and state.get("final_review_hint_turn") != turn_id
        ):
            hinted = self._inject_line(
                payload, api_mode, core.FINAL_REVIEW_HIDDEN_LINE.format(tool=core.HANDOFF_TOOL)
            )
            if hinted is not None:
                payload = hinted
                state["final_review_hint_turn"] = turn_id
                self._save(session_id, state)

        # The blueprint-await window must keep the worker's own model: the
        # relay turn is delivered by the worker in its own voice, and the
        # static dual-model wire swap only applies once execution resumes.
        target = (
            ""
            if state.get("pending_plan_feedback")
            else self._target_model(state, provider, model, base_url)
        )
        if target and payload.get("model") != target:
            payload["model"] = target
        if payload == request:
            return None
        return {"request": payload}

    def _inject_line(self, payload: dict, api_mode: str, line: str) -> dict | None:
        """Append a hidden line to the outbound copy, never to the transcript.

        Supports the ``messages`` shape (chat_completions / anthropic_messages)
        and the ``input`` shape (codex_responses). Other shapes are left alone:
        a malformed request is worse than a missing hint, and the tool-refusal
        text still carries the same instruction to the model.
        """
        return core.inject_hidden_line(payload, line, api_mode)

    def _target_model(self, state: dict, provider: str, current_model: str,
                      current_base_url: str = "") -> str:
        """The model this phase should run on, or "" to leave the request alone.

        The split is wire-level: the outbound request carries a different model
        name while Hermes' own agent state (context window, billing, usage)
        keeps the session's model. Both models must therefore live on the
        session's current provider AND on the same endpoint.
        """
        if state.get("cross_provider_plan") or state.get("xp_job"):
            return ""
        session_plan = str(state.get("session_planning_model") or "").strip()
        session_exec = str(state.get("session_execution_model") or "").strip()
        session_prov = str(state.get("session_dual_provider") or "").strip()
        has_session_pair = bool(session_plan and session_exec)
        if not has_session_pair and not self._config("dual_model", False):
            return ""
        phase = str(state.get("phase") or "")
        if phase == core.PHASE_PLANNING:
            wanted = session_plan if has_session_pair else str(self._config("planning_model", "") or "")
        elif phase == core.PHASE_EXECUTION:
            wanted = session_exec if has_session_pair else str(self._config("execution_model", "") or "")
        else:
            return ""
        if not wanted or wanted == current_model:
            return ""
        expected_provider = session_prov if has_session_pair else str(self._config("dual_model_provider", "") or "").strip()
        canon_prov = self._canonical_provider(provider)
        canon_expected = self._canonical_provider(expected_provider)
        if (
            canon_prov
            and canon_expected
            and canon_prov != "custom"
            and not str(provider or "").startswith("custom:")
            and canon_prov != canon_expected
        ):
            logger.info(
                "plan-phases: live provider %s differs from expected dual_provider %s; keeping the session model",
                provider,
                expected_provider,
            )
            return ""
        entry = self._provider_entry(provider)
        matched_by = "provider"
        if entry is None:
            # The live provider label can be a synthetic one (a session started with
            # an explicit --model reports provider=custom), so fall back to the
            # endpoint: the configured provider that serves this base_url.
            entry = self._provider_entry_for_base_url(current_base_url)
            matched_by = "base_url"
        if entry is None:
            # Neither the label nor the endpoint matched: a gateway/proxy in front
            # of the provider rewrites the live base_url. Fall back to the provider
            # config by name so the model list is still checked against the
            # provider that actually serves the session.
            entry = self._provider_entry_by_name(provider)
            matched_by = "name"
        if entry is None and expected_provider:
            # Last resort: the user/session named the provider explicitly.
            # It must still serve THIS session's endpoint — otherwise we would send a
            # model to an endpoint that does not know it (e.g. a codex session
            # pointed at bigmodel's model list).
            cfg_cand = self._provider_entry(expected_provider)
            builtin_cand = self._builtin_provider_info(expected_provider)
            if cfg_cand is not None:
                candidate = dict(cfg_cand)
                if not candidate.get("base_url") and builtin_cand and builtin_cand.get("base_url"):
                    candidate["base_url"] = builtin_cand["base_url"]
                if not candidate.get("name"):
                    candidate["name"] = (builtin_cand or {}).get("name") or expected_provider
            else:
                candidate = builtin_cand
            if candidate and self._serves_endpoint(candidate, current_base_url):
                entry = candidate
                matched_by = "configured"
        if entry is None and provider:
            builtin = self._builtin_provider_info(provider)
            if builtin is not None:
                entry = builtin
                matched_by = "builtin"
        if not entry:
            logger.warning(
                "plan-phases: provider %s is not configured; keeping the session model",
                provider or "(unknown)",
            )
            return ""
        serving_prov = str(entry.get("name") or expected_provider or provider or "").strip()
        canon_serving = self._canonical_provider(serving_prov) or canon_expected or canon_prov
        serving_builtin = self._builtin_provider_info(canon_serving)
        same_builtin = bool(
            serving_builtin is not None
            and (not canon_expected or not canon_prov or canon_prov in {"custom", canon_expected} or canon_serving == canon_expected)
            and (has_session_pair or (canon_expected and canon_prov == canon_expected) or self._provider_model_known(canon_serving, wanted))
        )
        models = entry.get("models")
        listed = (
            wanted in models
            if isinstance(models, dict)
            else (wanted in [str(item) for item in models] if isinstance(models, (list, tuple)) else False)
        )
        logger.debug(
            "plan-phases: serving provider resolved by %s: name=%r models=%s wanted=%s listed=%s builtin=%s",
            matched_by,
            entry.get("name"),
            sorted(models.keys()) if isinstance(models, dict) else models,
            wanted,
            listed,
            same_builtin,
        )
        if not listed and not same_builtin:
            logger.info(
                "plan-phases: model %s is not listed on the serving provider; keeping the session model",
                wanted,
            )
            return ""
        configured_base = str(entry.get("base_url") or "").rstrip("/")
        if not configured_base and same_builtin and serving_builtin:
            configured_base = str(serving_builtin.get("base_url") or "").rstrip("/")
        if not configured_base:
            logger.warning(
                "plan-phases: the serving provider has no base_url; keeping the session model",
            )
            return ""
        live_base = str(current_base_url or "").rstrip("/")
        # Only a provider-name / builtin match is strong enough to demand the live
        # endpoint to equal the configured one. A base_url match, a custom:*
        # alias match, or an explicit override all tolerate a gateway/proxy in
        # front of the provider (the live endpoint is then rewritten).
        if matched_by in {"provider", "builtin"} and live_base and live_base != configured_base:
            logger.warning(
                "plan-phases: live base_url %s differs from the configured %s; keeping the session model",
                live_base,
                configured_base,
            )
            return ""
        return wanted

    @staticmethod
    def _provider_entry(provider: str) -> dict | None:
        """The provider's config entry (models + base_url), or None."""
        if not provider:
            return None
        try:
            from hermes_cli.config import load_config

            config = load_config() or {}
        except Exception:
            return None
        entry = (config.get("providers") or {}).get(provider)
        return entry if isinstance(entry, dict) else None

    @staticmethod
    def _serves_endpoint(entry: dict, live_base_url: str) -> bool:
        """Whether this provider entry serves the session's live endpoint.

        Both the exact URL and its host are accepted: providers often expose a
        path prefix (``/api/v1``) while the live URL may carry an extra suffix.
        A different host means a different endpoint entirely — refuse.
        """
        configured = str(entry.get("base_url") or entry.get("api") or "").rstrip("/")
        live = str(live_base_url or "").rstrip("/")
        if not configured or not live:
            return False
        if configured == live:
            return True
        try:
            from urllib.parse import urlsplit

            cfg = urlsplit(configured)
            live_parts = urlsplit(live)
            if not cfg.netloc or not live_parts.netloc:
                return False
            if cfg.netloc.lower() != live_parts.netloc.lower():
                return False
            # Same host: the live path must be under the configured prefix.
            prefix = cfg.path.rstrip("/")
            return not prefix or live_parts.path.startswith(prefix)
        except Exception:
            return False

    @staticmethod
    def _provider_entry_by_name(provider: str) -> dict | None:
        """The configured provider whose name matches, including ``custom:*`` aliases."""
        if not provider:
            return None
        try:
            from hermes_cli.config import load_config

            config = load_config() or {}
        except Exception:
            return None
        providers = config.get("providers") or {}
        entry = providers.get(provider)
        if isinstance(entry, dict):
            return entry
        # A synthetic "custom" label may map to a custom provider entry whose
        # base_url still points at the real endpoint.
        for name, candidate in providers.items():
            if not isinstance(candidate, dict):
                continue
            if name == provider or name.split(":", 1)[-1] == provider:
                return candidate
        return None

    @staticmethod
    def _provider_entry_for_base_url(base_url: str) -> dict | None:
        """The configured provider that serves ``base_url``, or None."""
        target = str(base_url or "").rstrip("/")
        if not target:
            return None
        try:
            from hermes_cli.config import load_config

            config = load_config() or {}
        except Exception:
            return None
        for entry in (config.get("providers") or {}).values():
            if not isinstance(entry, dict):
                continue
            if str(entry.get("base_url") or "").rstrip("/") == target:
                return entry
        return None


def register(ctx: Any) -> None:
    """Hermes plugin entry point."""
    plugin = PlanPhases(ctx)
    ctx.register_tool(
        name=core.HANDOFF_TOOL,
        toolset=TOOLSET,
        schema=_HANDBACK_SCHEMA,
        handler=plugin.plan_handback,
        description=_HANDBACK_SCHEMA["description"],
    )
    ctx.register_tool(
        name=core.RESUME_TOOL,
        toolset=TOOLSET,
        schema=_RESUME_SCHEMA,
        handler=plugin.plan_resume,
        description=_RESUME_SCHEMA["description"],
    )
    ctx.register_hook("pre_llm_call", plugin.pre_llm_call)
    ctx.register_hook("pre_tool_call", plugin.pre_tool_call)
    ctx.register_hook("post_tool_call", plugin.post_tool_call)
    ctx.register_hook("pre_api_request", plugin.pre_api_request)
    ctx.register_middleware("llm_request", plugin.before_request)
    ctx.register_rpc("state", plugin.rpc_state)
    ctx.register_rpc("toggle", plugin.rpc_toggle)
    ctx.register_rpc("card_body", plugin.rpc_card_body)
    ctx.register_rpc("note_agy_handoff", plugin.rpc_note_agy_handoff)

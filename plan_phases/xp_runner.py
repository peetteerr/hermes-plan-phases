"""Async streaming cross-provider expert runner and inline card builder for plan-phases."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from hermes_constants import get_hermes_home
from . import core

logger = logging.getLogger(__name__)

_CARD_ATTR_JSON_MAX = 1950  # safely under gateway.plugin_cards.ATTRS_MAX_CHARS (2048)
_CARD_TEXT_MAX = 1900       # safely under gateway.plugin_cards.TEXT_MAX (2000)

_ACTIVE_JOBS: dict[str, threading.Thread] = {}
_JOBS_LOCK = threading.Lock()


@contextlib.contextmanager
def _home_scope(owner_home: Path | None):
    """Run inside the owning profile's plugin home scope when running inside Hermes."""
    if owner_home is None:
        yield
        return
    try:
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(owner_home):
            yield
    except Exception:
        yield


def owner_home_of(ctx: Any) -> Path:
    """Resolve the owning HERMES_HOME for a PluginContext or fallback cleanly."""
    try:
        mgr = getattr(ctx, "_manager", None)
        home = getattr(mgr, "owner_home", None)
        if home:
            return Path(home)
    except Exception:
        pass
    return Path(get_hermes_home())


def resolve_session_key(session_id: str, owner_home: Path | None = None) -> str:
    """Best-effort resolution from raw session_id to gateway session_key."""
    clean = str(session_id or "").strip()
    if clean.startswith("agent:"):
        return clean
    try:
        from gateway.session_context import get_session_env

        skey = str(get_session_env("HERMES_SESSION_KEY", "") or "").strip()
        if skey:
            return skey
    except Exception:
        pass
    home = owner_home or Path(get_hermes_home())
    db_path = home / "state.db"
    if clean and db_path.is_file():
        try:
            uri = f"file:{db_path.as_posix()}?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
                row = conn.execute(
                    "SELECT COALESCE(session_key, '') FROM sessions WHERE id=? OR session_key=? LIMIT 1",
                    (clean, clean),
                ).fetchone()
            if row and row[0]:
                return str(row[0])
        except Exception:
            pass
    if clean.startswith("local-"):
        return f"agent:main:local:dm:{clean}"
    return clean


def _clip_attrs_to_budget(attrs: dict[str, str], body_key: str = "excerpt") -> dict[str, str]:
    """Ensure ``json.dumps(attrs)`` always fits strictly inside ``gateway.plugin_cards`` budget."""
    clean = {str(k): str(v) for k, v in attrs.items() if isinstance(k, str)}
    if len(json.dumps(clean, ensure_ascii=False)) <= _CARD_ATTR_JSON_MAX:
        return clean
    raw_body = clean.get(body_key, "")
    if not raw_body:
        return clean
    lo, hi = 0, len(raw_body)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = raw_body[:mid] + ("…" if mid < len(raw_body) else "")
        trial = {**clean, body_key: candidate}
        if mid < len(raw_body) and "truncated" in trial:
            trial["truncated"] = "1"
        if len(json.dumps(trial, ensure_ascii=False)) <= _CARD_ATTR_JSON_MAX:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    out = {**clean, body_key: best}
    if len(best) < len(raw_body) and "truncated" in out:
        out["truncated"] = "1"
    return out


def build_phase_card(
    kind: str,
    *,
    card_id: str = "",
    model: str = "",
    provider: str = "",
    status: str = "done",
    verdict: str = "",
    elapsed_s: float = 0.0,
    tools_n: int = 0,
    plan_id: str = "",
    body: str = "",
    from_role: str = "",
    from_model: str = "",
    to_role: str = "",
    to_model: str = "",
    reason: str = "",
) -> dict[str, Any]:
    """Build a ``plan-phase-card`` payload validated against ``gateway.plugin_cards``."""
    cid = str(card_id or "").strip()[:64]
    if not cid or not all(ch.isalnum() or ch in "_-" for ch in cid):
        cid = "pp-" + hashlib.sha1(f"{kind}|{plan_id}|{time.time()}".encode("utf-8")).hexdigest()[:12]

    body_text = str(body or "").strip()
    if kind == "handoff":
        role_cn = {"planning": "规划", "execution": "执行", "review": "终审"}.get
        head = (
            f"阶段交接：{role_cn(from_role, from_role or '规划')} · {from_model or '规划模型'}"
            f" → {role_cn(to_role, to_role or '执行')} · {to_model or '执行模型'}"
        )
        fallback_text = (f"{head}\n{reason}" if reason else head)[:_CARD_TEXT_MAX]
        attrs = _clip_attrs_to_budget(
            {
                "kind": "handoff",
                "from_role": str(from_role or "planning")[:24],
                "from_model": str(from_model or "")[:80],
                "to_role": str(to_role or "execution")[:24],
                "to_model": str(to_model or "")[:80],
                "reason": str(reason or "")[:120],
                "summary": body_text[:600],
            },
            body_key="summary",
        )
        return {"id": cid, "text": fallback_text, "directive": {"name": "plan-phase-card", "attrs": attrs}}

    role = "review" if kind == "review" else "planning"
    title_label = "终审" if kind == "review" else "规划蓝图"
    status_label = verdict or status
    fallback_header = f"[{title_label} · {model or provider or '专家'}] ({status_label}, {round(float(elapsed_s or 0.0), 1)}s)"
    max_fb_body = max(120, _CARD_TEXT_MAX - len(fallback_header) - 8)
    fb_body = body_text[:max_fb_body] + ("…" if len(body_text) > max_fb_body else "")
    fallback_text = f"{fallback_header}\n{fb_body}" if fb_body else fallback_header

    attrs = {
        "kind": "review" if kind == "review" else "plan",
        "role": role,
        "model": str(model or "")[:80],
        "provider": str(provider or "")[:64],
        "status": str(status or "done")[:32],
        "verdict": str(verdict or "")[:32],
        "elapsed_s": str(round(float(elapsed_s or 0.0), 1)),
        "tools_n": str(int(tools_n or 0)),
        "plan_id": str(plan_id or cid)[:48],
        "truncated": "0",
        "excerpt": body_text,
    }
    attrs = _clip_attrs_to_budget(attrs, body_key="excerpt")
    return {"id": cid, "text": fallback_text[:_CARD_TEXT_MAX], "directive": {"name": "plan-phase-card", "attrs": attrs}}


def _tool_detail(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    for key in ("path", "file_path", "pattern", "query", "command", "url"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            clean = " ".join(val.strip().split())
            return clean[:60] + ("…" if len(clean) > 60 else "")
    return ""


def _parse_stream_json_line(raw: str) -> dict[str, Any] | None:
    s = str(raw or "").strip()
    if not s or not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_streaming_expert_subprocess(
    provider: str,
    model: str,
    prompt: str,
    *,
    mode: str = "planning",
    job_id: str = "",
    timeout: int = 600,
    toolsets: str = "web,search,file,terminal,skills,session_search,vision",
    max_output_chars: int = 60000,
    owner_home: Path | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run ``hermes chat --format stream-json --source plan-phases-expert`` via Popen and stream progress."""
    clean_provider = str(provider or "").strip()
    clean_model = str(model or "").strip()
    if not clean_model:
        raise ValueError("未配置专家模型")
    home = owner_home or Path(get_hermes_home())
    venv_py = home / "hermes-agent" / "venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        venv_py = Path(sys.executable)
    src_root = home / "hermes-agent"
    if not (src_root / "hermes_cli").is_dir():
        cand = venv_py.parent.parent.parent
        src_root = cand if (cand / "hermes_cli").is_dir() else venv_py.parent.parent
    jid = job_id or hashlib.sha1(f"{mode}|{time.time()}".encode("utf-8")).hexdigest()[:10]
    prompt_file = home / "logs" / f"xp-expert-{mode}-{jid}.md"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text(prompt, encoding="utf-8")

    env = {
        **os.environ,
        "HERMES_HOME": str(home),
        "PYTHONPATH": str(src_root),
        "HERMES_CLI_NONINTERACTIVE": "1",
        "HERMES_SESSION_SOURCE": core.XP_EXPERT_SOURCE,
        "HERMES_SESSION_SOURCE_EXPLICIT": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    cmd = [
        str(venv_py), "-m", "hermes_cli.main", "chat",
        "--query-file", str(prompt_file),
        "--oneshot",
        "--format", "stream-json",
        "--source", core.XP_EXPERT_SOURCE,
        "--provider", clean_provider or "auto",
        "--model", clean_model,
        "--run-budget", str(max(30, int(timeout))),
    ]
    if toolsets:
        cmd.extend(["-t", str(toolsets)])

    started = time.monotonic()
    last_emit = 0.0
    text_chunks: list[str] = []
    tools: list[dict[str, Any]] = []
    tools_total = 0
    result_env: dict[str, Any] | None = None
    timed_out = False

    def _emit_progress(force: bool = False) -> None:
        nonlocal last_emit
        if not callable(on_progress):
            return
        now = time.monotonic()
        if not force and (now - last_emit) < 0.25:
            return
        last_emit = now
        cur_text = "".join(text_chunks)
        if len(cur_text) > 12000:
            cur_text = "…\n" + cur_text[-12000:]
        try:
            on_progress(
                {
                    "text": cur_text,
                    "tools": list(tools[-8:]),
                    "tools_n": tools_total,
                    "elapsed_s": round(now - started, 1),
                }
            )
        except Exception:
            pass

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(home),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def _kill_on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            proc.kill()
        except Exception:
            pass

    watchdog = threading.Timer(max(10, int(timeout) + 15), _kill_on_timeout)
    watchdog.daemon = True
    watchdog.start()
    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                if len(stderr_lines) < 32:
                    stderr_lines.append(line.rstrip())
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                obj = _parse_stream_json_line(raw_line)
                if obj is None:
                    continue
                ev_type = str(obj.get("type") or "")
                if ev_type == "text":
                    delta = obj.get("text")
                    if isinstance(delta, str) and delta:
                        text_chunks.append(delta)
                        _emit_progress(force=False)
                elif ev_type == "tool_use":
                    tools_total += 1
                    tools.append(
                        {
                            "id": str(obj.get("tool_call_id") or f"t{tools_total}"),
                            "name": str(obj.get("name") or "tool"),
                            "detail": _tool_detail(obj.get("input")),
                            "status": "running",
                        }
                    )
                    if len(tools) > 16:
                        tools = tools[-12:]
                    _emit_progress(force=True)
                elif ev_type == "tool_result":
                    tcid = str(obj.get("tool_call_id") or "")
                    tname = str(obj.get("name") or "")
                    new_st = "error" if obj.get("is_error") else "done"
                    for item in reversed(tools):
                        if (tcid and item["id"] == tcid) or (not tcid and item["name"] == tname and item["status"] == "running"):
                            item["status"] = new_st
                            break
                    _emit_progress(force=True)
                elif ev_type == "result":
                    result_env = obj
        rc = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            proc.kill()
        except Exception:
            pass
        rc = proc.poll() or -1
    finally:
        watchdog.cancel()
        stderr_thread.join(timeout=1.0)
        try:
            prompt_file.unlink(missing_ok=True)
        except Exception:
            pass

    elapsed_s = round(time.monotonic() - started, 2)
    final_text = ""
    err_text = ""
    exit_code = int(rc if rc is not None else -1)
    if isinstance(result_env, dict):
        if isinstance(result_env.get("text"), str) and result_env["text"].strip():
            final_text = result_env["text"].strip()
        if result_env.get("exit_code") is not None:
            try:
                exit_code = int(result_env["exit_code"])
            except (TypeError, ValueError):
                pass
        if result_env.get("error"):
            err_text = str(result_env["error"])
    if not final_text:
        final_text = "".join(text_chunks).strip()
    if len(final_text) > max_output_chars:
        final_text = final_text[:max_output_chars]
    if timed_out:
        return {
            "ok": False,
            "text": final_text,
            "error": f"专家子进程超时（>{timeout}s）",
            "exit_code": exit_code,
            "elapsed_s": elapsed_s,
            "tools_n": tools_total,
            "tools": list(tools[-8:]),
        }
    if exit_code != 0 or (not final_text and err_text):
        tail_err = err_text or " | ".join(stderr_lines[-4:])
        return {
            "ok": False,
            "text": final_text,
            "error": f"专家子进程失败 (exit={exit_code}): {tail_err[-240:]}",
            "exit_code": exit_code,
            "elapsed_s": elapsed_s,
            "tools_n": tools_total,
            "tools": list(tools[-8:]),
        }
    return {
        "ok": True,
        "text": final_text,
        "error": "",
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "tools_n": tools_total,
        "tools": list(tools[-8:]),
    }


def register_job_thread(key: str, thread: threading.Thread) -> None:
    with _JOBS_LOCK:
        _ACTIVE_JOBS[key] = thread


def wait_for_session_job(key: str, timeout: float = 5.0) -> bool:
    """Test/diagnostic helper: join the latest background job for *key*."""
    with _JOBS_LOCK:
        thread = _ACTIVE_JOBS.get(key)
    if thread is None:
        return True
    thread.join(timeout=timeout)
    return not thread.is_alive()


def start_async_planning_job(
    plugin: Any,
    session_id: str,
    *,
    job_id: str,
    provider: str,
    plan_mod: str,
    exec_mod: str,
    prompt: str,
    dossier: str,
    owner_home: Path,
    feedback_on: bool,
) -> None:
    """Spawn background planning subprocess (with optional ctx.llm fallback) + card/wake."""

    def _on_progress(prog: dict[str, Any]) -> None:
        plugin._emit_stream(session_id, {
            "job_id": job_id, "kind": "planning", "role": "planning",
            "model": plan_mod, "provider": provider, "status": "running", **prog,
        })

    def _worker() -> None:
        started = time.time()
        result: dict[str, Any] | None = None
        channel = ""
        err_detail = ""
        try:
            sub = plugin._xp_run_expert(
                provider, plan_mod, prompt, mode="planning", job_id=job_id, on_progress=_on_progress,
            )
            if sub.get("ok") and str(sub.get("text") or "").strip():
                result = {
                    "plan": str(sub["text"]).strip()[:60000],
                    "confidence": "medium",
                    "needs_files": True,
                    "provider": provider,
                    "model": plan_mod,
                    "elapsed_s": sub.get("elapsed_s") or round(time.time() - started, 2),
                    "tools_n": int(sub.get("tools_n") or 0),
                }
                channel = "expert_subprocess"
            else:
                err_detail = str(sub.get("error") or "子进程返回空计划")
        except Exception as exc_sub:
            err_detail = f"{type(exc_sub).__name__}: {str(exc_sub)[:160]}"

        if result is None:
            try:
                with _home_scope(owner_home):
                    fb = plugin._xp_call_planning_model(provider, plan_mod, dossier)
                result = {**fb, "elapsed_s": round(time.time() - started, 2), "tools_n": 0}
                channel = "plugin_llm"
            except Exception as exc_llm:
                err_detail = f"{err_detail}; llm={type(exc_llm).__name__}: {str(exc_llm)[:120]}"

        with plugin._lock, _home_scope(owner_home):
            cur = plugin._load(session_id)
            if (cur.get("xp_job") or {}).get("id") != job_id:
                return
            if result is None:
                cur["xp_job"] = {**(cur.get("xp_job") or {}), "status": "error", "error": err_detail[:300]}
                cur["cross_provider_plan"] = None
                cur["phase"] = core.PHASE_IDLE
                cur["auto_plan_turn"] = False
                cur["ended_turn_id"] = ""
                plugin._save(session_id, cur)
                plugin._xp_write_audit(session_id, {
                    "event": "cross_provider_plan", "status": "error",
                    "provider": provider, "model": plan_mod, "error": err_detail[:240],
                    "sec": round(time.time() - started, 2),
                })
                err_card = build_phase_card(
                    "plan", card_id=f"plan-err-{job_id}", model=plan_mod, provider=provider,
                    status="error", elapsed_s=round(time.time() - started, 2),
                    plan_id=f"plan-{job_id}", body=f"跨供应商规划专家调用失败：{err_detail[:400]}",
                )
                plugin._post_phase_card(session_id, err_card, owner_home=owner_home)
                plugin._emit_stream(session_id, {
                    "job_id": job_id, "kind": "planning", "role": "error",
                    "model": plan_mod, "provider": provider, "status": "error",
                    "error": err_detail[:240], "elapsed_s": round(time.time() - started, 2),
                })
                plugin._emit_state(session_id, worker_model=exec_mod)
                return

            plan_text = result["plan"]
            plan_id = f"plan-{job_id}"
            plugin._store_card_body(cur, plan_id, plan_text)
            cur["cross_provider_plan"] = {
                "provider": result["provider"], "model": result["model"],
                "confidence": result["confidence"], "needs_files": result["needs_files"],
                "channel": channel,
            }
            cur["xp_job"] = {**(cur.get("xp_job") or {}), "status": "done"}
            card = build_phase_card(
                "plan", card_id=plan_id, model=result["model"], provider=result["provider"],
                status="待确认" if feedback_on else "已交执行",
                elapsed_s=result["elapsed_s"], tools_n=result["tools_n"],
                plan_id=plan_id, body=plan_text,
            )
            if feedback_on:
                cur["active_plan"] = plan_text[:60000]
                cur["phase"] = core.PHASE_PLANNING
                cur["auto_plan_turn"] = True
                cur["ended_turn_id"] = ""
                cur["pending_execution_turn"] = False
                cur["pending_plan_feedback"] = True
                cur["plan_feedback_origin"] = "cross_provider_branch"
                cur["plan_feedback_relay_turn"] = ""
                cur["plan_feedback_count"] = int(cur.get("plan_feedback_count") or 0) + 1
                plugin._save(session_id, cur)
                if not plugin._post_phase_card(session_id, card, owner_home=owner_home):
                    cur = plugin._load(session_id)
                    cur["xp_relay_ready"] = True
                    plugin._save(session_id, cur)
                    plugin._queue_session_wake(
                        session_id,
                        core.make_internal_continuation("relay", job_id) + "\n专家蓝图已产出，请按指令反馈给用户确认。",
                        owner_home=owner_home,
                    )
            else:
                core.on_resume(cur, time.time(), plugin._interval_seconds(), plan=plan_text, queue_turn=False)
                cur["auto_plan_turn"] = True
                cur["xp_execution_ready"] = True
                plugin._save(session_id, cur)
                plugin._post_phase_card(session_id, card, owner_home=owner_home)
                plugin._queue_session_wake(
                    session_id,
                    core.make_internal_continuation("exec", job_id) + "\n专家蓝图已就绪，请立即按蓝图执行。",
                    owner_home=owner_home,
                )
            plugin._xp_write_audit(session_id, {
                "event": "cross_provider_plan", "status": "ok", "channel": channel,
                "provider": result["provider"], "model": result["model"],
                "sec": result["elapsed_s"], "plan_chars": len(plan_text),
            })
            plugin._emit_stream(session_id, {
                "job_id": job_id, "kind": "planning", "role": "planning",
                "model": result["model"], "provider": result["provider"],
                "status": "done", "text": plan_text[:12000],
                "tools_n": result["tools_n"], "elapsed_s": result["elapsed_s"],
            })
            plugin._emit_state(session_id, worker_model=exec_mod)

    t = threading.Thread(target=_worker, daemon=True, name=f"plan-phases-xp-plan-{job_id}")
    register_job_thread(plugin._key(session_id), t)
    t.start()


def start_async_review_job(
    plugin: Any,
    session_id: str,
    *,
    job_id: str,
    provider: str,
    model: str,
    exec_mod: str,
    prompt: str,
    owner_home: Path,
) -> None:
    """Spawn fail-closed async cross-provider final review subprocess + card/wake."""

    def _on_progress(prog: dict[str, Any]) -> None:
        plugin._emit_stream(session_id, {
            "job_id": job_id, "kind": "review", "role": "review",
            "model": model, "provider": provider, "status": "running", **prog,
        })

    def _worker() -> None:
        started = time.time()
        try:
            sub = plugin._xp_run_expert(
                provider, model, prompt, mode="review", job_id=job_id, on_progress=_on_progress,
            )
        except Exception as exc:
            sub = {
                "ok": False, "text": "",
                "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                "elapsed_s": round(time.time() - started, 2), "tools_n": 0,
            }

        raw_text = str(sub.get("text") or "").strip() if sub.get("ok") else ""
        verdict, body = core.parse_final_review_verdict(raw_text) if sub.get("ok") else ("invalid", "")
        elapsed_s = float(sub.get("elapsed_s") or round(time.time() - started, 2))
        tools_n = int(sub.get("tools_n") or 0)

        with plugin._lock, _home_scope(owner_home):
            cur = plugin._load(session_id)
            if (cur.get("xp_job") or {}).get("id") != job_id:
                return
            plan_id = f"rev-{job_id}"
            full_text = body or raw_text
            if verdict == "invalid":
                err_reason = str(
                    sub.get("error") or "终审专家未返回明确的【终审通过】或【终审返工】结论（已按安全策略阻塞交付）"
                )
                cur["phase"] = core.PHASE_PLANNING
                cur["final_review_turn"] = False
                cur["ended_turn_id"] = ""
                cur["final_review_blocked"] = True
                cur["final_review_blocked_reason"] = err_reason[:300]
                cur["xp_job"] = {**(cur.get("xp_job") or {}), "status": "error", "error": err_reason[:300]}
                cur["cross_provider_final_review"] = {
                    "provider": provider, "model": model, "verdict": "invalid",
                    "answer": (full_text or err_reason)[:60000], "ts": time.time(),
                }
                plugin._store_card_body(cur, plan_id, full_text or err_reason)
                plugin._save(session_id, cur)
                card = build_phase_card(
                    "review", card_id=plan_id, model=model, provider=provider,
                    status="blocked", verdict="终审阻塞", elapsed_s=elapsed_s, tools_n=tools_n,
                    plan_id=plan_id, body=f"**终审未通过 / 阻塞**：{err_reason}\n\n{full_text}".strip(),
                )
                plugin._post_phase_card(session_id, card, owner_home=owner_home)
                plugin._xp_write_audit(session_id, {
                    "event": "cross_provider_final_review", "status": "error",
                    "provider": provider, "model": model, "error": err_reason[:200], "sec": elapsed_s,
                })
                plugin._emit_stream(session_id, {
                    "job_id": job_id, "kind": "review", "role": "error",
                    "model": model, "provider": provider, "status": "error",
                    "error": err_reason[:240], "elapsed_s": elapsed_s,
                })
                plugin._emit_state(session_id, worker_model=exec_mod)
                return

            plugin._store_card_body(cur, plan_id, body)
            if verdict == "pass":
                cur["phase"] = core.PHASE_IDLE
                cur["final_review_turn"] = False
                cur["ended_turn_id"] = ""
                cur["final_review_blocked"] = False
                cur["final_review_blocked_reason"] = ""
                cur["xp_job"] = {**(cur.get("xp_job") or {}), "status": "done"}
                cur["cross_provider_final_review"] = {
                    "provider": provider, "model": model, "verdict": "pass",
                    "answer": body[:60000], "ts": time.time(),
                }
                plugin._save(session_id, cur)
                card = build_phase_card(
                    "review", card_id=plan_id, model=model, provider=provider,
                    status="done", verdict="终审通过", elapsed_s=elapsed_s, tools_n=tools_n,
                    plan_id=plan_id, body=body,
                )
                plugin._post_phase_card(session_id, card, owner_home=owner_home)
                plugin._xp_write_audit(session_id, {
                    "event": "cross_provider_final_review", "status": "ok", "verdict": "pass",
                    "provider": provider, "model": model, "sec": elapsed_s, "answer_chars": len(body),
                })
                plugin._emit_stream(session_id, {
                    "job_id": job_id, "kind": "review", "role": "review",
                    "model": model, "provider": provider, "status": "done",
                    "text": body[:12000], "tools_n": tools_n, "elapsed_s": elapsed_s,
                })
                plugin._emit_state(session_id, worker_model=exec_mod)
                return

            if int(cur.get("final_review_count") or 0) >= core.FINAL_REVIEW_MAX:
                block_msg = "终审返工已达次数上限（第 2 轮仍未通过），已阻塞交付等待用户拍板"
                cur["phase"] = core.PHASE_PLANNING
                cur["final_review_turn"] = False
                cur["ended_turn_id"] = ""
                cur["final_review_blocked"] = True
                cur["final_review_blocked_reason"] = block_msg
                cur["xp_job"] = {**(cur.get("xp_job") or {}), "status": "error", "error": block_msg}
                cur["cross_provider_final_review"] = {
                    "provider": provider, "model": model, "verdict": "rework",
                    "answer": body[:60000], "ts": time.time(),
                }
                plugin._save(session_id, cur)
                card = build_phase_card(
                    "review", card_id=plan_id, model=model, provider=provider,
                    status="blocked", verdict="返工超限", elapsed_s=elapsed_s, tools_n=tools_n,
                    plan_id=plan_id, body=f"**{block_msg}**\n\n{body}",
                )
                plugin._post_phase_card(session_id, card, owner_home=owner_home)
                plugin._xp_write_audit(session_id, {
                    "event": "cross_provider_final_review", "status": "blocked", "verdict": "rework_limit",
                    "provider": provider, "model": model, "sec": elapsed_s,
                })
                plugin._emit_stream(session_id, {
                    "job_id": job_id, "kind": "review", "role": "error",
                    "model": model, "provider": provider, "status": "error",
                    "error": block_msg, "elapsed_s": elapsed_s,
                })
                plugin._emit_state(session_id, worker_model=exec_mod)
                return

            cur["phase"] = core.PHASE_EXECUTION
            cur["auto_plan_turn"] = True
            cur["final_review_turn"] = False
            cur["ended_turn_id"] = ""
            cur["final_review_blocked"] = False
            cur["final_review_blocked_reason"] = ""
            cur["xp_rework_ready"] = True
            cur["xp_job"] = {**(cur.get("xp_job") or {}), "status": "done"}
            cur["cross_provider_final_review"] = {
                "provider": provider, "model": model, "verdict": "rework",
                "answer": body[:60000], "ts": time.time(),
            }
            plugin._save(session_id, cur)
            card = build_phase_card(
                "review", card_id=plan_id, model=model, provider=provider,
                status="rework", verdict="需返工", elapsed_s=elapsed_s, tools_n=tools_n,
                plan_id=plan_id, body=body,
            )
            plugin._post_phase_card(session_id, card, owner_home=owner_home)
            plugin._xp_write_audit(session_id, {
                "event": "cross_provider_final_review", "status": "ok", "verdict": "rework",
                "provider": provider, "model": model, "sec": elapsed_s, "answer_chars": len(body),
            })
            plugin._emit_stream(session_id, {
                "job_id": job_id, "kind": "review", "role": "review",
                "model": model, "provider": provider, "status": "done",
                "text": body[:12000], "tools_n": tools_n, "elapsed_s": elapsed_s,
            })
            plugin._emit_state(session_id, worker_model=exec_mod)
            plugin._queue_session_wake(
                session_id,
                core.make_internal_continuation("rework", job_id) + "\n终审专家要求返工，请按意见修改并交回终审。",
                owner_home=owner_home,
            )

    t = threading.Thread(target=_worker, daemon=True, name=f"plan-phases-xp-rev-{job_id}")
    register_job_thread(plugin._key(session_id), t)
    t.start()


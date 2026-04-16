"""
Lightweight monitoring web for PaperBanana.

Serves a read-only status dashboard on a separate port without introducing
additional runtime dependencies.
"""

from __future__ import annotations

import json
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _estimate_candidate_steps(pipe_mode: str, max_rounds: int) -> int:
    if pipe_mode == "vanilla":
        return 1
    if pipe_mode in ("dev_planner",):
        return 2
    if pipe_mode in ("dev_planner_stylist",):
        return 3

    base_steps = 2  # planner + initial visualizer
    if pipe_mode in ("dev_full", "demo_full"):
        base_steps += 1  # stylist
    if pipe_mode in ("dev_planner_critic", "demo_planner_critic", "dev_full", "demo_full"):
        base_steps += max(0, _safe_int(max_rounds)) * 2  # critic + re-visualize
    return max(base_steps, 1)


class MonitorStore:
    """Thread-safe in-memory store for live monitoring data."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = {
            "server_started_at": _iso_now(),
            "active_run_id": None,
            "run_order": [],
            "runs": {},
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._state)

    def start_generation_run(
        self,
        *,
        caption: str,
        method_text: str,
        pipeline_mode: str,
        retrieval_setting: str,
        num_candidates: int,
        aspect_ratio: str,
        max_critic_rounds: int,
        main_model_name: str,
        image_gen_model_name: str,
        figure_size: str,
    ) -> str:
        now = _iso_now()
        run_id = f"run_{int(time.time() * 1000)}"
        estimated_steps = _estimate_candidate_steps(pipeline_mode, max_critic_rounds)
        method_preview = (method_text or "").strip()
        if len(method_preview) > 5000:
            method_preview = method_preview[:5000] + "\n...[truncated]"

        candidates = {}
        for idx in range(max(0, num_candidates)):
            candidates[str(idx)] = {
                "candidate_id": idx,
                "status": "pending",
                "current_stage": "Queued",
                "current_message": "Waiting to start",
                "critic_round": None,
                "completed_steps": 0,
                "total_steps_estimate": estimated_steps,
                "progress_percent": 0,
                "completed_stages": [],
                "completed_stage_ids": [],
                "live_detail": {},
                "detail_log": [],
                "updated_at": now,
            }

        run = {
            "run_id": run_id,
            "kind": "generate",
            "status": "running",
            "created_at": now,
            "updated_at": now,
            "started_at": now,
            "finished_at": None,
            "input": {
                "caption": caption,
                "method_preview": method_preview,
                "method_length": len(method_text or ""),
                "pipeline_mode": pipeline_mode,
                "retrieval_setting": retrieval_setting,
                "num_candidates": num_candidates,
                "aspect_ratio": aspect_ratio,
                "max_critic_rounds": max_critic_rounds,
                "main_model_name": main_model_name,
                "image_gen_model_name": image_gen_model_name,
                "figure_size": figure_size,
            },
            "summary": {
                "message": "Preparing inputs",
                "overall_percent": 0,
                "total_candidates": num_candidates,
                "completed_candidates": 0,
                "failed_candidates": 0,
                "active_candidates": 0,
                "retrieved_references": None,
                "json_filename": None,
                "zip_filename": None,
            },
            "retrieval": {
                "status": "pending",
                "setting": retrieval_setting,
                "reference_count": 0,
                "message": "Waiting to start",
                "updated_at": now,
            },
            "candidates": candidates,
            "events": [],
        }

        with self._lock:
            self._state["runs"][run_id] = run
            self._state["run_order"].insert(0, run_id)
            self._state["run_order"] = self._state["run_order"][:10]
            self._state["active_run_id"] = run_id
            self._trim_runs_locked()
        self._append_event(run_id, "Run created", scope="run")
        return run_id

    def set_run_phase(self, run_id: str, message: str) -> None:
        with self._lock:
            run = self._state["runs"].get(run_id)
            if not run:
                return
            run["summary"]["message"] = message
            run["updated_at"] = _iso_now()

    def complete_run(
        self,
        run_id: str,
        *,
        generated_candidates: int,
        json_filename: str | None = None,
        zip_filename: str | None = None,
    ) -> None:
        with self._lock:
            run = self._state["runs"].get(run_id)
            if not run:
                return
            now = _iso_now()
            run["status"] = "completed"
            run["finished_at"] = now
            run["updated_at"] = now
            run["summary"]["message"] = f"Completed with {generated_candidates} candidates"
            run["summary"]["overall_percent"] = 100
            run["summary"]["json_filename"] = json_filename
            run["summary"]["zip_filename"] = zip_filename
            self._refresh_run_summary_locked(run)
        self._append_event(run_id, f"Run completed with {generated_candidates} candidates", scope="run")

    def fail_run(self, run_id: str, error_message: str) -> None:
        with self._lock:
            run = self._state["runs"].get(run_id)
            if not run:
                return
            now = _iso_now()
            run["status"] = "failed"
            run["finished_at"] = now
            run["updated_at"] = now
            run["summary"]["message"] = error_message
            self._refresh_run_summary_locked(run)
        self._append_event(run_id, error_message, scope="run", level="error")

    def handle_processor_event(self, run_id: str, event_name: str, **payload: Any) -> None:
        with self._lock:
            run = self._state["runs"].get(run_id)
            if not run:
                return
            now = _iso_now()
            run["updated_at"] = now

            if event_name == "retrieval_started":
                run["retrieval"]["status"] = "running"
                run["retrieval"]["message"] = payload.get("message", "Retrieving references")
                run["retrieval"]["updated_at"] = now
                run["summary"]["message"] = run["retrieval"]["message"]

            elif event_name == "retrieval_completed":
                reference_count = _safe_int(payload.get("retrieved_count"))
                retrieval_setting = payload.get("retrieval_setting", run["retrieval"]["setting"])
                if reference_count > 0:
                    message = f"Retrieved {reference_count} references"
                elif retrieval_setting == "none":
                    message = "Retrieval disabled; continuing without references"
                else:
                    message = "Retrieved 0 references; continuing without few-shot examples"
                run["retrieval"]["status"] = "completed"
                run["retrieval"]["reference_count"] = reference_count
                run["retrieval"]["message"] = message
                run["retrieval"]["updated_at"] = now
                run["summary"]["message"] = message
                run["summary"]["retrieved_references"] = reference_count

            elif event_name == "retrieval_failed":
                message = payload.get("message", "Retriever failed")
                run["retrieval"]["status"] = "failed"
                run["retrieval"]["message"] = message
                run["retrieval"]["updated_at"] = now
                run["summary"]["message"] = message

            elif event_name == "candidate_started":
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                candidate["status"] = "running"
                candidate["current_stage"] = "Queued"
                candidate["current_message"] = payload.get("message", "Candidate started")
                candidate["updated_at"] = now

            elif event_name == "stage_started":
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                candidate["status"] = "running"
                candidate["current_stage"] = payload.get("stage_label", payload.get("stage", "Running"))
                candidate["current_message"] = payload.get("message", "Working")
                candidate["updated_at"] = now
                if payload.get("critic_round") is not None:
                    candidate["critic_round"] = payload.get("critic_round")

            elif event_name == "stage_completed":
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                stage_id = payload.get("stage", "")
                stage_label = payload.get("stage_label", stage_id or "Completed")
                if stage_id and stage_id not in candidate["completed_stage_ids"]:
                    candidate["completed_stage_ids"].append(stage_id)
                    candidate["completed_stages"].append(stage_label)
                    candidate["completed_steps"] += 1
                candidate["current_stage"] = stage_label
                candidate["current_message"] = payload.get("message", f"{stage_label} completed")
                candidate["updated_at"] = now
                candidate["progress_percent"] = self._candidate_progress_locked(candidate)

            elif event_name == "stage_failed":
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                candidate["status"] = "failed"
                candidate["current_stage"] = payload.get("stage_label", payload.get("stage", "Failed"))
                candidate["current_message"] = payload.get("message", "Stage failed")
                candidate["updated_at"] = now
                candidate["progress_percent"] = self._candidate_progress_locked(candidate)

            elif event_name == "candidate_completed":
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                candidate["status"] = "completed"
                candidate["current_stage"] = "Completed"
                candidate["current_message"] = payload.get("message", "Candidate completed")
                candidate["updated_at"] = now
                candidate["progress_percent"] = 100

            elif event_name == "candidate_failed":
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                candidate["status"] = "failed"
                candidate["current_stage"] = "Failed"
                candidate["current_message"] = payload.get("message", "Candidate failed")
                candidate["updated_at"] = now

            elif event_name == "batch_progress":
                completed_count = _safe_int(payload.get("completed_count"))
                total_count = _safe_int(payload.get("total_count"))
                run["summary"]["message"] = f"{completed_count}/{total_count} candidates finished"

            elif event_name in ("detail_update", "backend_detail", "backend_progress"):
                candidate = self._ensure_candidate_locked(run, payload.get("candidate_id"))
                live_detail = {
                    "kind": payload.get("detail_kind", payload.get("backend_kind", "detail")),
                    "stage": payload.get("stage_label", payload.get("stage", candidate.get("current_stage"))),
                    "model": payload.get("backend_model") or payload.get("model"),
                    "backend_kind": payload.get("backend_kind"),
                    "message": payload.get("message", ""),
                    "percent": payload.get("percent"),
                    "step": payload.get("step"),
                    "total_steps": payload.get("total_steps"),
                    "prompt_chars": payload.get("prompt_chars"),
                    "reference_count": payload.get("reference_count"),
                    "has_image": payload.get("has_image"),
                    "gpu_memory_allocated_gb": payload.get("gpu_memory_allocated_gb"),
                    "gpu_memory_reserved_gb": payload.get("gpu_memory_reserved_gb"),
                    "updated_at": now,
                }
                candidate["live_detail"] = live_detail
                candidate["updated_at"] = now
                if event_name == "backend_progress" and payload.get("percent") is not None:
                    candidate["current_message"] = payload.get("message", candidate["current_message"])
                    total_steps = max(1, _safe_int(candidate.get("total_steps_estimate"), 1))
                    completed_steps = _safe_int(candidate.get("completed_steps"), 0)
                    fractional = max(0.0, min(1.0, float(payload.get("percent", 0)) / 100.0))
                    candidate["progress_percent"] = max(
                        candidate.get("progress_percent", 0),
                        min(99, round(((completed_steps + fractional) / total_steps) * 100)),
                    )
                if payload.get("message"):
                    candidate["detail_log"].insert(0, {
                        "timestamp": now,
                        "message": payload.get("message"),
                        "kind": live_detail["kind"],
                        "model": live_detail["model"],
                    })
                    candidate["detail_log"] = candidate["detail_log"][:8]

            self._refresh_run_summary_locked(run)

        event_message = payload.get("message")
        if event_message and event_name != "backend_progress":
            self._append_event(
                run_id,
                event_message,
                scope=payload.get("scope", "candidate" if payload.get("candidate_id") is not None else "run"),
                candidate_id=payload.get("candidate_id"),
                stage=payload.get("stage_label", payload.get("stage")),
                level=payload.get("level", "info"),
            )

    def _append_event(
        self,
        run_id: str,
        message: str,
        *,
        scope: str,
        candidate_id: Any | None = None,
        stage: str | None = None,
        level: str = "info",
    ) -> None:
        with self._lock:
            run = self._state["runs"].get(run_id)
            if not run:
                return
            run["events"].insert(
                0,
                {
                    "timestamp": _iso_now(),
                    "scope": scope,
                    "candidate_id": candidate_id,
                    "stage": stage,
                    "level": level,
                    "message": message,
                },
            )
            run["events"] = run["events"][:200]

    def _ensure_candidate_locked(self, run: dict[str, Any], candidate_id: Any) -> dict[str, Any]:
        key = str(candidate_id)
        if key not in run["candidates"]:
            run["candidates"][key] = {
                "candidate_id": candidate_id,
                "status": "pending",
                "current_stage": "Queued",
                "current_message": "Waiting to start",
                "critic_round": None,
                "completed_steps": 0,
                "total_steps_estimate": _estimate_candidate_steps(
                    run["input"]["pipeline_mode"],
                    _safe_int(run["input"]["max_critic_rounds"]),
                ),
                "progress_percent": 0,
                "completed_stages": [],
                "completed_stage_ids": [],
                "live_detail": {},
                "detail_log": [],
                "updated_at": _iso_now(),
            }
        return run["candidates"][key]

    def _candidate_progress_locked(self, candidate: dict[str, Any]) -> int:
        total_steps = max(1, _safe_int(candidate.get("total_steps_estimate"), 1))
        completed_steps = _safe_int(candidate.get("completed_steps"), 0)
        return max(0, min(99, round((completed_steps / total_steps) * 100)))

    def _refresh_run_summary_locked(self, run: dict[str, Any]) -> None:
        candidates = list(run["candidates"].values())
        total_candidates = len(candidates)
        completed_candidates = sum(1 for item in candidates if item["status"] == "completed")
        failed_candidates = sum(1 for item in candidates if item["status"] == "failed")
        active_candidates = sum(1 for item in candidates if item["status"] == "running")
        average_progress = (
            round(sum(_safe_int(item.get("progress_percent")) for item in candidates) / total_candidates)
            if total_candidates
            else 0
        )

        retrieval_status = run["retrieval"]["status"]
        if run["status"] == "completed":
            average_progress = 100
        elif retrieval_status == "completed":
            average_progress = max(average_progress, 5)

        run["summary"]["total_candidates"] = total_candidates
        run["summary"]["completed_candidates"] = completed_candidates
        run["summary"]["failed_candidates"] = failed_candidates
        run["summary"]["active_candidates"] = active_candidates
        run["summary"]["overall_percent"] = average_progress

    def _trim_runs_locked(self) -> None:
        keep_ids = set(self._state["run_order"])
        stale_ids = [run_id for run_id in self._state["runs"] if run_id not in keep_ids]
        for run_id in stale_ids:
            self._state["runs"].pop(run_id, None)


STORE = MonitorStore()

_SERVER_LOCK = threading.Lock()
_SERVER_THREAD: threading.Thread | None = None
_SERVER: ThreadingHTTPServer | None = None


def start_generation_run(**kwargs: Any) -> str:
    return STORE.start_generation_run(**kwargs)


def update_run_phase(run_id: str, message: str) -> None:
    STORE.set_run_phase(run_id, message)


def mark_run_completed(
    run_id: str,
    *,
    generated_candidates: int,
    json_filename: str | None = None,
    zip_filename: str | None = None,
) -> None:
    STORE.complete_run(
        run_id,
        generated_candidates=generated_candidates,
        json_filename=json_filename,
        zip_filename=zip_filename,
    )


def mark_run_failed(run_id: str, error_message: str) -> None:
    STORE.fail_run(run_id, error_message)


def build_status_callback(run_id: str):
    def _callback(event_name: str, **payload: Any) -> None:
        STORE.handle_processor_event(run_id, event_name, **payload)

    return _callback


def get_monitor_state() -> dict[str, Any]:
    return STORE.snapshot()


class _MonitorHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._write_html(_MONITOR_PAGE_HTML)
            return
        if parsed.path == "/api/state":
            self._write_json(get_monitor_state())
            return
        if parsed.path == "/healthz":
            self._write_json({"status": "ok", "timestamp": _iso_now()})
            return
        self.send_error(404, "Not Found")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write_html(self, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _write_json(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def launch_monitor_server(host: str = "127.0.0.1", port: int = 7861) -> str | None:
    global _SERVER_THREAD, _SERVER

    with _SERVER_LOCK:
        if _SERVER_THREAD is not None and _SERVER_THREAD.is_alive():
            return f"http://{host}:{port}"

        try:
            _SERVER = ThreadingHTTPServer((host, port), _MonitorHandler)
        except OSError as exc:
            print(f"[Monitor] Failed to bind monitor server on {host}:{port}: {exc}")
            _SERVER = None
            return None

        _SERVER_THREAD = threading.Thread(
            target=_SERVER.serve_forever,
            name="paperbanana-monitor-server",
            daemon=True,
        )
        _SERVER_THREAD.start()
        print(f"[Monitor] Running on http://{host}:{port}")
        return f"http://{host}:{port}"


_MONITOR_PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PaperBanana Monitor</title>
  <style>
    :root {
      --bg: #fffaf0;
      --panel: #ffffff;
      --line: #e7dcc7;
      --text: #1f2937;
      --muted: #6b7280;
      --accent: #d97706;
      --accent-soft: #ffedd5;
      --ok: #166534;
      --warn: #92400e;
      --bad: #991b1b;
      --running: #1d4ed8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: linear-gradient(180deg, #fffbeb 0%, #fff 18%, #fff 100%);
      color: var(--text);
    }
    .shell {
      max-width: 1440px;
      margin: 0 auto;
      padding: 24px;
    }
    .hero, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 16px 32px rgba(15, 23, 42, 0.05);
    }
    .hero {
      padding: 24px;
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
      margin-bottom: 20px;
    }
    .hero h1 {
      margin: 0;
      font-size: 30px;
      letter-spacing: -0.03em;
    }
    .hero p {
      margin: 6px 0 0;
      color: var(--muted);
    }
    .badge-row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 700;
      font-size: 13px;
    }
    .grid {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 20px;
      margin-bottom: 20px;
    }
    .panel {
      padding: 18px 20px;
    }
    .panel h2 {
      margin: 0 0 14px;
      font-size: 18px;
    }
    .row {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }
    .field {
      padding: 12px;
      border-radius: 14px;
      background: #fffcf5;
      border: 1px solid var(--line);
    }
    .field label {
      display: block;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 6px;
      font-weight: 700;
    }
    .field .value {
      font-size: 14px;
      line-height: 1.5;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .field.full {
      grid-column: 1 / -1;
    }
    .progress-shell {
      margin: 14px 0 8px;
      height: 12px;
      background: #f3f4f6;
      border-radius: 999px;
      overflow: hidden;
      border: 1px solid #e5e7eb;
    }
    .progress-bar {
      height: 100%;
      background: linear-gradient(90deg, #f59e0b, #d97706);
      width: 0%;
      transition: width 0.3s ease;
    }
    .status-ok { color: var(--ok); }
    .status-warn { color: var(--warn); }
    .status-bad { color: var(--bad); }
    .status-running { color: var(--running); }
    .toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 14px;
      gap: 12px;
      flex-wrap: wrap;
    }
    select {
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: white;
      min-width: 240px;
    }
    .candidate-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }
    .candidate-card {
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 16px;
      background: #fff;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.5);
    }
    .candidate-card.running {
      border-color: #bfdbfe;
      background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
    }
    .candidate-head {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }
    .candidate-title {
      font-weight: 800;
      font-size: 16px;
    }
    .candidate-status {
      font-size: 12px;
      font-weight: 800;
      padding: 5px 10px;
      border-radius: 999px;
      background: #f3f4f6;
    }
    .detail-card {
      margin-top: 12px;
      border: 1px solid #dbeafe;
      background: #f8fbff;
      border-radius: 14px;
      padding: 12px;
    }
    .detail-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 6px;
      font-size: 12px;
      color: var(--muted);
    }
    .detail-title {
      font-weight: 800;
      color: #1e3a8a;
    }
    .subprogress-shell {
      margin: 10px 0 6px;
      height: 8px;
      background: #e5edff;
      border-radius: 999px;
      overflow: hidden;
    }
    .subprogress-bar {
      height: 100%;
      background: linear-gradient(90deg, #2563eb, #0f766e);
      width: 0%;
      transition: width 0.2s linear;
    }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-top: 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .mini-log {
      margin-top: 10px;
      display: grid;
      gap: 6px;
      font-size: 12px;
      color: #475569;
    }
    .mini-log-item {
      border-top: 1px dashed #dbeafe;
      padding-top: 6px;
    }
    .live-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .pulse-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: #16a34a;
      box-shadow: 0 0 0 rgba(22, 163, 74, 0.4);
      animation: pulse 1.2s infinite;
    }
    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0.45); }
      70% { box-shadow: 0 0 0 10px rgba(22, 163, 74, 0); }
      100% { box-shadow: 0 0 0 0 rgba(22, 163, 74, 0); }
    }
    .pill-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 10px;
    }
    .pill {
      border-radius: 999px;
      padding: 6px 10px;
      background: #fff7ed;
      border: 1px solid #fed7aa;
      color: #9a3412;
      font-size: 12px;
      font-weight: 700;
    }
    .events {
      display: grid;
      gap: 10px;
    }
    .event {
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 12px 14px;
      background: #fffdfa;
    }
    .event-meta {
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }
    .empty {
      padding: 48px 20px;
      text-align: center;
      color: var(--muted);
      border: 1px dashed var(--line);
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.75);
    }
    @media (max-width: 980px) {
      .grid {
        grid-template-columns: 1fr;
      }
      .row {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="hero">
      <div>
        <h1>PaperBanana Monitor</h1>
        <p>Live view of retrieval, planning, styling, visualization, and critic refinement.</p>
      </div>
      <div class="badge-row">
        <div class="badge" id="server-started">Server ready</div>
        <div class="badge" id="active-run-badge">No active run</div>
        <div class="badge">
          <span class="live-badge"><span class="pulse-dot"></span><span id="refresh-state">Live</span></span>
        </div>
      </div>
    </div>

    <div class="toolbar panel">
      <div>
        <strong>Observed Runs</strong>
      </div>
      <select id="run-selector"></select>
    </div>

    <div id="empty" class="empty">No runs yet. Start a generation job from app.py on port 7860.</div>

    <div id="content" style="display:none;">
      <div class="grid">
        <div class="panel">
          <h2>Current Input</h2>
          <div class="row">
            <div class="field full">
              <label>Caption</label>
              <div class="value" id="caption"></div>
            </div>
            <div class="field">
              <label>Pipeline</label>
              <div class="value" id="pipeline"></div>
            </div>
            <div class="field">
              <label>Retrieval</label>
              <div class="value" id="retrieval-setting"></div>
            </div>
            <div class="field">
              <label>Main Model</label>
              <div class="value" id="main-model"></div>
            </div>
            <div class="field">
              <label>Image Model</label>
              <div class="value" id="image-model"></div>
            </div>
            <div class="field">
              <label>Aspect Ratio</label>
              <div class="value" id="aspect-ratio"></div>
            </div>
            <div class="field">
              <label>Figure Size</label>
              <div class="value" id="figure-size"></div>
            </div>
            <div class="field">
              <label>Method Length</label>
              <div class="value" id="method-length"></div>
            </div>
            <div class="field full">
              <label>Method Preview</label>
              <div class="value" id="method-preview"></div>
            </div>
          </div>
        </div>

        <div class="panel">
          <h2>Run Summary</h2>
          <div class="field">
            <label>Status</label>
            <div class="value" id="run-status"></div>
          </div>
          <div class="progress-shell">
            <div class="progress-bar" id="overall-progress"></div>
          </div>
          <div class="row">
            <div class="field">
              <label>Current Work</label>
              <div class="value" id="current-work"></div>
            </div>
            <div class="field">
              <label>Retrieved References</label>
              <div class="value" id="retrieved-references"></div>
            </div>
            <div class="field">
              <label>Completed Candidates</label>
              <div class="value" id="completed-candidates"></div>
            </div>
            <div class="field">
              <label>Active Candidates</label>
              <div class="value" id="active-candidates"></div>
            </div>
            <div class="field">
              <label>Started</label>
              <div class="value" id="started-at"></div>
            </div>
            <div class="field">
              <label>Elapsed</label>
              <div class="value" id="elapsed-time"></div>
            </div>
            <div class="field">
              <label>Last Update</label>
              <div class="value" id="last-updated"></div>
            </div>
            <div class="field">
              <label>Finished</label>
              <div class="value" id="finished-at"></div>
            </div>
            <div class="field full">
              <label>Retrieval Status</label>
              <div class="value" id="retrieval-message"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="panel" style="margin-bottom:20px;">
        <h2>Candidate Progress</h2>
        <div id="candidate-grid" class="candidate-grid"></div>
      </div>

      <div class="panel">
        <h2>Recent Events</h2>
        <div id="events" class="events"></div>
      </div>
    </div>
  </div>

  <script>
    const runSelector = document.getElementById("run-selector");
    let selectedRunId = null;
    const REFRESH_MS = 350;

    function fmtTs(value) {
      if (!value) return "—";
      const date = new Date(value);
      if (Number.isNaN(date.getTime())) return value;
      return date.toLocaleString();
    }

    function fmtAge(value) {
      if (!value) return "—";
      const ms = Date.now() - new Date(value).getTime();
      if (!Number.isFinite(ms) || ms < 0) return "—";
      const seconds = Math.floor(ms / 1000);
      if (seconds < 60) return `${seconds}s ago`;
      const minutes = Math.floor(seconds / 60);
      if (minutes < 60) return `${minutes}m ${seconds % 60}s ago`;
      const hours = Math.floor(minutes / 60);
      return `${hours}h ${minutes % 60}m ago`;
    }

    function fmtElapsed(startedAt, finishedAt) {
      if (!startedAt) return "—";
      const endMs = finishedAt ? new Date(finishedAt).getTime() : Date.now();
      const startMs = new Date(startedAt).getTime();
      const ms = endMs - startMs;
      if (!Number.isFinite(ms) || ms < 0) return "—";
      const seconds = Math.floor(ms / 1000);
      if (seconds < 60) return `${seconds}s`;
      const minutes = Math.floor(seconds / 60);
      if (minutes < 60) return `${minutes}m ${seconds % 60}s`;
      const hours = Math.floor(minutes / 60);
      return `${hours}h ${minutes % 60}m`;
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function statusClass(value) {
      if (value === "completed") return "status-ok";
      if (value === "failed") return "status-bad";
      if (value === "running") return "status-running";
      return "status-warn";
    }

    function setText(id, value) {
      document.getElementById(id).textContent = value ?? "—";
    }

    function fmtMetric(label, value) {
      if (value === null || value === undefined || value === "") return "";
      return `<div><strong>${escapeHtml(label)}:</strong> ${escapeHtml(value)}</div>`;
    }

    function renderRunList(state) {
      const runIds = state.run_order || [];
      if (!runIds.length) {
        runSelector.innerHTML = "<option value=''>No runs yet</option>";
        runSelector.disabled = true;
        return;
      }
      runSelector.disabled = false;
      if (!selectedRunId || !state.runs[selectedRunId]) {
        selectedRunId = state.active_run_id || runIds[0];
      }
      runSelector.innerHTML = runIds.map((runId) => {
        const run = state.runs[runId];
        const caption = run?.input?.caption || "";
        const label = `${runId} · ${(caption || "Untitled").slice(0, 48)}`;
        const selected = runId === selectedRunId ? "selected" : "";
        return `<option value="${escapeHtml(runId)}" ${selected}>${escapeHtml(label)}</option>`;
      }).join("");
    }

    function renderCandidates(run) {
      const grid = document.getElementById("candidate-grid");
      const candidates = Object.values(run.candidates || {}).sort((a, b) => {
        return Number(a.candidate_id) - Number(b.candidate_id);
      });
      if (!candidates.length) {
        grid.innerHTML = "<div class='empty'>No candidate data yet.</div>";
        return;
      }
      grid.innerHTML = candidates.map((candidate) => {
        const status = candidate.status || "pending";
        const progress = candidate.progress_percent || 0;
        const live = candidate.live_detail || {};
        const livePercent = live.percent ?? null;
        const pills = (candidate.completed_stages || []).map((stage) => {
          return `<span class="pill">${escapeHtml(stage)}</span>`;
        }).join("");
        const detailMetrics = [
          fmtMetric("Kind", live.backend_kind || live.kind),
          fmtMetric("Model", live.model),
          fmtMetric("Step", live.step && live.total_steps ? `${live.step}/${live.total_steps}` : ""),
          fmtMetric("Prompt", live.prompt_chars ? `${live.prompt_chars} chars` : ""),
          fmtMetric("Refs", live.reference_count),
          fmtMetric("Image Input", live.has_image === undefined ? "" : (live.has_image ? "yes" : "no")),
          fmtMetric("GPU Alloc", live.gpu_memory_allocated_gb ? `${live.gpu_memory_allocated_gb} GB` : ""),
          fmtMetric("GPU Reserved", live.gpu_memory_reserved_gb ? `${live.gpu_memory_reserved_gb} GB` : ""),
        ].filter(Boolean).join("");
        const detailLog = (candidate.detail_log || []).slice(0, 3).map((item) => {
          const meta = [item.kind, item.model].filter(Boolean).join(" · ");
          return `<div class="mini-log-item">${meta ? `<div style="color:#94a3b8;">${escapeHtml(meta)}</div>` : ""}<div>${escapeHtml(item.message || "")}</div></div>`;
        }).join("");
        return `
          <div class="candidate-card ${status}">
            <div class="candidate-head">
              <div class="candidate-title">Candidate ${escapeHtml(candidate.candidate_id)}</div>
              <div class="candidate-status ${statusClass(status)}">${escapeHtml(status)}</div>
            </div>
            <div><strong>Current Stage:</strong> ${escapeHtml(candidate.current_stage || "—")}</div>
            <div style="margin-top:6px; color:#6b7280;">${escapeHtml(candidate.current_message || "—")}</div>
            <div class="progress-shell" style="margin-top:12px;">
              <div class="progress-bar" style="width:${progress}%;"></div>
            </div>
            <div style="font-size:12px; color:#6b7280;">${progress}% complete</div>
            <div class="detail-card">
              <div class="detail-head">
                <div class="detail-title">Live Model Activity</div>
                <div>${fmtTs(live.updated_at)} · ${fmtAge(live.updated_at)}</div>
              </div>
              <div>${escapeHtml(live.message || "Waiting for model-side activity")}</div>
              ${livePercent !== null ? `
                <div class="subprogress-shell"><div class="subprogress-bar" style="width:${livePercent}%;"></div></div>
                <div style="font-size:12px; color:#6b7280;">${escapeHtml(String(livePercent))}% of active backend task</div>
              ` : ""}
              ${detailMetrics ? `<div class="meta-grid">${detailMetrics}</div>` : ""}
              ${detailLog ? `<div class="mini-log">${detailLog}</div>` : ""}
            </div>
            <div class="pill-row">${pills || "<span class='pill'>No completed stages yet</span>"}</div>
          </div>
        `;
      }).join("");
    }

    function renderEvents(run) {
      const events = document.getElementById("events");
      const items = run.events || [];
      if (!items.length) {
        events.innerHTML = "<div class='empty'>No events yet.</div>";
        return;
      }
      events.innerHTML = items.slice(0, 50).map((event) => {
        const candidate = event.candidate_id !== null && event.candidate_id !== undefined
          ? ` · Candidate ${escapeHtml(event.candidate_id)}`
          : "";
        const stage = event.stage ? ` · ${escapeHtml(event.stage)}` : "";
        return `
          <div class="event">
            <div class="event-meta">${fmtTs(event.timestamp)} · ${event.scope}${candidate}${stage}</div>
            <div>${escapeHtml(event.message)}</div>
          </div>
        `;
      }).join("");
    }

    function renderState(state) {
      document.getElementById("server-started").textContent = `Started ${fmtTs(state.server_started_at)}`;
      const activeBadge = document.getElementById("active-run-badge");
      const activeRun = state.active_run_id ? state.runs?.[state.active_run_id] : null;
      activeBadge.textContent = activeRun
        ? `Active ${state.active_run_id} · ${fmtElapsed(activeRun.started_at, activeRun.finished_at)}`
        : "No active run";

      renderRunList(state);

      const run = state.runs?.[selectedRunId];
      const hasRun = Boolean(run);
      document.getElementById("empty").style.display = hasRun ? "none" : "block";
      document.getElementById("content").style.display = hasRun ? "block" : "none";
      if (!hasRun) return;

      setText("caption", run.input?.caption);
      setText("pipeline", run.input?.pipeline_mode);
      setText("retrieval-setting", run.input?.retrieval_setting);
      setText("main-model", run.input?.main_model_name);
      setText("image-model", run.input?.image_gen_model_name);
      setText("aspect-ratio", run.input?.aspect_ratio);
      setText("figure-size", run.input?.figure_size);
      setText("method-length", `${run.input?.method_length || 0} characters`);
      setText("method-preview", run.input?.method_preview);

      const runStatus = document.getElementById("run-status");
      runStatus.textContent = run.status;
      runStatus.className = `value ${statusClass(run.status)}`;
      setText("current-work", run.summary?.message);
      setText("retrieved-references", run.summary?.retrieved_references ?? "—");
      setText("completed-candidates", `${run.summary?.completed_candidates || 0} / ${run.summary?.total_candidates || 0}`);
      setText("active-candidates", run.summary?.active_candidates || 0);
      setText("started-at", fmtTs(run.started_at));
      setText("elapsed-time", fmtElapsed(run.started_at, run.finished_at));
      setText("last-updated", fmtAge(run.updated_at));
      setText("finished-at", fmtTs(run.finished_at));
      setText("retrieval-message", run.retrieval?.message);
      document.getElementById("overall-progress").style.width = `${run.summary?.overall_percent || 0}%`;

      renderCandidates(run);
      renderEvents(run);
    }

    async function refresh() {
      try {
        const response = await fetch("/api/state", { cache: "no-store" });
        const state = await response.json();
        renderState(state);
        setText("refresh-state", `Live · ${REFRESH_MS}ms poll`);
      } catch (error) {
        console.error("Monitor refresh failed", error);
        setText("refresh-state", "Disconnected");
      }
    }

    runSelector.addEventListener("change", (event) => {
      selectedRunId = event.target.value;
      refresh();
    });

    refresh();
    setInterval(refresh, REFRESH_MS);
  </script>
</body>
</html>
"""

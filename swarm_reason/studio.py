"""Local and LAN Conclave writing studio. Run with python -m swarm_reason.studio."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .backends import RunCancelled, default_model_for_backend, detect_default_backend
from .external_review import (
    LocalJudgeManager,
    resolve_gemini_api_key,
    resolve_gemini_review_model,
    resolve_local_judge_model,
    resolve_local_judge_url,
)
from .writing import WritingBrief

_RUN_ID_RE = re.compile(r"^[0-9a-f]{8,64}$")

PRESETS = {
    "quick": {
        "rounds": 1,
        "round_policy": "fixed",
        "min_rounds": 1,
        "max_rounds": 1,
        "swarms": 2,
        "agents": 2,
        "keep": 2,
        "steps": 4,
        "review_steps": 0,
        "review_top_k": None,
    },
    "standard": {
        "rounds": 2,
        "round_policy": "adaptive",
        "min_rounds": None,
        "max_rounds": 3,
        "swarms": 4,
        "agents": 4,
        "keep": 3,
        "steps": 8,
        "review_steps": 0,
        "review_top_k": 3,
    },
    "thorough": {
        "rounds": 2,
        "round_policy": "adaptive",
        "min_rounds": 2,
        "max_rounds": 4,
        "swarms": 4,
        "agents": 6,
        "keep": 4,
        "steps": 12,
        "review_steps": 0,
        "review_top_k": 4,
    },
    "spark": {
        "rounds": 2,
        "round_policy": "adaptive",
        "min_rounds": None,
        "max_rounds": 3,
        "swarms": 4,
        "agents": 6,
        "keep": 4,
        "steps": 24,
        "review_steps": 0,
        "review_top_k": 3,
        "latent_framing": "think",
        "latent_topology": "hybrid-relay",
        "latent_only_kv": True,
        "latent_early_stop": True,
    },
}


def read_brief(data):
    fields = {}
    for key in ("topic", "format", "audience", "style", "context", "confidential_context"):
        value = data.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"Enter text for {key}.")
        fields[key] = value.strip()
    target_words = data.get("target_words")
    if isinstance(target_words, bool) or not isinstance(target_words, int) or target_words < 1 or target_words > 10000:
        raise ValueError("Target words must be an integer between 1 and 10,000.")
    return WritingBrief(target_words=target_words, **fields)


def read_run_options(data, brief):
    preset_name = data.get("preset", "standard")
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'.")
    params = dict(PRESETS[preset_name])
    mode = data.get("mode", "latent")
    if mode not in ("latent", "mismatched-latent", "no-latent", "direct", "best-of"):
        raise ValueError("Mode must be latent, mismatched-latent, no-latent, direct, or best-of.")
    if "latent_framing" in data and data["latent_framing"] is not None:
        if data["latent_framing"] not in ("auto", "think", "user"):
            raise ValueError("latent_framing must be auto, think, or user.")
        params["latent_framing"] = data["latent_framing"]
    if "latent_topology" in data and data["latent_topology"] is not None:
        if data["latent_topology"] not in ("parallel", "hybrid-relay", "relay"):
            raise ValueError("latent_topology must be parallel, hybrid-relay, or relay.")
        params["latent_topology"] = data["latent_topology"]
    for bool_key in ("latent_only_kv", "latent_early_stop"):
        if bool_key in data and data[bool_key] is not None:
            params[bool_key] = bool(data[bool_key])
    default_reviewer = "judge" if resolve_local_judge_url() else "local"
    reviewer = data.get("reviewer") or default_reviewer
    if reviewer not in ("judge", "local", "gemini"):
        raise ValueError("Reviewer must be judge, local, or gemini.")
    if reviewer == "judge" and not resolve_local_judge_url():
        raise ValueError("Local CoT judge requires CONCLAVE_LOCAL_JUDGE_URL on the server.")
    if reviewer == "gemini" and not resolve_gemini_api_key():
        raise ValueError("External Gemini review requires GEMINI_API_KEY or CONCLAVE_GEMINI_API_KEY on the server.")
    research = bool(data.get("research", False))
    raw_research_llm = data.get("research_llm")
    if raw_research_llm in (None, "", "auto"):
        research_llm = "gemini" if (research and resolve_gemini_api_key()) else "local"
    else:
        research_llm = str(raw_research_llm).strip().lower()
    if research_llm not in ("local", "gemini", "judge"):
        raise ValueError("Research model must be gemini, local, or judge.")
    if research and research_llm == "gemini" and not resolve_gemini_api_key():
        raise ValueError("Gemini research requires GEMINI_API_KEY or CONCLAVE_GEMINI_API_KEY on the server.")
    if research and research_llm == "judge" and not resolve_local_judge_url():
        raise ValueError("Local judge research requires CONCLAVE_LOCAL_JUDGE_URL on the server.")
    raw_policy = data.get("round_policy")
    if raw_policy not in (None, ""):
        if raw_policy not in ("fixed", "adaptive"):
            raise ValueError("Round policy must be fixed or adaptive.")
        params["round_policy"] = raw_policy
    if params["round_policy"] == "fixed":
        params["min_rounds"] = None
        params["max_rounds"] = None
    else:
        for bound_key in ("min_rounds", "max_rounds"):
            if bound_key in data and data[bound_key] is not None:
                val = data[bound_key]
                if isinstance(val, bool) or not isinstance(val, int) or val < 1 or val > 6:
                    raise ValueError(f"{bound_key} must be an integer between 1 and 6.")
                params[bound_key] = val
        if (
            params["min_rounds"] is not None
            and params["max_rounds"] is not None
            and params["max_rounds"] < params["min_rounds"]
        ):
            raise ValueError("max_rounds must be at least min_rounds.")
    if "time_budget_s" in data and data["time_budget_s"] is not None:
        tb = data["time_budget_s"]
        if isinstance(tb, bool) or not isinstance(tb, (int, float)) or tb <= 0:
            raise ValueError("time_budget_s must be a positive number.")
        params["time_budget_s"] = float(tb)
    params["mode"] = mode
    params["reviewer"] = reviewer
    if reviewer == "judge":
        params["review_model"] = resolve_local_judge_model(data.get("review_model"))
    elif reviewer == "gemini":
        params["review_model"] = resolve_gemini_review_model(data.get("review_model"))
    params["research"] = research
    params["research_llm"] = research_llm
    if research and research_llm == "gemini":
        params["research_model"] = resolve_gemini_review_model(data.get("research_model"))
    elif research and research_llm == "judge":
        params["research_model"] = resolve_local_judge_model(data.get("research_model"))
    params["review_feedback"] = bool(data.get("review_feedback", True))
    multi_round_possible = (
        (params["round_policy"] == "adaptive" and (params["max_rounds"] is None or params["max_rounds"] > 1))
        or params["rounds"] > 1
    )
    default_synthesis = multi_round_possible and reviewer == "local" and mode in ("latent", "mismatched-latent", "no-latent")
    params["review_synthesis"] = bool(data.get("review_synthesis", default_synthesis))
    params["max_tokens"] = brief.generation_budget
    return params


def editorial_note(solver, brief, result, options, *, stop_event=None):
    winner = next(candidate for candidate in result.candidates if candidate.id == result.winner)
    parents = [c for c in result.candidates if c.id in winner.parents]
    win_scores = {c.id: 0.0 for c in result.candidates}
    for comp in result.comparisons:
        m = comp.get("margin", 0.0)
        win_scores[comp["first"]] = win_scores.get(comp["first"], 0.0) + (1.0 if m > 0 else -1.0)
        win_scores[comp["second"]] = win_scores.get(comp["second"], 0.0) + (-1.0 if m > 0 else 1.0)
    others = [c for c in result.candidates if c.id != winner.id]
    runner_up = max(others, key=lambda c: win_scores.get(c.id, 0.0)) if others else None

    prompt_parts = [
        f"Writing brief\n{brief.render()}",
        f"Selected manuscript (Draft {winner.id + 1}, round {winner.round}, strategy {winner.strategy})\n{winner.text}",
    ]
    if parents:
        for p in parents:
            prompt_parts.append(f"Earlier parent draft (Draft {p.id + 1}, round {p.round}):\n{p.text[:1500]}")
    if runner_up and runner_up.id not in winner.parents:
        prompt_parts.append(
            f"Strongest alternative draft (Draft {runner_up.id + 1}, round {runner_up.round}):\n{runner_up.text[:1500]}"
        )
    if result.evidence_snapshots:
        findings = [
            f"{snap.get('claim', '')}: {snap['finding']}"
            for snap in result.evidence_snapshots
            if snap.get("finding")
        ]
        if findings:
            prompt_parts.append("Verified public research findings:\n" + "\n".join(f"- {f}" for f in findings[:4]))
        gaps = [g for snap in result.evidence_snapshots for g in snap.get("gaps", [])]
        if gaps:
            prompt_parts.append("Evidence gaps recorded: " + "; ".join(gaps))

    prompt_parts.append(
        "Write two concise editorial notes for the author (under 110 words total). "
        "First, name one concrete editorial choice or revision that strengthened the selected manuscript "
        "for its intended audience. Second, identify one unresolved question, evidence gap, or concrete "
        "improvement the author should check before publishing. Ground every claim in the text."
    )
    prompt = "\n\n".join(prompt_parts)
    prefix, suffix = solver.chat_template_parts()
    kwargs = {"instruction": prefix + prompt}
    if stop_event is not None:
        kwargs["stop_event"] = stop_event
    text, _, _, _ = solver.answer(
        [],
        suffix,
        replace(options, temperature=0.0, max_tokens=280),
        **kwargs,
    )
    return text.strip() or None


def _worker_loop(cmd_reader, evt_writer, stop_event, model, cache_dir, backend, micro_batch_size):
    """Persistent warm worker: loads the model once, supports cooperative Stop without unloading."""
    judge_manager = LocalJudgeManager.from_env(log_path=Path(cache_dir).parent / "judge.log")

    def _on_sigterm(_signum, _frame):
        try:
            judge_manager.stop()
        finally:
            raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        pass
    with cmd_reader, evt_writer:
        try:
            try:
                from .solver import Options, Solver

                evt_writer.send(("status", "Loading the writing model"))
                solver = Solver(
                    model,
                    cache_dir,
                    backend=backend,
                    micro_batch_size=micro_batch_size,
                )
                evt_writer.send((
                    "ready",
                    {
                        "backend": solver.backend_name,
                        "model": solver.model_id,
                        "context": solver.context,
                    },
                ))
            except Exception as exc:
                evt_writer.send(("fatal", str(exc) or type(exc).__name__))
                return

            while True:
                try:
                    cmd = cmd_reader.recv()
                except (EOFError, OSError):
                    break
                if cmd is None or cmd[0] == "shutdown":
                    break
                if cmd[0] != "run":
                    continue
                _, run_id, brief, opt_dict = cmd
                try:
                    options = Options(**opt_dict)
                    progress = lambda message: evt_writer.send(("progress", run_id, message))
                    activity = lambda event: evt_writer.send(("activity", run_id, event))
                    if options.reviewer == "judge" or (options.research and options.research_llm == "judge"):
                        if getattr(solver, "backend", None) is not None:
                            solver.backend.clear_cache()
                        judge_manager.ensure_running(on_progress=progress, stop_event=stop_event)
                    else:
                        # Do not load (and unload if previously loaded) the decision model when Gemini or self-review is selected.
                        judge_manager.stop()
                    result = solver.solve(brief, options, on_progress=progress, on_activity=activity, stop_event=stop_event)
                    # Deliver manuscript immediately so the user can start reading while notes finish.
                    evt_writer.send(("manuscript", run_id, asdict(result)))
                    progress("Writing editorial notes")
                    notes = editorial_note(solver, brief, result, options, stop_event=stop_event)
                    evt_writer.send(("notes", run_id, notes))
                except RunCancelled:
                    if getattr(solver, "backend", None) is not None:
                        solver.backend.clear_cache()
                    evt_writer.send(("stopped", run_id))
                except Exception as exc:
                    evt_writer.send(("error", run_id, str(exc) or type(exc).__name__))
        finally:
            judge_manager.stop()


def _summarize_run(run_id, payload, created_at=None):
    brief = (payload.get("configuration") or {}).get("writing_brief") or {}
    winner_id = payload.get("winner")
    winner = next((c for c in payload.get("candidates", []) if c.get("id") == winner_id), {})
    return {
        "id": run_id,
        "created_at": created_at or payload.get("created_at", ""),
        "format": brief.get("format", "Manuscript"),
        "topic": (brief.get("topic") or "")[:90],
        "body_words": winner.get("body_words"),
        "target_words": brief.get("target_words"),
        "seconds": round(float(payload.get("seconds", 0.0)), 1),
    }


class Studio:
    """Warm persistent model worker and persisted run history for Conclave Studio."""

    def __init__(
        self,
        model=None,
        cache_dir=".swarm-cache",
        *,
        backend="auto",
        micro_batch_size=4,
        runs_dir=".conclave-runs",
        preload=False,
    ):
        self.backend_arg = backend
        self.backend_name = detect_default_backend().upper() if backend == "auto" else backend.upper()
        self.model = model or default_model_for_backend(backend)
        self.cache_dir = cache_dir
        self.micro_batch_size = micro_batch_size
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.Lock()
        self.process = None
        self._cmd_writer = None
        self._stop_event = None
        self.worker_status = "idle"
        self.worker_error = None
        self.run = None
        self._activity = []
        self._started = 0.0
        self.result_id = None
        self.result_revision = 0
        self.result = None
        self._history = self._load_history()
        if self._history:
            latest_id = self._history[0]["id"]
            loaded = self._read_saved_run(latest_id)
            if loaded is not None:
                self.result_id = latest_id
                self.result_revision = 1
                self.result = loaded

        if preload:
            with self.lock:
                self._spawn_worker_locked()

    def _load_history(self):
        entries = []
        for path in sorted(self.runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
            rid = path.stem
            if not _RUN_ID_RE.fullmatch(rid):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entries.append(_summarize_run(rid, data))
            except Exception:
                continue
        return entries

    def _save_run(self, run_id, payload):
        created = payload.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
        stamped = {**payload, "created_at": created}
        target = self.runs_dir / f"{run_id}.json"
        tmp = self.runs_dir / f".{run_id}.tmp"
        tmp.write_text(json.dumps(stamped, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        return stamped

    def _read_saved_run(self, run_id):
        if not run_id or not _RUN_ID_RE.fullmatch(run_id):
            return None
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _spawn_worker_locked(self):
        ctx = multiprocessing.get_context("spawn")
        cmd_reader, cmd_writer = ctx.Pipe(duplex=False)
        evt_reader, evt_writer = ctx.Pipe(duplex=False)
        stop_event = ctx.Event()
        process = ctx.Process(
            target=_worker_loop,
            args=(cmd_reader, evt_writer, stop_event, self.model, self.cache_dir, self.backend_arg, self.micro_batch_size),
            daemon=True,
        )
        try:
            process.start()
        except Exception:
            cmd_reader.close()
            cmd_writer.close()
            evt_reader.close()
            evt_writer.close()
            raise
        finally:
            cmd_reader.close()
            evt_writer.close()

        self.process = process
        self._cmd_writer = cmd_writer
        self._stop_event = stop_event
        self.worker_status = "loading"
        self.worker_error = None
        threading.Thread(target=self._monitor_worker, args=(evt_reader, process), daemon=True).start()

    def _monitor_worker(self, evt_reader, process):
        fatal_error = None
        try:
            with evt_reader:
                while True:
                    msg = evt_reader.recv()
                    kind = msg[0]
                    if kind == "status":
                        with self.lock:
                            if self.process is process and self.run and self.run["status"] == "running":
                                self.run["progress"] = msg[1]
                    elif kind == "ready":
                        info = msg[1]
                        with self.lock:
                            if self.process is process:
                                self.worker_status = "ready"
                                self.backend_name = info.get("backend", self.backend_name)
                                self.model = info.get("model", self.model)
                    elif kind == "progress":
                        _, run_id, text = msg
                        with self.lock:
                            if self.run and self.run["id"] == run_id and self.run["status"] == "running":
                                self.run["progress"] = text
                    elif kind == "activity":
                        _, run_id, event = msg
                        with self.lock:
                            if self.run and self.run["id"] == run_id and self.run["status"] in ("running", "stopping"):
                                self._record_locked(event)
                    elif kind == "manuscript":
                        _, run_id, payload = msg
                        with self.lock:
                            if not self.run or self.run["id"] != run_id:
                                continue
                            self._record_locked({"kind": "notes"})
                            activity = list(self._activity)
                        saved = self._save_run(run_id, {**payload, "editorial_note": None, "activity": activity})
                        summary = _summarize_run(run_id, saved)
                        with self.lock:
                            if self.run and self.run["id"] == run_id and self.run["status"] in ("running", "stopping"):
                                self.result_id = run_id
                                self.result = saved
                                self.result_revision += 1
                                self._history = [summary, *(h for h in self._history if h["id"] != run_id)][:30]
                    elif kind == "notes":
                        _, run_id, notes = msg
                        with self.lock:
                            current = self.result if self.result_id == run_id else None
                            if current is not None and self.run and self.run["id"] == run_id:
                                self._record_locked({"kind": "complete"})
                                current = {**current, "activity": list(self._activity)}
                        if current is not None:
                            updated = self._save_run(run_id, {**current, "editorial_note": notes})
                            with self.lock:
                                if self.result_id == run_id:
                                    self.result = updated
                                    self.result_revision += 1
                                if self.run and self.run["id"] == run_id:
                                    self.run["status"] = "complete"
                                    self.run["progress"] = "Manuscript ready."
                    elif kind == "stopped":
                        _, run_id = msg
                        with self.lock:
                            if self.run and self.run["id"] == run_id:
                                self._record_locked({"kind": "stopped"})
                                self.run["status"] = "stopped"
                                self.run["progress"] = "Run stopped (model kept warm)."
                            if self._stop_event is not None:
                                self._stop_event.clear()
                    elif kind == "error":
                        _, run_id, err = msg
                        with self.lock:
                            if self.run and self.run["id"] == run_id:
                                self._record_locked({"kind": "failed", "message": err})
                                self.run.update(status="failed", error=err)
                    elif kind == "fatal":
                        fatal_error = msg[1]
        except (EOFError, OSError):
            pass
        finally:
            # Shutdown and the stop watchdog can still hold this Process. Joining it
            # reaps the worker; its finalizer releases the handles after all users finish.
            process.join(timeout=5.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=2.0)
            with self.lock:
                if self.process is process:
                    if self._cmd_writer is not None:
                        try:
                            self._cmd_writer.close()
                        except Exception:
                            pass
                        self._cmd_writer = None
                    self._stop_event = None
                    self.process = None
                    self.worker_status = "idle"
                    if self.run and self.run["status"] == "stopping":
                        self._record_locked({"kind": "stopped"})
                        self.run["status"] = "stopped"
                    elif self.run and self.run["status"] == "running":
                        self.run.update(
                            status="failed",
                            error=fatal_error
                            or f"The model worker exited with code {process.exitcode}. Check the studio terminal.",
                        )
                        self._record_locked({"kind": "failed", "message": self.run["error"]})
                    elif fatal_error:
                        self.worker_error = fatal_error

    def _record_locked(self, event):
        self._activity.append({**event, "at": round(time.monotonic() - self._started, 3)})

    def state(self, activity_run=None, after=None):
        with self.lock:
            journal = {}
            if after is not None and self.run:
                start = after if activity_run == self.run["id"] and after <= len(self._activity) else 0
                elapsed = self._activity[-1]["at"]
                if self.run["status"] in ("running", "stopping"):
                    elapsed = max(elapsed, round(time.monotonic() - self._started, 3))
                journal["activity"] = {"start": start, "events": self._activity[start:], "elapsed": elapsed}
            return {
                **journal,
                "backend": self.backend_name,
                "model": self.model,
                "local_judge_available": bool(resolve_local_judge_url()),
                "local_judge_model": resolve_local_judge_model(),
                "gemini_review_available": bool(resolve_gemini_api_key()),
                "gemini_review_model": resolve_gemini_review_model(),
                "worker_status": self.worker_status,
                "worker_error": self.worker_error,
                "run": self.run.copy() if self.run else None,
                "result_id": self.result_id,
                "result_revision": self.result_revision,
                "history": list(self._history),
            }

    def start(self, brief, opt_dict=None, *, ui_options=None):
        with self.lock:
            if self.run and self.run["status"] in ("running", "stopping"):
                raise RuntimeError("A draft is already in progress.")
            if self.process is None or not self.process.is_alive():
                self._spawn_worker_locked()
            if self._stop_event is not None:
                self._stop_event.clear()
            run_id = uuid4().hex
            initial_progress = (
                "Loading the writing model" if self.worker_status != "ready" else "Preparing the brief"
            )
            brief_view = asdict(brief)
            if ui_options:
                brief_view.update(ui_options)
            self._started = time.monotonic()
            self._activity = [{"at": 0, "kind": "start", "message": initial_progress}]
            self.result = None
            self.result_id = None
            self.result_revision += 1
            self.run = {
                "id": run_id,
                "brief": brief_view,
                "status": "running",
                "progress": initial_progress,
            }
            options = dict(opt_dict) if opt_dict is not None else {"max_tokens": brief.generation_budget}
            options.setdefault("seed", int(run_id[-8:], 16))
            try:
                self._cmd_writer.send(("run", run_id, brief, options))
            except Exception as exc:
                self.run.update(status="failed", error=f"Could not dispatch run to worker: {exc}")
                self._record_locked({"kind": "failed", "message": self.run["error"]})
                raise RuntimeError("The model worker disconnected. Try again.") from exc
            return run_id

    def stop(self, run_id):
        with self.lock:
            if self.run is None or self.run["id"] != run_id or self.run["status"] != "running":
                raise RuntimeError("This run is no longer active.")
            self.run["status"] = "stopping"
            self._record_locked({"kind": "stopping"})
            ev = self._stop_event
            proc = self.process
            # Prefer cooperative stop so the preloaded model stays warm; set under lock so it cannot
            # race with a subsequent start() clearing _stop_event.
            if ev is not None:
                ev.set()

        def _watchdog():
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self.lock:
                    if not self.run or self.run["id"] != run_id or self.run["status"] != "stopping":
                        return
                time.sleep(0.15)
            with self.lock:
                if not self.run or self.run["id"] != run_id or self.run["status"] != "stopping":
                    return
                if self.process is not proc:
                    return
            if proc is not None and proc.is_alive():
                proc.terminate()
                proc.join(timeout=4.0)
                if proc.is_alive():
                    proc.kill()

        threading.Thread(target=_watchdog, daemon=True).start()

    def shutdown(self):
        with self.lock:
            proc = self.process
            writer = self._cmd_writer
            ev = self._stop_event
            if ev is not None:
                ev.set()
        if writer is not None:
            try:
                writer.send(("shutdown",))
            except Exception:
                pass
        if proc is not None and proc.is_alive():
            # Give the warm worker a chance to exit cleanly and stop any managed llama-server child.
            proc.join(timeout=4.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3.0)
            if proc.is_alive():
                proc.kill()

    def manuscript(self, run_id):
        with self.lock:
            if run_id == self.result_id and self.result is not None:
                return self.result
        return self._read_saved_run(run_id)


ASSETS = {
    "/pair-review.js": ("pair-review.js", "text/javascript"),
    "/room-inspector.js": ("room-inspector.js", "text/javascript"),
    "/room-search-history.js": ("room-search-history.js", "text/javascript"),
    "/": ("index.html", "text/html"),
    "/studio.css": ("studio.css", "text/css"),
    "/studio.js": ("studio.js", "text/javascript"),
    "/swarm-room.js": ("swarm-room.js", "text/javascript"),
    "/swarm-room.css": ("swarm-room.css", "text/css"),
}


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence routine 200 /api/state polls so studio.log stays clean.
        if len(args) >= 2 and str(args[0]).startswith("GET /api/state") and str(args[1]) == "200":
            return
        super().log_message(format, *args)

    def reply(self, status, body, mime="application/json"):
        if mime == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def local_request(self):
        port = self.server.server_port
        bind_host = self.server.server_address[0]
        host = self.headers.get("Host") or ""
        origin = self.headers.get("Origin")
        if bind_host in ("127.0.0.1", "localhost"):
            allowed_hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
            if host not in allowed_hosts:
                self.reply(403, {"error": "Open the studio at its local address."})
                return False
        else:
            if not host.endswith(f":{port}") and port not in (80, 443):
                self.reply(403, {"error": "Invalid Host header for studio port."})
                return False
        if origin is not None and origin not in (f"http://{host}", f"https://{host}"):
            self.reply(403, {"error": "Cross-origin requests are not allowed."})
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path in ASSETS:
            name, mime = ASSETS[path]
            body = files("swarm_reason").joinpath("web", name).read_bytes()
            return self.reply(200, body, mime)
        if path == "/api/state":
            query = parse_qs(urlsplit(self.path).query)
            if "after" not in query:
                return self.reply(200, self.server.studio.state())
            try:
                after = int(query["after"][0])
                if after < 0:
                    raise ValueError
            except ValueError:
                return self.reply(400, {"error": "Invalid activity cursor."})
            return self.reply(200, self.server.studio.state(query.get("run", [None])[0], after))
        if path.startswith("/api/result/"):
            result = self.server.studio.manuscript(path.removeprefix("/api/result/"))
            if result is not None:
                return self.reply(200, result)
        self.reply(404, {"error": "This item is unavailable."})

    def do_POST(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path not in ("/api/runs", "/api/stop"):
            return self.reply(404, {"error": "Unknown action."})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Send the brief as JSON."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length < 1 or length > 256 * 1024:
                raise ValueError("The request must be between 1 byte and 256 KiB.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected an object.")
            if path == "/api/runs":
                brief = read_brief(data)
                opts = read_run_options(data, brief)
                ui_opts = {
                    "preset": data.get("preset", "standard"),
                    "mode": opts["mode"],
                    "reviewer": opts["reviewer"],
                    "research": opts["research"],
                    "research_llm": opts["research_llm"],
                }
                return self.reply(202, {"id": self.server.studio.start(brief, opts, ui_options=ui_opts)})
            self.server.studio.stop(data.get("id"))
            self.reply(202, {"status": "stopping"})
        except ValueError as exc:
            self.reply(400, {"error": str(exc)})
        except RuntimeError as exc:
            self.reply(409, {"error": str(exc)})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the Conclave writing studio.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (use 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--cache-dir", default=".swarm-cache")
    parser.add_argument("--runs-dir", default=".conclave-runs")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--preload", action="store_true", help="load the model immediately at server startup")
    parser.add_argument("--searxng-url", default=None, help="base URL of SearXNG instance for web research (empty string disables SearXNG)")
    parser.add_argument("--local-judge-url", default=None, help="base URL of a local OpenAI-compatible CoT judge server (e.g. http://127.0.0.1:8768)")
    parser.add_argument("--local-judge-model", default=None, help="model ID for the local CoT judge server (default: gemma-4-31b-qat)")
    parser.add_argument("--local-judge-model-path", default=None, help="GGUF path for on-demand local CoT judge spawning (not loaded unless local judge is selected)")
    parser.add_argument("--local-judge-bin", default=None, help="path to llama-server binary for on-demand local CoT judge spawning")
    parser.add_argument("--local-judge-parallel", type=int, default=None, help="parallel review slots for on-demand local CoT judge (default: 2)")
    parser.add_argument("--review-model", default=None, help="external Gemini model ID for Gemini pairwise review (default: gemini-4-neon)")
    args = parser.parse_args(argv)
    if args.searxng_url is not None:
        os.environ["CONCLAVE_SEARXNG_URL"] = args.searxng_url
    if args.local_judge_url is not None:
        os.environ["CONCLAVE_LOCAL_JUDGE_URL"] = args.local_judge_url
    if args.local_judge_model is not None:
        os.environ["CONCLAVE_LOCAL_JUDGE_MODEL"] = args.local_judge_model
    if args.local_judge_model_path is not None:
        os.environ["CONCLAVE_LOCAL_JUDGE_MODEL_PATH"] = args.local_judge_model_path
    if args.local_judge_bin is not None:
        os.environ["CONCLAVE_LOCAL_JUDGE_BIN"] = args.local_judge_bin
    if args.local_judge_parallel is not None:
        os.environ["CONCLAVE_LOCAL_JUDGE_PARALLEL"] = str(args.local_judge_parallel)
    if args.review_model is not None:
        os.environ["CONCLAVE_GEMINI_REVIEW_MODEL"] = args.review_model
    with ThreadingHTTPServer((args.host, args.port), StudioHandler) as server:
        studio = server.studio = Studio(
            args.model,
            args.cache_dir,
            backend=args.backend,
            micro_batch_size=args.micro_batch,
            runs_dir=args.runs_dir,
            preload=args.preload,
        )
        display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        print(
            f"Conclave writing studio  http://{display_host}:{server.server_port} "
            f"(bind={args.host}, backend={studio.backend_name}, model={studio.model})",
            flush=True,
        )
        def _handle_sigterm(_signum, _frame):
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            studio.shutdown()


if __name__ == "__main__":
    main()

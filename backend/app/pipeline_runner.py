"""Pipeline status (from reports/pipeline_status.json) and on-demand `dvc repro` execution."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
import threading
from datetime import datetime, timezone

from ml import config
from ml.pipeline_status import STAGES, log_path, read_status

RUN_LOG = config.LOGS_DIR / "dvc_repro.log"
_state = {"running": False, "started_at": None, "finished_at": None, "return_code": None, "force": False}
_lock = threading.Lock()


def _env() -> dict:
    """Environment for DVC: the venv's Scripts dir first so `python` in dvc.yaml is this interpreter."""
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dvc_status() -> dict:
    """`dvc status` tells whether stage outputs are up to date with code/data/params."""
    try:
        res = subprocess.run([sys.executable, "-m", "dvc", "status", "--json"], cwd=config.ROOT,
                             capture_output=True, text=True, timeout=120, env=_env())
        if res.returncode != 0:
            return {"available": False, "error": res.stderr.strip()[-500:]}
        import json
        data = json.loads(res.stdout or "{}")
        return {"available": True, "up_to_date": not data, "changed_stages": sorted(data.keys())}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}


def status(check_dvc: bool = False) -> dict:
    recorded = read_status()
    stages = []
    for s in STAGES:
        entry = recorded.get(s["key"], {})
        stages.append({"key": s["key"], "name": s["name"], "status": entry.get("status", "never_run"),
                       "started_at": entry.get("started_at"), "finished_at": entry.get("finished_at"),
                       "duration_seconds": entry.get("duration_seconds"), "error": entry.get("error"),
                       "log_available": log_path(s["key"]).exists(),
                       **{k: entry[k] for k in ("model_source", "model_version", "model_name") if k in entry}})
    out = {"stages": stages, "run": dict(_state), "dvc": dvc_status() if check_dvc else None}
    statuses = {s["status"] for s in stages}
    out["overall"] = ("running" if "running" in statuses or _state["running"] else
                      "failed" if "failed" in statuses else
                      "never_run" if statuses == {"never_run"} else
                      "success" if statuses == {"success"} else "partial")
    return out


def read_log(stage: str, tail: int = 400) -> str | None:
    path = RUN_LOG if stage == "dvc_repro" else log_path(stage)
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail:])


def start_run(force: bool, on_finish) -> bool:
    with _lock:
        if _state["running"]:
            return False
        _state.update(running=True, started_at=_now(), finished_at=None, return_code=None, force=force)

    def worker():
        config.ensure_dirs()
        cmd = [sys.executable, "-m", "dvc", "repro"] + (["--force"] if force else [])
        with open(RUN_LOG, "w", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(cmd[2:])}\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=config.ROOT, stdout=fh, stderr=subprocess.STDOUT, text=True, env=_env())
        _state.update(running=False, finished_at=_now(), return_code=proc.returncode)
        if proc.returncode == 0:
            on_finish()

    threading.Thread(target=worker, daemon=True).start()
    return True

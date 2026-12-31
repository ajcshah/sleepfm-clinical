"""Local HTTP web server and job manager for SleepFM-Clinical Web GUI.

Uses Python standard library only (no Flask/FastAPI required) for maximum
compatibility on Windows Python 3.10-3.14.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import mimetypes
import os
import re
import shutil
import socket
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from .pipeline import REPO_ROOT, SleepFMEngine, build_batch_dataset

STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = REPO_ROOT / "webapp_runs"
UPLOADS_DIR = RUNS_DIR / "_uploads"


def _sanitize_name(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "recording"


def _parse_demographics_csv(csv_text: str) -> Dict[str, Dict[str, Any]]:
    """Parse a demographics CSV with columns like Study ID / subject_id, age, gender/sex."""
    mapping: Dict[str, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        return mapping
    fields = {f.strip().lower(): f for f in reader.fieldnames if f}
    id_col = (
        fields.get("study id")
        or fields.get("study_id")
        or fields.get("subject_id")
        or fields.get("id")
        or fields.get("filename")
        or reader.fieldnames[0]
    )
    age_col = fields.get("age") or fields.get("age_years")
    sex_col = fields.get("gender") or fields.get("sex")

    for row in reader:
        raw_id = (row.get(id_col) or "").strip()
        if not raw_id:
            continue
        stem = Path(raw_id).stem
        entry: Dict[str, Any] = {}
        if age_col and row.get(age_col) not in (None, ""):
            try:
                entry["age"] = float(str(row[age_col]).strip())
            except ValueError:
                pass
        if sex_col and row.get(sex_col) not in (None, ""):
            entry["sex"] = str(row[sex_col]).strip()
        mapping[raw_id] = entry
        mapping[stem] = entry
    return mapping


class JobManager:
    """Manages single-file and batch SleepFM inference jobs in background threads."""

    def __init__(self, engine: SleepFMEngine, runs_dir: Path = RUNS_DIR):
        self.engine = engine
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _new_job_id(self, prefix: str) -> str:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        short = uuid.uuid4().hex[:6]
        return f"{prefix}_{stamp}_{short}"

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return json.loads(json.dumps(job))
        # Fall back to saved metadata on disk
        meta_path = self.runs_dir / job_id / "job_meta.json"
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def list_runs(self) -> List[Dict[str, Any]]:
        runs: List[Dict[str, Any]] = []
        seen = set()
        with self._lock:
            for jid, j in self._jobs.items():
                seen.add(jid)
                runs.append(
                    {
                        "job_id": jid,
                        "mode": j.get("mode"),
                        "status": j.get("status"),
                        "created_at": j.get("created_at"),
                        "title": j.get("title"),
                        "progress": j.get("progress", 0.0),
                        "message": j.get("message", ""),
                    }
                )
        for child in sorted(self.runs_dir.iterdir(), reverse=True):
            if not child.is_dir() or child.name.startswith("_") or child.name in seen:
                continue
            meta_path = child / "job_meta.json"
            if not meta_path.is_file():
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    j = json.load(f)
                runs.append(
                    {
                        "job_id": j.get("job_id", child.name),
                        "mode": j.get("mode"),
                        "status": j.get("status"),
                        "created_at": j.get("created_at"),
                        "title": j.get("title"),
                        "progress": j.get("progress", 1.0),
                        "message": j.get("message", ""),
                    }
                )
            except Exception:
                continue
        runs.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        return runs[:50]

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.update(updates)
            snapshot = json.loads(json.dumps(job))
        meta_path = self.runs_dir / job_id / "job_meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)

    def start_single_job(
        self,
        input_path: Path,
        original_name: str,
        age_years: float = 55.0,
        sex: str = "female",
        run_sleep_staging: bool = True,
        run_disease_prediction: bool = True,
        keep_embeddings: bool = True,
        channel_overrides: Optional[Dict[str, str]] = None,
    ) -> str:
        job_id = self._new_job_id("single")
        job_dir = self.runs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.datetime.now().isoformat(timespec="seconds")

        job_state = {
            "job_id": job_id,
            "mode": "single",
            "title": original_name,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "message": "Queued for SleepFM analysis...",
            "created_at": now,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job_state
        self._update_job(job_id)

        def _worker() -> None:
            def _cb(stage: str, prog: float, msg: str) -> None:
                self._update_job(job_id, status="running", stage=stage, progress=round(prog, 3), message=msg)

            try:
                _cb("starting", 0.02, f"Starting analysis of {original_name}...")
                summary = self.engine.analyze_file(
                    input_path=input_path,
                    output_dir=job_dir,
                    subject_id=Path(_sanitize_name(original_name)).stem,
                    age_years=age_years,
                    sex=sex,
                    run_sleep_staging=run_sleep_staging,
                    run_disease_prediction=run_disease_prediction,
                    keep_embeddings=keep_embeddings,
                    channel_overrides=channel_overrides,
                    progress=_cb,
                )
                self._update_job(
                    job_id,
                    status="completed",
                    stage="done",
                    progress=1.0,
                    message=f"Finished in {summary['elapsed_sec']}s.",
                    result=summary,
                )
            except Exception as exc:
                self._update_job(
                    job_id,
                    status="failed",
                    stage="error",
                    message=str(exc),
                    error=traceback.format_exc(),
                )

        threading.Thread(target=_worker, daemon=True).start()
        return job_id

    def start_batch_job(
        self,
        files: List[Dict[str, str]],
        default_age: float = 55.0,
        default_sex: str = "female",
        demographics_csv_text: str = "",
        run_sleep_staging: bool = True,
        run_disease_prediction: bool = True,
        keep_embeddings: bool = False,
    ) -> str:
        job_id = self._new_job_id("batch")
        job_dir = self.runs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.datetime.now().isoformat(timespec="seconds")
        demo_map = _parse_demographics_csv(demographics_csv_text) if demographics_csv_text.strip() else {}

        file_statuses = [
            {
                "index": idx,
                "filename": item["name"],
                "subject_id": Path(_sanitize_name(item["name"])).stem,
                "status": "pending",
                "message": "Waiting...",
                "elapsed_sec": None,
                "tst_min": None,
                "sleep_efficiency_pct": None,
                "present_modalities": [],
            }
            for idx, item in enumerate(files)
        ]

        job_state = {
            "job_id": job_id,
            "mode": "batch",
            "title": f"Batch ({len(files)} files)",
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "message": f"Queued {len(files)} recordings...",
            "created_at": now,
            "total_files": len(files),
            "completed_files": 0,
            "failed_files": 0,
            "files": file_statuses,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job_state
        self._update_job(job_id)

        def _worker() -> None:
            results: List[Dict[str, Any]] = []
            completed = 0
            failed = 0
            total = max(len(files), 1)

            try:
                for idx, item in enumerate(files):
                    fpath = Path(item["path"])
                    orig_name = item["name"]
                    sid = Path(_sanitize_name(orig_name)).stem
                    sub_dir = job_dir / "recordings" / sid
                    sub_dir.mkdir(parents=True, exist_ok=True)

                    demo = demo_map.get(orig_name) or demo_map.get(sid) or {}
                    age_val = float(demo.get("age", default_age))
                    sex_val = str(demo.get("sex", default_sex))

                    file_statuses[idx]["status"] = "running"
                    file_statuses[idx]["message"] = "Analyzing..."
                    self._update_job(
                        job_id,
                        status="running",
                        stage=f"file_{idx + 1}_of_{total}",
                        progress=round(idx / total, 3),
                        message=f"Analyzing {idx + 1}/{total}: {orig_name}",
                        files=file_statuses,
                    )

                    def _sub_cb(stage: str, frac: float, msg: str, _idx: int = idx) -> None:
                        file_statuses[_idx]["message"] = msg
                        overall = (_idx + frac) / total
                        self._update_job(
                            job_id,
                            status="running",
                            progress=round(min(overall, 0.99), 3),
                            message=f"[{_idx + 1}/{total}] {orig_name}: {msg}",
                            files=file_statuses,
                        )

                    try:
                        summary = self.engine.analyze_file(
                            input_path=fpath,
                            output_dir=sub_dir,
                            subject_id=sid,
                            age_years=age_val,
                            sex=sex_val,
                            run_sleep_staging=run_sleep_staging,
                            run_disease_prediction=run_disease_prediction,
                            keep_embeddings=keep_embeddings,
                            progress=_sub_cb,
                        )
                        summary["status"] = "ok"
                        summary["_sub_dir"] = str(sub_dir)
                        results.append(summary)
                        completed += 1

                        st_metrics = (summary.get("sleep_staging") or {}).get("metrics") or {}
                        file_statuses[idx].update(
                            {
                                "status": "completed",
                                "message": f"Done in {summary['elapsed_sec']}s",
                                "elapsed_sec": summary["elapsed_sec"],
                                "tst_min": st_metrics.get("total_sleep_time_min"),
                                "sleep_efficiency_pct": st_metrics.get("sleep_efficiency_pct"),
                                "present_modalities": summary["recording"]["present_modalities"],
                            }
                        )
                    except Exception as file_exc:
                        failed += 1
                        results.append(
                            {
                                "subject_id": sid,
                                "source_filename": orig_name,
                                "status": "failed",
                                "error": str(file_exc),
                            }
                        )
                        file_statuses[idx].update(
                            {
                                "status": "failed",
                                "message": str(file_exc),
                            }
                        )

                    self._update_job(
                        job_id,
                        completed_files=completed,
                        failed_files=failed,
                        files=file_statuses,
                    )

                self._update_job(job_id, message="Building aggregated batch dataset and ZIP bundle...")
                batch_data = build_batch_dataset(job_dir, results)
                # Strip internal _sub_dir before saving to JSON
                clean_result = {
                    "total_files": len(files),
                    "completed_files": completed,
                    "failed_files": failed,
                    "rows": batch_data["rows"],
                    "downloads": batch_data["downloads"],
                }
                self._update_job(
                    job_id,
                    status="completed",
                    stage="done",
                    progress=1.0,
                    completed_files=completed,
                    failed_files=failed,
                    files=file_statuses,
                    message=f"Batch complete: {completed} succeeded, {failed} failed.",
                    result=clean_result,
                )
            except Exception as exc:
                self._update_job(
                    job_id,
                    status="failed",
                    stage="error",
                    message=str(exc),
                    error=traceback.format_exc(),
                )

        threading.Thread(target=_worker, daemon=True).start()
        return job_id


def make_handler(engine: SleepFMEngine, jobs: JobManager):
    class SleepFMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep console output clean
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, as_download: bool = False) -> None:
            if not path.is_file():
                self._send_json({"error": "File not found."}, status=404)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            if not ctype:
                ctype = "application/octet-stream"
            size = path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            if as_download:
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile, length=1024 * 256)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                target = (STATIC_DIR / rel).resolve()
                if not str(target).startswith(str(STATIC_DIR.resolve())):
                    self._send_json({"error": "Forbidden"}, status=403)
                    return
                self._send_file(target)
                return

            if path == "/api/health":
                self._send_json({"ok": True, **engine.get_system_info()})
                return

            if path == "/api/runs":
                self._send_json({"runs": jobs.list_runs()})
                return

            if path.startswith("/api/jobs/"):
                job_id = path[len("/api/jobs/") :].strip("/")
                job = jobs.get_job(job_id)
                if job is None:
                    self._send_json({"error": "Job not found."}, status=404)
                    return
                self._send_json(job)
                return

            if path.startswith("/api/download/"):
                parts = path[len("/api/download/") :].split("/", 1)
                if len(parts) != 2:
                    self._send_json({"error": "Invalid download path."}, status=400)
                    return
                job_id, rel_file = parts[0], urllib.parse.unquote(parts[1])
                job_root = (RUNS_DIR / job_id).resolve()
                target = (job_root / rel_file).resolve()
                if not str(target).startswith(str(job_root)):
                    self._send_json({"error": "Forbidden"}, status=403)
                    return
                self._send_file(target, as_download=True)
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/upload":
                # Stream raw binary body to disk with X-Filename header (handles large EDF files cleanly)
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "recording.edf"))
                safe_name = _sanitize_name(raw_name)
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json({"error": "Empty upload body."}, status=400)
                    return

                upload_id = uuid.uuid4().hex[:12]
                dest_dir = UPLOADS_DIR / upload_id
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / safe_name

                remaining = length
                chunk_size = 1024 * 512
                with open(dest_path, "wb") as out:
                    while remaining > 0:
                        chunk = self.rfile.read(min(chunk_size, remaining))
                        if not chunk:
                            break
                        out.write(chunk)
                        remaining -= len(chunk)

                self._send_json(
                    {
                        "upload_id": upload_id,
                        "filename": safe_name,
                        "path": str(dest_path),
                        "size_bytes": dest_path.stat().st_size,
                    }
                )
                return

            if path == "/api/analyze/single":
                try:
                    data = self._read_json_body()
                    use_demo = bool(data.get("use_demo", False))
                    if use_demo:
                        fpath = REPO_ROOT / "notebooks" / "demo_data" / "demo_psg.edf"
                        if not fpath.is_file():
                            self._send_json({"error": "Built-in demo_psg.edf not found."}, status=404)
                            return
                        orig_name = fpath.name
                    else:
                        fpath = Path(str(data.get("path", "")))
                        if not fpath.is_file():
                            self._send_json({"error": f"File not found: {fpath}"}, status=400)
                            return
                        orig_name = str(data.get("filename") or fpath.name)

                    job_id = jobs.start_single_job(
                        input_path=fpath,
                        original_name=orig_name,
                        age_years=float(data.get("age", 55.0)),
                        sex=str(data.get("sex", "female")),
                        run_sleep_staging=bool(data.get("run_sleep_staging", True)),
                        run_disease_prediction=bool(data.get("run_disease_prediction", True)),
                        keep_embeddings=bool(data.get("keep_embeddings", True)),
                        channel_overrides=data.get("channel_overrides") or None,
                    )
                    self._send_json({"job_id": job_id})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/scan-folder":
                try:
                    data = self._read_json_body()
                    folder = Path(str(data.get("folder", "")).strip().strip('"'))
                    if not folder.is_dir():
                        self._send_json({"error": f"Folder not found: {folder}"}, status=400)
                        return
                    recursive = bool(data.get("recursive", False))
                    pattern_iter = folder.rglob("*") if recursive else folder.glob("*")
                    found = [
                        {
                            "name": p.name,
                            "path": str(p),
                            "size_bytes": p.stat().st_size,
                        }
                        for p in sorted(pattern_iter)
                        if p.is_file() and p.suffix.lower() in {".edf", ".hdf5", ".h5"}
                    ]
                    self._send_json({"folder": str(folder), "files": found})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/analyze/batch":
                try:
                    data = self._read_json_body()
                    files = data.get("files") or []
                    if not files:
                        self._send_json({"error": "No files provided for batch analysis."}, status=400)
                        return
                    valid_files: List[Dict[str, str]] = []
                    for item in files:
                        p = Path(str(item.get("path", "")))
                        if p.is_file():
                            valid_files.append({"path": str(p), "name": str(item.get("name") or p.name)})
                    if not valid_files:
                        self._send_json({"error": "None of the specified batch files exist on disk."}, status=400)
                        return

                    job_id = jobs.start_batch_job(
                        files=valid_files,
                        default_age=float(data.get("default_age", 55.0)),
                        default_sex=str(data.get("default_sex", "female")),
                        demographics_csv_text=str(data.get("demographics_csv", "")),
                        run_sleep_staging=bool(data.get("run_sleep_staging", True)),
                        run_disease_prediction=bool(data.get("run_disease_prediction", True)),
                        keep_embeddings=bool(data.get("keep_embeddings", False)),
                    )
                    self._send_json({"job_id": job_id, "file_count": len(valid_files)})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)

    return SleepFMHandler


def _find_free_port(preferred: int = 8765) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SleepFM-Clinical Local Web App")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Preferred port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args(argv)

    port = _find_free_port(args.port)
    engine = SleepFMEngine(REPO_ROOT)
    jobs = JobManager(engine, RUNS_DIR)

    server = ThreadingHTTPServer((args.host, port), make_handler(engine, jobs))
    url = f"http://{args.host}:{port}"
    info = engine.get_system_info()
    print("=" * 64, flush=True)
    print("  SleepFM-Clinical Local Web Interface", flush=True)
    print(f"  URL:    {url}", flush=True)
    print(f"  Device: {info['device']} (PyTorch {info['torch_version']})", flush=True)
    print(f"  Runs:   {RUNS_DIR}", flush=True)
    print("  Keep this window open while using the app. Press Ctrl+C to stop.", flush=True)
    print("=" * 64, flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SleepFM-Clinical Web App...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

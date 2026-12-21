from __future__ import annotations

import asyncio
from collections import deque
import hmac
import ipaddress
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from filelock import Timeout
from starlette.datastructures import UploadFile

from pipeline.config_loader import repo_root
from pipeline.orchestrator import RunCapacity, run_training_pipeline

app = FastAPI(title="Review Intelligence System API", version="1.0.0")

_ROOT = repo_root()
_DASH_STATIC = _ROOT / "dashboard" / "static"
_DASH_TEMPLATES = _ROOT / "dashboard" / "templates"

MAX_UPLOAD = 2 * 1024 * 1024


class OperatorGuard:
    """The local dashboard is read-only. A single provisioned training principal has write access."""

    def __init__(self, app):
        self.app = app
        self.admitted = deque()
        self.busy = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        hosts = request.headers.getlist("host")
        origins = request.headers.getlist("origin")
        public = os.environ.get("REVIEW_PUBLIC_ORIGIN", "").rstrip("/")
        local_host = len(hosts) == 1 and re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?", hosts[0])
        try:
            local_client = request.client and ipaddress.ip_address(request.client.host).is_loopback
        except ValueError:
            local_client = False
        local = local_host and local_client and not public
        allowed = f"{scope['scheme']}://{hosts[0]}" if local else public

        async def reject(status, message):
            await JSONResponse({"detail": message}, status_code=status)(scope, receive, send)

        if not local and (not public.startswith("https://") or hosts != [urlsplit(public).netloc]):
            return await reject(400, "Unrecognized host")
        if origins and origins != [allowed]:
            return await reject(403, "Unrecognized origin")
        train = scope["method"] == "POST"
        if train or not local:
            key = os.environ.get("REVIEW_OPERATOR_TOKEN", "")
            headers = request.headers.getlist("authorization")
            if len(key) < 32 or len(headers) != 1 or not hmac.compare_digest(
                headers[0].encode(), ("Bearer " + key).encode()
            ):
                return await reject(401, "Model operator authorization required")
        if not train:
            return await self.app(scope, receive, send)

        now = time.monotonic()
        while self.admitted and self.admitted[0] <= now - 3600:
            self.admitted.popleft()
        if self.busy or len(self.admitted) >= 6:
            return await reject(429, "Training budget exhausted")
        self.admitted.append(now)
        self.busy = True
        try:
            # Bound the entire stream before Starlette can spool multipart data.
            body = bytearray()
            while True:
                remaining = now + 15 - time.monotonic()
                try:
                    part = await asyncio.wait_for(receive(), remaining)
                except asyncio.TimeoutError:
                    return await reject(408, "Upload timed out")
                if part["type"] == "http.disconnect":
                    return
                chunk = part.get("body", b"")
                if len(body) + len(chunk) > MAX_UPLOAD + 16384:
                    return await reject(413, "Request too large")
                body.extend(chunk)
                if not part.get("more_body"):
                    break

            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                payload, body = bytes(body), None
                return {"type": "http.request", "body": payload, "more_body": False}

            await self.app(scope, replay, send)
        finally:
            self.busy = False


app.add_middleware(OperatorGuard)

if _DASH_STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(_DASH_STATIC)), name="static")

templates = Jinja2Templates(directory=str(_DASH_TEMPLATES))


def _load_config_path() -> Path:
    return _ROOT / "configs" / "default.yaml"


def _latest_run_dir() -> Path | None:
    marker = _ROOT / "outputs" / "latest_run.json"
    if not marker.is_file():
        return None
    with marker.open(encoding="utf-8") as f:
        data = json.load(f)
    rd = Path(data["run_dir"])
    return rd if rd.is_dir() else None


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "review_intelligence_system"}


@app.get("/api/latest/run")
def latest_run():
    run_dir = _latest_run_dir()
    if run_dir is None:
        raise HTTPException(
            status_code=404,
            detail="No completed run found. Execute: python cli.py train --publish",
        )
    manifest = _read_json(run_dir / "manifest.json")
    return manifest


@app.get("/api/latest/insights")
def latest_insights():
    run_dir = _latest_run_dir()
    if run_dir is None:
        raise HTTPException(status_code=404, detail="No run found")
    return _read_json(run_dir / "insights.json")


@app.get("/api/latest/comparison")
def latest_comparison():
    run_dir = _latest_run_dir()
    if run_dir is None:
        raise HTTPException(status_code=404, detail="No run found")
    return _read_json(run_dir / "comparison.json")


@app.get("/api/latest/aggregation")
def latest_aggregation():
    run_dir = _latest_run_dir()
    if run_dir is None:
        raise HTTPException(status_code=404, detail="No run found")
    return _read_json(run_dir / "aggregation.json")


@app.get("/api/latest/decisions")
def latest_decisions():
    run_dir = _latest_run_dir()
    if run_dir is None:
        raise HTTPException(status_code=404, detail="No run found")
    return _read_json(run_dir / "decisions.json")


def _train(upload: bytes | None, publish: bool):
    with tempfile.TemporaryDirectory(prefix="review-upload-") as scratch:
        path = None
        if upload is not None:
            path = Path(scratch) / "reviews.csv"
            path.write_bytes(upload)
        return run_training_pipeline(_load_config_path(), dataset_path=path, publish=publish, isolated=True)


@app.post("/api/jobs/train")
async def train_job(request: Request, publish: bool = False):
    """Operator-authenticated training. An explicit publish flag promotes a successful run."""
    payload = None
    if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        async with request.form(max_files=1, max_fields=0) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile) or not (upload.filename or "").lower().endswith(".csv"):
                raise HTTPException(415, "Upload one uncompressed CSV in the file field")
            payload = await upload.read(MAX_UPLOAD + 1)
            if len(payload) > MAX_UPLOAD:
                raise HTTPException(413, "CSV exceeds 2 MiB")
    elif await request.body():
        raise HTTPException(415, "Upload a CSV as multipart data or leave the body empty")

    try:
        manifest = await asyncio.to_thread(_train, payload, publish)
    except Timeout:
        raise HTTPException(429, "Another run is active")
    except RunCapacity:
        raise HTTPException(507, "Insufficient run capacity")
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Training deadline exceeded")
    except ValueError:
        raise HTTPException(422, "Invalid or unsupported dataset")
    except (RuntimeError, OSError):
        raise HTTPException(503, "Training worker unavailable")
    return JSONResponse(manifest)


@app.get("/", response_class=HTMLResponse)
def dashboard_home(request: Request):
    run_dir = _latest_run_dir()
    context = {
        "request": request,
        "has_run": run_dir is not None,
    }
    if run_dir is not None:
        context["manifest"] = _read_json(run_dir / "manifest.json")
        context["comparison"] = _read_json(run_dir / "comparison.json")
        context["insights"] = _read_json(run_dir / "insights.json")
        context["aggregation"] = _read_json(run_dir / "aggregation.json")
        context["decisions"] = _read_json(run_dir / "decisions.json")
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context=context,
    )

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pipeline.config_loader import repo_root
from pipeline.orchestrator import run_training_pipeline

app = FastAPI(title="Review Intelligence System API", version="1.0.0")

_ROOT = repo_root()
_DASH_STATIC = _ROOT / "dashboard" / "static"
_DASH_TEMPLATES = _ROOT / "dashboard" / "templates"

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
            detail="No completed run found. Execute: python cli.py train",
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


@app.post("/api/jobs/train")
async def train_job(file: UploadFile | None = None):
    """
    Run full training + evaluation + insight pipeline.
    Optional CSV upload (same schema as sample dataset); otherwise uses config sample path.
    """
    cfg_path = _load_config_path()
    dataset_path = None
    if file is not None and file.filename:
        uploads = _ROOT / "outputs" / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        uid = uuid.uuid4().hex
        dest = uploads / f"{uid}_{file.filename}"
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        dataset_path = dest

    manifest = run_training_pipeline(cfg_path, dataset_path=dataset_path)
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

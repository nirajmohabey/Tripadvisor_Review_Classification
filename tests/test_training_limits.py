import asyncio
import csv
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest
import yaml

from api import main
from pipeline import orchestrator
from pipeline.artifacts import write_predictions
from pipeline.config_loader import load_config, repo_root
from pipeline.ingest import load_reviews_csv


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    config = load_config(repo_root() / "configs" / "default.yaml")
    config["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(main, "_load_config_path", lambda: path)
    monkeypatch.setattr(main, "_ROOT", tmp_path)
    monkeypatch.setenv("REVIEW_OPERATOR_TOKEN", "r" * 32)
    monkeypatch.delenv("REVIEW_PUBLIC_ORIGIN", raising=False)
    monkeypatch.setattr(main.app, "middleware_stack", None)
    return path


def reviews():
    phrases = ["bad room and awful noise", "basic room with standard bed", "excellent hotel and friendly staff"]
    return ("review_id,text,label,category\n" + "".join(
        f"{i},{phrases[i % 3]} stay {i},{i % 3},Room\n" for i in range(90)
    )).encode()


def test_export_copy_only(tmp_path):
    path = tmp_path / "predictions.csv"
    values = ["=sample", "   +sample", "\r\n-sample", "\t@sample", "\u200b  =sample", "ordinary"]
    frame = pd.DataFrame({"\t+header": values, "score": [-1] * len(values)})
    write_predictions(frame, path)
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["'\t+header", "score"]
    assert [row[0] for row in rows[1:]] == ["'" + item for item in values[:-1]] + ["ordinary"]
    assert all(row[1] == "-1" for row in rows[1:])
    assert frame.columns[0] == "\t+header" and list(frame.iloc[:, 0]) == values


def test_csv_limits(tmp_path, config):
    path = tmp_path / "input.csv"
    for data in (b"text,label\n" + b"a" * 8193 + b",1\n",
                 b"text,label\n" + b"hi,0\n" * 10001, b"text,label\nhi,1,extra\n", b"\x1f\x8b"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            load_reviews_csv(path, load_config(config))


def test_operator_upload_and_publication(config, tmp_path):
    async def scenario():
        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 12000))
        url = "/api/jobs/train"
        auth = {"Authorization": "Bearer " + "r" * 32}
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            assert (await client.get("/api/health")).status_code == 200
            assert (await client.post(url)).status_code == 401
            assert (await client.post(url, headers={**auth, "Origin": "https://other.invalid"})).status_code == 403
            assert (await client.post(url, headers={**auth, "Host": "other.invalid"})).status_code == 400

            async def chunks():
                yield b"x" * main.MAX_UPLOAD
                yield b"x" * 17000

            assert (await client.post(url, headers=auth, content=chunks())).status_code == 413
            assert (await client.post(url, headers=auth, files={"file": ("reviews.csv.zip", b"data")})).status_code == 415
            response = await client.post(url, headers=auth, files={"file": ("reviews.csv", reviews())})
            assert response.status_code == 200, response.text
            first = response.json()
            assert all(Path(name).is_file() for name in first["models_trained"].values())
            assert not Path(first["dataset"]).exists()
            marker = tmp_path / "outputs" / "latest_run.json"
            assert not marker.exists()
            response = await client.post(url + "?publish=true", headers=auth, files={"file": ("reviews.csv", reviews())})
            assert response.status_code == 200, response.text
            second = response.json()
            assert first["models_trained"] != second["models_trained"]
            assert json.loads(marker.read_text())["run_id"] == second["run_id"]
            assert (await client.get("/api/latest/run")).json() == second
            response = await client.post(url + "?publish=true", headers=auth, files={"file": ("reviews.csv", b"bad")})
            assert response.status_code == 422
            assert json.loads(marker.read_text())["run_id"] == second["run_id"]
            assert not list(marker.parent.glob(".stage-*"))

    asyncio.run(scenario())


def test_run_capacity_and_failure_leave_marker_unchanged(config, tmp_path, monkeypatch):
    data = tmp_path / "input.csv"
    data.write_bytes(reviews())
    base = tmp_path / "outputs"
    base.mkdir()
    marker = base / "latest_run.json"
    marker.write_text("{}")

    def fail(*args):
        raise RuntimeError("synthetic model error")

    monkeypatch.setattr(orchestrator, "train_and_save", fail)
    with pytest.raises(RuntimeError):
        orchestrator.run_training_pipeline(config, dataset_path=data, publish=True)
    assert marker.read_text() == "{}"
    assert not list(base.glob(".stage-*")) and not list((base / "runs").iterdir())
    monkeypatch.setattr(orchestrator, "MAX_RUNS", 0)
    with pytest.raises(orchestrator.RunCapacity):
        orchestrator.run_training_pipeline(config, dataset_path=data)


def test_health_during_training_and_remote_auth(config, monkeypatch):
    from threading import Event
    started, released = Event(), Event()

    def hold(upload, publish):
        started.set()
        released.wait(4)
        return {"run_id": "fixture"}

    monkeypatch.setattr(main, "_train", hold)
    monkeypatch.setenv("REVIEW_PUBLIC_ORIGIN", "https://reviews.example.invalid")

    async def scenario():
        auth = {"Authorization": "Bearer " + "r" * 32}
        transport = httpx.ASGITransport(app=main.app, client=("192.0.2.1", 12000))
        async with httpx.AsyncClient(transport=transport, base_url="https://reviews.example.invalid") as client:
            assert (await client.get("/api/health")).status_code == 401
            job = asyncio.create_task(client.post("/api/jobs/train", headers=auth))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                assert (await client.post("/api/jobs/train", headers=auth)).status_code == 429
                assert (await client.get("/api/health", headers=auth)).status_code == 200
                assert not job.done()
            finally:
                released.set()
            assert (await job).status_code == 200

    asyncio.run(scenario())

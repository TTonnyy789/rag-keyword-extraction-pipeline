import os
import uuid
from datetime import datetime
from typing import Literal, Optional
import boto3

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from pipeline.keyword_extraction import KeywordExtractor
from config import *

app = FastAPI(title="Keyword Extraction Pipeline")

# In-memory job store: {job_id: status_dict}
_jobs: dict[str, dict] = {}


# --- Schemas ---

class PipelineRequest(BaseModel):
    machine: Literal["airplane", "local"] = "airplane"
    task: Literal["series", "single_batch"] = "single_batch"
    table: str = DatabricksConfig.TABLE
    stages: Optional[list[Literal[
        "key_sentence_extraction",
        "clustering",
        "key_word_extraction",
        "final_process",
    ]]] = None  # None = run all stages via .run()


# --- Startup ---

@app.on_event("startup")
def _load_env():
    load_dotenv()
    os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_ID", "")
    os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_KEY", "")
    os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_REGION", "")
    sagemaker = boto3.client("sagemaker-runtime", region_name=os.getenv("AWS_REGION", "us-east-2"))

# --- Background worker ---

def _make_progress_callback(job_id: str):
    """Returns a closure that updates _jobs[job_id] in-place with pipeline progress events."""
    stage_registry: dict[str, dict] = {}

    def on_progress(data: dict):
        job = _jobs.get(job_id)
        if not job:
            return

        event = data.get("event")
        stage = data.get("stage")
        now = datetime.utcnow().isoformat()

        if event == "stage_start":
            entry = {
                "name": stage,
                "status": "running",
                "started_at": now,
                "finished_at": None,
                "duration_s": None,
            }
            stage_registry[stage] = entry
            existing = next((s for s in job["stages"] if s["name"] == stage), None)
            if existing:
                existing.update(entry)
            else:
                job["stages"].append(entry)
            job["current_stage"] = stage

        elif event == "stage_end":
            entry = stage_registry.get(stage, {})
            if entry:
                entry["status"] = "completed"
                entry["finished_at"] = now
                started = entry.get("started_at")
                if started:
                    try:
                        from datetime import datetime as _dt
                        delta = _dt.fromisoformat(now) - _dt.fromisoformat(started)
                        entry["duration_s"] = round(delta.total_seconds(), 1)
                    except Exception:
                        pass

        elif event == "progress":
            job["progress"] = {
                "stage": stage,
                "file_type": data.get("file_type"),
                "file_type_index": data.get("file_type_index"),
                "file_type_total": data.get("file_type_total"),
                "step": data.get("step"),
                "total_steps": data.get("total_steps"),
                "message": data.get("message"),
            }

    return on_progress


def _run_pipeline(job_id: str, machine: str, task: str, table: str, stages: Optional[list]):
    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["started_at"] = datetime.utcnow().isoformat()
    try:
        callback = _make_progress_callback(job_id)
        extractor = KeywordExtractor(machine=machine, task=task, table=table, on_progress=callback)
        if stages is None:
            extractor.run()
        else:
            for stage in stages:
                getattr(extractor, stage)()
        _jobs[job_id]["status"] = "completed"
        _jobs[job_id]["current_stage"] = None
    except Exception as e:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(e)
    finally:
        _jobs[job_id]["finished_at"] = datetime.utcnow().isoformat()


# --- Endpoints ---

@app.post("/pipeline/run", status_code=202)
def trigger_pipeline(request: PipelineRequest, background_tasks: BackgroundTasks):
    """
    Trigger the keyword extraction pipeline asynchronously.
    Returns a job_id. Poll /pipeline/status/{job_id} to check progress.

    Example — run full pipeline:
        POST /pipeline/run
        {"machine": "airplane", "task": "single_batch"}

    Example — run specific stages only:
        POST /pipeline/run
        {"machine": "airplane", "task": "series", "stages": ["clustering", "key_word_extraction"]}
    """
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "started_at": None,
        "finished_at": None,
        "error": None,
        "current_stage": None,
        "stages": [],
        "progress": {},
    }
    background_tasks.add_task(
        _run_pipeline, job_id, request.machine, request.task, request.table, request.stages
    )
    return _jobs[job_id]


@app.get("/pipeline/status/{job_id}")
def get_status(job_id: str):
    """Poll the status of a triggered pipeline job."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    return _jobs[job_id]


@app.get("/pipeline/jobs")
def list_jobs():
    """List all known jobs and their statuses."""
    return list(_jobs.values())


# --- Entry point ---
# Run with: uvicorn api:app --host 0.0.0.0 --port 8888

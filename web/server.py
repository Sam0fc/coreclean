"""FastAPI app for uploading a core and running a chosen selection of processing stages.

Processing a full core takes minutes on CPU, so uploads are queued and the browser polls for
progress rather than waiting on the request.
"""
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

import coreclean

from . import jobs, runner

#: uploads larger than this are refused; a 24000 px core scan is around 60 MB
MAX_UPLOAD_BYTES = int(os.environ.get("CORECLEAN_MAX_UPLOAD_MB", "256")) * 1024 * 1024

#: where the model is looked for; override to point at a retrained checkpoint
MODEL_PATH = os.environ.get("CORECLEAN_MODEL", coreclean.MODEL_PATH)

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")


def create_app(store: jobs.JobStore = None, workspace_root: str = None,
               max_workers: int = 1) -> FastAPI:
    """build the app

    Params:
        store (JobStore) : job bookkeeping; the in-memory store by default
        workspace_root (str) : directory for per-job working files; a temp directory by default
        max_workers (int) : concurrent jobs. One keeps a laptop responsive, since a single core
            already saturates the available threads.
    """
    @asynccontextmanager
    async def lifespan(served):
        yield
        served.state.pool.shutdown(wait=False, cancel_futures=True)
        if served.state.owns_root:
            shutil.rmtree(served.state.root, ignore_errors=True)

    app = FastAPI(title="CoreClean", lifespan=lifespan)
    app.state.store = store if store is not None else jobs.InMemoryJobStore()
    app.state.owns_root = workspace_root is None
    app.state.root = workspace_root or tempfile.mkdtemp(prefix="coreclean-web-")
    app.state.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="coreclean")
    app.state.model_path = MODEL_PATH

    def workspace_of(job_id: str) -> str:
        return os.path.join(app.state.root, job_id)

    @app.get("/", response_class=HTMLResponse)
    def index():
        with open(PAGE) as handle:
            return handle.read()

    @app.get("/api/capabilities")
    def capabilities():
        """what the UI can offer, given whether a usable model is present"""
        model = runner.model_status(app.state.model_path)
        return {
            "model": model,
            "stages": [dict(stage, available=model["available"] or not stage["needs_model"])
                       for stage in runner.STAGES],
            "defaults": dict(runner.DEFAULT_OPTIONS, model_path=app.state.model_path),
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        }

    @app.post("/api/jobs")
    async def submit(file: UploadFile,
                     stages: str = Form(""),
                     patch_size: int = Form(runner.DEFAULT_OPTIONS["patch_size"]),
                     kernel_size: int = Form(runner.DEFAULT_OPTIONS["kernel_size"]),
                     batch_size: int = Form(runner.DEFAULT_OPTIONS["batch_size"]),
                     edge_pixels: int = Form(runner.DEFAULT_OPTIONS["edge_pixels"]),
                     core_end_pixels: int = Form(runner.DEFAULT_OPTIONS["core_end_pixels"]),
                     threshold_sd: float = Form(runner.DEFAULT_OPTIONS["threshold_sd"])):
        chosen = tuple(name for name in stages.split(",") if name)
        unknown = [name for name in chosen if name not in runner.STAGE_IDS]
        if unknown:
            raise HTTPException(400, f"unknown stage(s): {', '.join(unknown)}")
        if not chosen:
            raise HTTPException(400, "choose at least one stage to run")

        model = runner.model_status(app.state.model_path)
        needs_model = [name for name in chosen
                       if next(s for s in runner.STAGES if s["id"] == name)["needs_model"]]
        if needs_model and not model["available"]:
            raise HTTPException(400,
                f"{', '.join(needs_model)} need a model: {model['detail']}")

        payload = await file.read()
        if not payload:
            raise HTTPException(400, "the uploaded file is empty")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(413,
                f"upload is {len(payload) // (1024 * 1024)} MB, over the "
                f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")

        options = dict(runner.DEFAULT_OPTIONS, patch_size=patch_size, kernel_size=kernel_size,
                       batch_size=batch_size, edge_pixels=edge_pixels,
                       core_end_pixels=core_end_pixels, threshold_sd=threshold_sd,
                       model_path=app.state.model_path)

        job = app.state.store.create(file.filename or "core.png", chosen, options)
        base = workspace_of(job.id)
        runner.prepare_workspace(base, job.filename, payload, chosen)
        app.state.pool.submit(runner.run_job, app.state.store, job.id, base, options)
        return JSONResponse({"id": job.id}, status_code=202)

    def as_dict(job: jobs.Job) -> dict:
        data = asdict(job)
        data["stages"] = list(job.stages)
        data["artifacts"] = [asdict(artifact) for artifact in job.artifacts]
        data["elapsed"] = round(job.elapsed, 1)
        data.pop("options", None)
        return data

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": [as_dict(job) for job in app.state.store.list()]}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = app.state.store.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return as_dict(job)

    @app.get("/api/jobs/{job_id}/files/{name}")
    def artifact(job_id: str, name: str):
        job = app.state.store.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        if name not in {item.name for item in job.artifacts}:
            raise HTTPException(404, "no such output for this job")
        path = os.path.join(workspace_of(job_id), runner.OUTPUT_DIR, name)
        if not os.path.exists(path):
            raise HTTPException(404, "output file is missing")
        return FileResponse(path, filename=f"{os.path.splitext(job.filename)[0]}-{name}")

    return app


app = create_app()


def main():
    """entry point for `python -m coreclean.web`"""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the CoreClean web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=None, help="path to a checkpoint (.pth)")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent jobs")
    args = parser.parse_args()

    served = create_app(max_workers=args.jobs)
    if args.model:
        served.state.model_path = args.model
    status = runner.model_status(served.state.model_path)
    print(f"model: {served.state.model_path} -> {status['detail']}")
    if not status["available"]:
        print("  segmentation and the confidence map will be unavailable until this resolves")
    uvicorn.run(served, host=args.host, port=args.port)

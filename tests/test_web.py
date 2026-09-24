"""Tests for the web app: stage selection, queueing, progress and downloads."""
import io
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from coreclean.web import jobs, runner, server

PATCH = 32


@pytest.fixture
def core_bytes(rng):
    """a PNG of a core with the three tonal populations auto_crop needs"""
    image = np.full((200, 400, 3), 20, np.uint8)
    image[60:160, 40:360] = np.clip(rng.normal(130, 6, (100, 320, 3)), 0, 255).astype(np.uint8)
    image[:20, :] = 235
    return cv2.imencode(".png", image)[1].tobytes()


@pytest.fixture
def client(tmp_path, model_file):
    app = server.create_app(workspace_root=str(tmp_path / "work"))
    app.state.model_path = model_file
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def modelless_client(tmp_path):
    app = server.create_app(workspace_root=str(tmp_path / "work"))
    app.state.model_path = str(tmp_path / "absent.pth")
    with TestClient(app) as test_client:
        yield test_client


def submit(client, core_bytes, stages, **options):
    data = {"stages": ",".join(stages), "patch_size": PATCH, "kernel_size": 3,
            "batch_size": 8, "edge_pixels": 5, "core_end_pixels": 0, "threshold_sd": 1.5}
    data.update(options)
    return client.post("/api/jobs", files={"file": ("core.png", io.BytesIO(core_bytes), "image/png")},
                       data=data)


def wait_for(client, job_id, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in (jobs.DONE, jobs.ERROR):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


class TestModelStatus:
    def test_reports_a_missing_file(self, tmp_path):
        status = runner.model_status(str(tmp_path / "nope.pth"))
        assert not status["available"]
        assert "does not exist" in status["detail"]

    def test_recognises_a_git_lfs_pointer(self, tmp_path):
        # the bundled testing/model.pth is exactly this until 'git lfs pull' runs
        pointer = tmp_path / "model.pth"
        pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")
        status = runner.model_status(str(pointer))
        assert not status["available"]
        assert "git lfs pull" in status["detail"]

    def test_accepts_real_weights(self, model_file):
        assert runner.model_status(model_file)["available"]

    def test_handles_an_empty_path(self):
        assert not runner.model_status("")["available"]


class TestCapabilities:
    def test_lists_every_stage(self, client):
        stages = client.get("/api/capabilities").json()["stages"]
        assert [s["id"] for s in stages] == list(runner.STAGE_IDS)

    def test_all_stages_available_with_a_model(self, client):
        stages = client.get("/api/capabilities").json()["stages"]
        assert all(stage["available"] for stage in stages)

    def test_model_stages_unavailable_without_one(self, modelless_client):
        stages = modelless_client.get("/api/capabilities").json()["stages"]
        by_id = {stage["id"]: stage for stage in stages}
        assert not by_id["segment"]["available"]
        assert not by_id["confidence"]["available"]
        assert by_id["crop"]["available"]
        assert by_id["colour"]["available"]
        assert by_id["threshold"]["available"]

    def test_reports_why_the_model_is_unusable(self, modelless_client):
        assert "does not exist" in modelless_client.get("/api/capabilities").json()["model"]["detail"]


class TestIndexPage:
    def test_serves_the_page(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "CoreClean" in response.text


class TestSubmission:
    def test_rejects_an_unknown_stage(self, client, core_bytes):
        response = submit(client, core_bytes, ["crop", "nonsense"])
        assert response.status_code == 400
        assert "nonsense" in response.json()["detail"]

    def test_rejects_an_empty_selection(self, client, core_bytes):
        assert submit(client, core_bytes, []).status_code == 400

    def test_rejects_an_empty_file(self, client):
        response = client.post("/api/jobs",
                               files={"file": ("core.png", io.BytesIO(b""), "image/png")},
                               data={"stages": "crop"})
        assert response.status_code == 400

    def test_refuses_model_stages_without_a_model(self, modelless_client, core_bytes):
        response = submit(modelless_client, core_bytes, ["segment"])
        assert response.status_code == 400
        assert "need a model" in response.json()["detail"]

    def test_allows_model_free_stages_without_a_model(self, modelless_client, core_bytes):
        response = submit(modelless_client, core_bytes, ["crop"])
        assert response.status_code == 202

    def test_enforces_the_upload_size_limit(self, client, monkeypatch):
        monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 16)
        response = client.post("/api/jobs",
                               files={"file": ("core.png", io.BytesIO(b"x" * 64), "image/png")},
                               data={"stages": "crop"})
        assert response.status_code == 413

    def test_returns_a_job_id(self, client, core_bytes):
        assert submit(client, core_bytes, ["crop"]).json()["id"]


class TestStageSelection:
    def test_crop_alone_produces_only_the_cropped_core(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert [a["name"] for a in job["artifacts"]] == ["01_cropped.png"]

    def test_segmentation_without_cropping_uses_the_upload(self, client, core_bytes):
        # stages are independent, so segmentation must not require the crop to have run
        job = wait_for(client, submit(client, core_bytes, ["segment"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert [a["name"] for a in job["artifacts"]] == ["02_segmented.png"]

    def test_confidence_alone_does_not_emit_the_cut_out(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["confidence"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert [a["name"] for a in job["artifacts"]] == ["03_confidence.png"]

    def test_segment_and_confidence_together_give_both(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["segment", "confidence"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert [a["name"] for a in job["artifacts"]] == ["02_segmented.png", "03_confidence.png"]

    def test_colour_record_alone_runs_on_the_upload(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["colour"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert {a["name"] for a in job["artifacts"]} == {"04_colour_record.png", "04_colour_record.csv"}

    def test_threshold_alone_runs_on_the_upload(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["threshold"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert [a["name"] for a in job["artifacts"]] == ["05_threshold_baseline.png"]

    def test_every_stage_at_once(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, list(runner.STAGE_IDS)).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        assert [a["name"] for a in job["artifacts"]] == [
            "01_cropped.png", "02_segmented.png", "03_confidence.png",
            "04_colour_record.png", "04_colour_record.csv", "05_threshold_baseline.png"]

    def test_threshold_reports_iou_against_the_cnn_when_both_run(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["segment", "threshold"]).json()["id"])
        assert job["status"] == jobs.DONE, job["message"]
        label = next(a["label"] for a in job["artifacts"] if a["stage"] == "threshold")
        assert "IoU" in label


class TestProgressAndErrors:
    def test_progress_reaches_one_on_success(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        assert job["fraction"] == 1.0

    def test_a_failing_stage_is_reported_not_crashed(self, client, core_bytes):
        # the default 200 px trim leaves nothing of this small core
        job = wait_for(client, submit(client, core_bytes, ["crop"], edge_pixels=200).json()["id"])
        assert job["status"] == jobs.ERROR
        assert "cropping left nothing" in job["message"]

    def test_a_mismatched_kernel_size_is_reported(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["segment"], kernel_size=5).json()["id"])
        assert job["status"] == jobs.ERROR
        assert job["message"]

    def test_the_worker_survives_a_failed_job(self, client, core_bytes):
        failed = wait_for(client, submit(client, core_bytes, ["crop"], edge_pixels=200).json()["id"])
        assert failed["status"] == jobs.ERROR
        after = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        assert after["status"] == jobs.DONE, after["message"]

    def test_unknown_job_is_a_404(self, client):
        assert client.get("/api/jobs/deadbeef").status_code == 404


class TestDownloads:
    def test_an_artifact_downloads(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        response = client.get(f"/api/jobs/{job['id']}/files/01_cropped.png")
        assert response.status_code == 200
        assert cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_UNCHANGED) is not None

    def test_the_csv_downloads_with_its_columns(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["colour"]).json()["id"])
        response = client.get(f"/api/jobs/{job['id']}/files/04_colour_record.csv")
        assert response.status_code == 200
        assert response.text.splitlines()[0] == "Lstar,sdL,a,sdA,b,sdB,nanratio"

    def test_an_unlisted_filename_is_refused(self, client, core_bytes):
        job = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        assert client.get(f"/api/jobs/{job['id']}/files/02_segmented.png").status_code == 404

    def test_path_traversal_is_refused(self, client, core_bytes):
        # only names the job actually produced are served
        job = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        assert client.get(f"/api/jobs/{job['id']}/files/..%2F..%2F..%2Fetc%2Fpasswd").status_code == 404


class TestJobIsolation:
    def test_two_jobs_keep_separate_workspaces(self, client, core_bytes):
        first = wait_for(client, submit(client, core_bytes, ["crop"]).json()["id"])
        second = wait_for(client, submit(client, core_bytes, ["threshold"]).json()["id"])
        assert first["id"] != second["id"]
        assert [a["name"] for a in first["artifacts"]] == ["01_cropped.png"]
        assert [a["name"] for a in second["artifacts"]] == ["05_threshold_baseline.png"]

    def test_the_listing_shows_newest_first(self, client, core_bytes):
        first = submit(client, core_bytes, ["crop"]).json()["id"]
        second = submit(client, core_bytes, ["crop"]).json()["id"]
        wait_for(client, second)
        listed = [job["id"] for job in client.get("/api/jobs").json()["jobs"]]
        assert listed.index(second) < listed.index(first)


class TestInMemoryJobStore:
    def test_create_then_get(self):
        store = jobs.InMemoryJobStore()
        job = store.create("core.png", ("crop",), {})
        assert store.get(job.id) == job

    def test_update_returns_the_new_state(self):
        store = jobs.InMemoryJobStore()
        job = store.create("core.png", ("crop",), {})
        assert store.update(job.id, message="hello").message == "hello"

    def test_finishing_records_a_timestamp(self):
        store = jobs.InMemoryJobStore()
        job = store.create("core.png", ("crop",), {})
        assert store.update(job.id, status=jobs.DONE).finished is not None

    def test_update_of_an_unknown_job_is_none(self):
        assert jobs.InMemoryJobStore().update("nope", message="x") is None

    def test_old_jobs_are_evicted_past_the_limit(self):
        store = jobs.InMemoryJobStore(limit=2)
        first = store.create("a.png", ("crop",), {})
        store.create("b.png", ("crop",), {})
        store.create("c.png", ("crop",), {})
        assert store.get(first.id) is None
        assert len(store.list()) == 2

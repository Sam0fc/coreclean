"""Job bookkeeping for the web app.

The store sits behind a small protocol so the in-memory implementation used by the local app can
be swapped for a shared one (Redis, a database) without touching the routes or the runner.
"""
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Optional, Protocol

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
ERROR = "error"


@dataclass(frozen=True)
class Artifact:
    """one downloadable output of a finished stage"""
    name: str
    label: str
    kind: str  # "image" or "table"
    stage: str


@dataclass(frozen=True)
class Job:
    id: str
    filename: str
    stages: tuple[str, ...]
    options: dict
    status: str = QUEUED
    stage: str = ""
    message: str = ""
    fraction: float = 0.0
    artifacts: tuple[Artifact, ...] = ()
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None

    @property
    def elapsed(self) -> float:
        return (self.finished or time.time()) - self.created


class JobStore(Protocol):
    """the surface the routes and the runner depend on"""

    def create(self, filename: str, stages: tuple[str, ...], options: dict) -> Job: ...

    def get(self, job_id: str) -> Optional[Job]: ...

    def list(self) -> list[Job]: ...

    def update(self, job_id: str, **changes) -> Optional[Job]: ...


class InMemoryJobStore:
    """a thread-safe dictionary of jobs, which is all the local single-user app needs

    Jobs are lost when the process exits, so the directory holding a job's outputs is owned by the
    caller rather than recorded here.
    """

    def __init__(self, limit: int = 200):
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._limit = limit

    def create(self, filename: str, stages: tuple[str, ...], options: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], filename=filename, stages=tuple(stages), options=dict(options))
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self._limit:
                self._jobs.pop(self._order.pop(0), None)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return [self._jobs[job_id] for job_id in reversed(self._order) if job_id in self._jobs]

    def update(self, job_id: str, **changes) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if changes.get("status") in (DONE, ERROR) and "finished" not in changes:
                changes["finished"] = time.time()
            updated = replace(job, **changes)
            self._jobs[job_id] = updated
            return updated

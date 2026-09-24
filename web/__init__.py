"""Web front end for the CoreClean pipeline.

Run it with:
    python -m coreclean.web --model path/to/model.pth

The FastAPI instance is exported as `app`, so `uvicorn coreclean.web:app` works too. The module is
called `server` rather than `app` so that re-export does not shadow it.
"""
from .server import app, create_app

__all__ = ["app", "create_app"]

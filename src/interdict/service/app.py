"""FastAPI application factory."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import OperationalError

from .. import __version__
from ..config import Settings, get_settings
from ..logs import configure_logging, get_logger
from ..models.registry import ModelBundle
from .api import ops, router
from .db import Database
from .scoring import Scorer

log = get_logger("interdict.app")


def _problem(status: int, title: str, detail: object = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        media_type="application/problem+json",
        content={"type": "about:blank", "title": title, "status": status, "detail": detail},
    )


def create_app(
    settings: Settings | None = None, bundle: ModelBundle | None = None, db: Database | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.db = db or Database(settings.database_url, settings.db_pool_size)
        app.state.db.create_all()
        app.state.scorer = Scorer(bundle or ModelBundle.load(settings.artefact_dir / "model"))
        log.info(
            "startup",
            model_version=app.state.scorer.bundle.version,
            database=app.state.db.engine.dialect.name,
        )
        yield
        app.state.db.engine.dispose()

    app = FastAPI(
        title="Interdict",
        version=__version__,
        description="Decision engine for authorised push payment scams on a simulated UK Faster Payments ledger.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        titles = {
            403: "Forbidden",
            404: "Not found",
            409: "Conflict",
            422: "Unprocessable request",
            503: "Service unavailable",
        }
        return _problem(exc.status_code, titles.get(exc.status_code, "Error"), exc.detail)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()
        ]
        return _problem(422, "Invalid request", errors)

    @app.exception_handler(OperationalError)
    async def database_error(_request: Request, exc: OperationalError) -> JSONResponse:
        log.error("database_error", error=str(exc.orig))
        return _problem(503, "Service unavailable", "The database could not be reached.")

    app.include_router(router)
    app.include_router(ops)

    web_dir = Path(settings.web_dir)
    if (web_dir / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=web_dir / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str) -> FileResponse:
            candidate = (web_dir / path).resolve()
            if path and candidate.is_file() and web_dir.resolve() in candidate.parents:
                return FileResponse(candidate)
            # The page names hashed asset files, so it must not be cached past a new deployment.
            return FileResponse(web_dir / "index.html", headers={"Cache-Control": "no-cache"})

    return app

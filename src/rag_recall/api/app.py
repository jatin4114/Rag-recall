"""FastAPI application."""

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from rag_recall import __version__
from rag_recall.api.metrics import Metrics
from rag_recall.api.security import RateLimiter, guard
from rag_recall.config import Settings
from rag_recall.generation.llm import LLMError
from rag_recall.ingest.loaders import UnsupportedFileError, load_bytes
from rag_recall.service import RagService
from rag_recall.store import EmbeddingMismatchError

log = logging.getLogger("rag_recall.api")
STATIC = Path(__file__).parent / "static"
CSP = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


def create_app(settings: Settings | None = None, service: RagService | None = None) -> FastAPI:
    settings = settings or Settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or RagService.create(settings)
        yield
        if service is None:
            app.state.service.close()

    app = FastAPI(title="Rag-recall", version=__version__, lifespan=lifespan)
    if not settings.api_key:
        # Without a key only loopback names are served, which blocks DNS rebinding.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    api = APIRouter(
        prefix="/v1",
        dependencies=[Depends(guard(settings, RateLimiter(settings.rate_limit_per_minute)))],
    )

    def rag() -> RagService:
        return app.state.service

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        log.info(
            "request_id=%s method=%s path=%s status=%s ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(LLMError)
    async def llm_unavailable(request: Request, exc: LLMError):
        log.error("model failure: %s", exc)
        return Response(
            json.dumps({"detail": "language model unavailable"}), 502, media_type="application/json"
        )

    @app.exception_handler(EmbeddingMismatchError)
    async def index_mismatch(request: Request, exc: EmbeddingMismatchError):
        return Response(json.dumps({"detail": str(exc)}), 409, media_type="application/json")

    @app.get("/healthz")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def ready() -> dict:
        documents = rag().store.documents()
        return {"status": "ready", "documents": len(documents), "llm": rag().llm.name}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @api.post("/query")
    def query(body: Query) -> dict:
        answer = rag().ask(body.question, body.session_id).to_dict()
        metrics.observe(answer)
        return answer

    @api.post("/query/stream")
    def query_stream(body: Query) -> StreamingResponse:
        def events() -> Iterator[str]:
            try:
                for event in rag().ask_stream(body.question, body.session_id):
                    if event["type"] == "done":
                        metrics.observe(event["answer"])
                    yield f"data: {json.dumps(event)}\n\n"
            except (LLMError, EmbeddingMismatchError) as exc:
                log.error("stream failed: %s", exc)
                metrics.queries.labels("error").inc()
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    @api.get("/documents")
    def documents() -> list[dict]:
        return rag().store.documents()

    @api.post("/documents", status_code=201)
    def upload(file: UploadFile) -> dict:
        name = PurePosixPath((file.filename or "").replace("\\", "/")).name
        if not name:
            raise HTTPException(422, "file needs a name")
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "file too large")
        try:
            document = load_bytes(name, data, source=f"uploads/{name}")
        except UnsupportedFileError as exc:
            raise HTTPException(415, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(422, "could not parse file") from exc
        report = rag().indexer.add(document)
        if report.failed:
            raise HTTPException(422, report.failed[document.source])
        metrics.documents.inc(len(report.added) + len(report.updated))
        return {"source": document.source, "chunks": report.chunks, "skipped": bool(report.skipped)}

    @api.delete("/documents/{source:path}", status_code=204)
    def delete_document(source: str) -> None:
        if not rag().store.delete_document(source):
            raise HTTPException(404, "document not found")

    @api.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> None:
        rag().sessions.clear(session_id)

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Content-Security-Policy": CSP})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.include_router(api)
    return app

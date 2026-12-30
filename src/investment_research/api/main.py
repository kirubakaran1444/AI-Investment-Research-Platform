"""FastAPI application factory with middleware and centralized exception handling."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from investment_research import __version__
from investment_research.api.routes import router
from investment_research.config.settings import Settings, get_settings
from investment_research.core.exceptions import AppError
from investment_research.core.logging import configure_logging, request_id_ctx
from investment_research.services.research_service import ResearchService

app_service: ResearchService | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    global app_service
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    app_service = ResearchService(cfg)

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "Local-first enterprise AI Investment Research Synthesis API with "
            "ChromaDB + BM25 Hybrid RAG, LangChain orchestration, Ollama SLM, "
            "Knowledge Graph, and Obsidian Second Brain."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(rid)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            request_id_ctx.reset(token)

    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "message": exc.message},
        )

    app.include_router(router)
    return app


app = create_app()

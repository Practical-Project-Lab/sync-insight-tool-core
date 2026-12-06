"""Sync Insight Core entry point for agentmem."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from secrets import compare_digest

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse

from app.routers.memory import core_error, router
from app.tools.agentmem import config, server

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    token_file = os.getenv("CORE_TOKEN_FILE")
    token = Path(token_file).read_bytes().strip() if token_file else b""
    if token_file and not token:
        raise RuntimeError("CORE_TOKEN_FILE is empty")
    app.state.core_token = b"Bearer " + token if token else None
    app.state.local_demo = not token_file and os.getenv("AGENTMEM_UNAUTHENTICATED_DEMO") == "1"
    settings = config.load(os.getenv("AGENTMEM_CONFIG", "agentmem.toml"))
    data_dir = os.getenv("AGENTMEM_DATA_DIR")
    if data_dir:
        settings["data"]["dir"] = str(Path(data_dir).expanduser().resolve())
    llm_on = os.getenv("AGENTMEM_ENABLE_LLM") == "1"
    if llm_on:
        config.setup_llm(settings)
    server.setup(settings, llm_on=llm_on, dense_on=False, log=False)
    app.state.agentmem_config = settings
    yield


app = FastAPI(title="Sync Insight Agent Memory Core", lifespan=lifespan)
app.include_router(router)


@app.middleware("http")
async def require_internal_bearer(request: Request, call_next):
    if request.url.path != "/health":
        expected = request.app.state.core_token
        supplied = request.headers.get("authorization", "").encode()
        if not request.app.state.local_demo and (expected is None or not compare_digest(expected, supplied)):
            return core_error(401, "UNAUTHORIZED", "Internal Core credential required")
    return await call_next(request)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "UP"}


@app.exception_handler(server.ApiError)
async def engine_error(_: Request, exc: server.ApiError) -> JSONResponse:
    if exc.code == "INTERNAL":
        log.warning("agentmem operation failed: %s", exc.code)
        return core_error(exc.status, exc.code, "Agent memory operation failed", exc.retryable)
    return core_error(exc.status, exc.code, exc.msg, exc.retryable)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
    return core_error(400, "INVALID_ARGUMENT", "Invalid request body")


@app.exception_handler(Exception)
async def internal_error(_: Request, exc: Exception) -> JSONResponse:
    log.error("Unhandled agentmem failure: %s", type(exc).__name__)
    return core_error(500, "INTERNAL", "Agent memory operation failed")

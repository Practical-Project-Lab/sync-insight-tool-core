"""HTTP transport for the vendored agentmem engine; no retrieval logic here."""
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from app.tools.agentmem import episode_store, mcp, server

router = APIRouter()
RESPONSE_BYTES = 2 * 1024 * 1024
PAGE_SIZE = 25


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    query: str = Field(min_length=1)
    scope: str | None = None


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="allow")
    repo_id: str | None = None
    project_path: str | None = None
    time_from: str | None = None
    time_to: str | None = None
    agents: list[str] | None = None
    episode_ids: list[str] | None = None
    exclude_ids: list[str] | None = None
    files: list[str] | None = None
    tools: list[str] | None = None


class SearchRequest(QueryRequest):
    filters: SearchFilters | None = None
    category: str | None = None
    as_of: str | None = None
    detail: str | list[str] | None = None
    cursor: str | None = None


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    feature: str = Field(min_length=1)
    scope: str | None = None


def core_error(status: int, code: str, message: str, retryable: bool = False) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message, "retryable": retryable}}, status_code=status
    )


def parameters(request: Request) -> dict[str, list[str]]:
    query: dict[str, list[str]] = {}
    for key, value in request.query_params.multi_items():
        query.setdefault(key, []).append(value)
    return query


def reply(result: tuple[int, Any]) -> JSONResponse:
    status, data = result
    rendered = JSONResponse(data, status_code=status)
    return rendered if len(rendered.body) <= RESPONSE_BYTES else oversized()


def oversized() -> JSONResponse:
    return core_error(413, "RESPONSE_TOO_LARGE", "Reduce limit, detail or l3_limit and retry")


@router.post("/v1/search")
def search(body: SearchRequest) -> JSONResponse:
    return reply(server.search(body.model_dump(exclude_unset=True)))


@router.post("/v1/answer")
def answer(body: QueryRequest) -> JSONResponse:
    return reply(server.answer(body.model_dump()))


@router.post("/v1/classify")
def classify(body: QueryRequest) -> JSONResponse:
    return reply(server.classify_ep(body.model_dump()))


@router.post("/v1/document_pack")
def document_pack(body: DocumentRequest) -> JSONResponse:
    return reply(server.document_pack(body.model_dump()))


@router.get("/v1/episodes")
def episodes(request: Request) -> JSONResponse:
    query = parameters(request)
    limit = server.int_of(query.get("limit", [None])[0], "limit", 1, 500, PAGE_SIZE)
    l3_limit = server.int_of(query.get("l3_limit", [None])[0], "l3_limit", 1, 50, 20)
    query.update(limit=[str(min(limit, PAGE_SIZE))], l3_limit=[str(l3_limit)])
    _, page = server.list_episodes(query)
    rendered = JSONResponse(page)
    if len(rendered.body) <= RESPONSE_BYTES:
        return rendered
    offset = episode_store.dec_cursor(query.get("cursor", [None])[0])
    while len(page["items"]) > 1:
        page["items"] = page["items"][:len(page["items"]) // 2]
        page["next_cursor"] = episode_store.enc_cursor(offset + len(page["items"]))
        rendered = JSONResponse(page)
        if len(rendered.body) <= RESPONSE_BYTES:
            return rendered
    return oversized()


@router.get("/v1/episodes/{episode_id}")
def episode(episode_id: str, request: Request) -> JSONResponse:
    return reply(server.get_episode(episode_id, parameters(request)))


@router.get("/v1/sessions/{session_id}")
def session(session_id: str) -> JSONResponse:
    return reply(server.get_session(session_id))


@router.get("/v1/categories")
def categories() -> list[dict[str, str]]:
    return [{"code": key, "label": value} for key, value in server.CATEGORIES.items()]


@router.post("/mcp", include_in_schema=False)
async def memory_mcp(request: Request) -> Response:
    try:
        message = await request.json()
    except ValueError:
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
    result = await run_in_threadpool(mcp.handle, request.app.state.agentmem_config, message)
    return Response(status_code=202) if result is None else JSONResponse(result)

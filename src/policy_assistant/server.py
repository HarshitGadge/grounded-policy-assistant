"""Serve the assistant to other programs: a JSON API and an MCP server in one FastAPI app.

* ``POST /ask`` answers a question, for any HTTP client.
* ``/mcp`` is an MCP server (Streamable HTTP, made with FastAPI's ``app.mcp()``), so an
  agent such as Claude Desktop, Claude Code or a LangGraph agent can call the assistant
  as a tool. It has two tools: ``ask_regulations`` and ``search_regulations``.
* ``GET /health`` says whether the index is loaded. It is the only open route.

Both ``/ask`` and the MCP tools need a bearer token, checked by the same
:class:`fastmcp.server.auth.AuthProvider`. That matters: FastAPI's own dependencies do
not run for MCP requests, so a token check written as a FastAPI dependency would leave
the tools open. The provider is passed to ``app.mcp(auth=...)`` for the tools, and the
``/ask`` route calls the same provider's ``verify_token``.

By default the provider is :class:`ApiKeyVerifier`, which accepts the keys it is given
(``GPA_API_KEY``) and compares them in constant time. A deployment that has an identity
provider can pass FastMCP's ``JWTVerifier`` (or any other provider) instead.

Install with the ``mcp`` extra (Python 3.11 or newer): ``pip install '.[mcp]'``.
"""

from __future__ import annotations

import hmac
import threading
from collections.abc import Iterable, Sequence
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken, AuthProvider, TokenVerifier
from pydantic import BaseModel, Field

from . import __version__
from .agent import PolicyAgent
from .demo import ecfr_link, view
from .index import Passage, PolicyIndex

MIN_KEY_LENGTH = 32
MAX_QUESTION_CHARS = 1000
MAX_K = 20

ASK_DESCRIPTION = (
    "Answer a question about U.S. regulations from the regulation text, with a citation "
    "for every claim. Returns `answered: true` with numbered claims and their sources "
    "(citation, text and an eCFR link), or `answered: false` with why it refused and the "
    "closest passages. A refusal means the retrieved regulation text doesn't support an "
    "answer, so don't fill the gap with a guess. This is not legal advice."
)
SEARCH_DESCRIPTION = (
    "Find the regulation passages closest to a query, best first, each with its citation, "
    "text, similarity score and an eCFR link. It doesn't answer; use ask_regulations for "
    "a cited answer."
)


class ApiKeyVerifier(TokenVerifier):
    """Accepts a bearer token that equals one of ``keys``.

    Keys must be at least :data:`MIN_KEY_LENGTH` characters, so a short guessable key
    can't be configured by mistake. Make one with
    ``python -c "import secrets; print(secrets.token_urlsafe(32))"``.
    """

    def __init__(self, keys: Iterable[str]):
        cleaned = [k.strip() for k in keys if k and k.strip()]
        if not cleaned:
            raise ValueError("no API key given; set GPA_API_KEY")
        short = [k for k in cleaned if len(k) < MIN_KEY_LENGTH]
        if short:
            raise ValueError(f"API keys must be at least {MIN_KEY_LENGTH} characters")
        super().__init__()
        self._keys = tuple(k.encode() for k in cleaned)

    def matches(self, token: str) -> bool:
        given = token.encode()
        # Compare with every key, so the time taken doesn't say which one nearly matched.
        found = False
        for key in self._keys:
            found |= hmac.compare_digest(given, key)
        return found

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token or not self.matches(token):
            return None
        return AccessToken(token=token, client_id="api-key", scopes=[])


# Module level, so FastAPI can resolve it in the (string) annotation of require_token.
_bearer = HTTPBearer(auto_error=False)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    parts: list[str] | None = Field(
        default=None, description="Only search these CFR parts, e.g. ['1005']"
    )


def _passage(p: Passage) -> dict[str, Any]:
    return {
        "citation": p.citation,
        "text": p.text,
        "score": round(p.score, 3),
        "link": ecfr_link(p),
    }


def index_parts(index: PolicyIndex) -> list[str]:
    """The CFR parts the index holds, read from its chunks' payloads."""
    found: set[str] = set()
    offset = None
    while True:
        points, offset = index.client.scroll(
            index.collection, limit=1000, offset=offset, with_payload=["part"]
        )
        found.update(str((pt.payload or {}).get("part", "")) for pt in points)
        if offset is None:
            break
    found.discard("")
    return sorted(found)


def create_app(
    agent: PolicyAgent,
    auth: AuthProvider,
    parts: Sequence[str] = (),
    title: str = "Grounded Policy Assistant",
) -> FastAPI:
    """The FastAPI app with ``/ask``, ``/health`` and the MCP server at ``/mcp``.

    ``parts`` are the CFR parts in the index (for example ``1005``). When given, a
    request for any other part is rejected instead of silently returning nothing.
    """
    if auth is None:
        raise ValueError("an auth provider is required; the MCP tools would be open without it")
    known = tuple(parts)
    lock = threading.Lock()  # the local Qdrant client and the answerers aren't thread-safe

    def check_parts(asked: Sequence[str] | None) -> list[str] | None:
        if not asked:
            return None
        if known:
            unknown = sorted(set(asked) - set(known))
            if unknown:
                raise ValueError(
                    f"unknown part(s) {', '.join(unknown)}; this index has {', '.join(known)}"
                )
        return list(asked)

    def answer(question: str, asked_parts: Sequence[str] | None) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("the question is empty")
        selected = check_parts(asked_parts)
        with lock:
            result = agent.ask(question, parts=selected)
        shown = view(result)
        return {
            "question": question,
            "status": result.status,
            "refusal_reason": result.reason or None,
            "answerer": result.answerer,
            **shown,
        }

    def search(question: str, k: int, asked_parts: Sequence[str] | None) -> list[dict]:
        selected = check_parts(asked_parts)
        with lock:
            passages = agent.index.search(question.strip(), k=k, parts=selected)
        return [_passage(p) for p in passages]

    app = FastAPI(title=title, version=__version__)

    async def require_token(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    ) -> AccessToken:
        token = credentials.credentials if credentials else ""
        access = await auth.verify_token(token) if token else None
        if access is None:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "a valid bearer token is required",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return access

    @app.get("/health")
    def health() -> dict[str, Any]:
        with lock:
            chunks = agent.index.count()
        return {"status": "ok", "chunks": chunks, "parts": list(known)}

    @app.post("/ask", dependencies=[Depends(require_token)])
    def ask(request: AskRequest) -> dict[str, Any]:
        try:
            return answer(request.question, request.parts)
        except ValueError as err:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(err)) from None
        except RuntimeError as err:  # a model error, including OpenRouter's
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, f"the model couldn't answer: {err}"
            ) from None

    mcp = app.mcp(auth=auth)
    scope = f" It covers these CFR parts: {', '.join(known)}." if known else ""
    read_only = {"readOnlyHint": True, "openWorldHint": False}

    @mcp.tool(description=ASK_DESCRIPTION + scope, annotations=read_only)
    def ask_regulations(
        question: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_QUESTION_CHARS,
                description="A question about U.S. regulations, in plain English.",
            ),
        ],
        parts: Annotated[
            list[str] | None,
            Field(description="Only search these CFR parts, such as ['1005']. Optional."),
        ] = None,
    ) -> dict[str, Any]:
        try:
            return answer(question, parts)
        except ValueError as err:
            raise ToolError(str(err)) from None
        except RuntimeError as err:
            raise ToolError(f"the model couldn't answer just now: {err}") from None

    @mcp.tool(description=SEARCH_DESCRIPTION + scope, annotations=read_only)
    def search_regulations(
        query: Annotated[
            str,
            Field(min_length=1, max_length=MAX_QUESTION_CHARS, description="What to look for."),
        ],
        k: Annotated[int, Field(ge=1, le=MAX_K, description="How many passages.")] = 5,
        parts: Annotated[
            list[str] | None,
            Field(description="Only search these CFR parts, such as ['1002']. Optional."),
        ] = None,
    ) -> list[dict[str, Any]]:
        try:
            return search(query, k, parts)
        except ValueError as err:
            raise ToolError(str(err)) from None

    return app

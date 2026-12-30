"""The JSON API and the MCP server. The MCP tests start the app on a real port and call it
with FastMCP's client over Streamable HTTP, the way an agent would."""

import asyncio
import socket
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastmcp", reason="the mcp extra needs Python 3.11+")
uvicorn = pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient  # noqa: E402
from fastmcp import Client  # noqa: E402
from fastmcp.client.auth import BearerAuth  # noqa: E402
from fastmcp.exceptions import ToolError  # noqa: E402

from policy_assistant import cli, demo  # noqa: E402
from policy_assistant.agent import PolicyAgent  # noqa: E402
from policy_assistant.answerers import ExtractiveAnswerer  # noqa: E402
from policy_assistant.server import ApiKeyVerifier, create_app, index_parts  # noqa: E402

XML = (Path(__file__).parent / "fixtures" / "part-9999.xml").read_bytes()
KEY = "k" * 40
OTHER = "o" * 40


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("server-corpus")
    return demo.build_index(
        folder, "2026-01-01", "hashing-512", [(99, "9999")], fetch=lambda t, p, d: XML
    )


@pytest.fixture(scope="module")
def app(index):
    agent = PolicyAgent(index, ExtractiveAnswerer(), k=5)
    return create_app(agent, ApiKeyVerifier([KEY]), parts=index_parts(index))


@pytest.fixture(scope="module")
def api(app):
    with TestClient(app) as client:
        yield client


# -- the key check -------------------------------------------------------------------


def test_the_verifier_needs_a_long_key():
    with pytest.raises(ValueError, match="GPA_API_KEY"):
        ApiKeyVerifier([])
    with pytest.raises(ValueError, match="GPA_API_KEY"):
        ApiKeyVerifier(["", "  "])
    with pytest.raises(ValueError, match="at least 32"):
        ApiKeyVerifier(["short"])


def test_the_verifier_accepts_only_its_keys():
    verifier = ApiKeyVerifier([KEY, OTHER])
    assert verifier.matches(KEY)
    assert verifier.matches(OTHER)
    assert not verifier.matches(KEY[:-1])
    assert not verifier.matches(KEY + "k")
    assert asyncio.run(verifier.verify_token(KEY)).client_id == "api-key"
    assert asyncio.run(verifier.verify_token("wrong")) is None
    assert asyncio.run(verifier.verify_token("")) is None


def test_the_app_refuses_to_start_without_auth(index):
    agent = PolicyAgent(index, ExtractiveAnswerer())
    with pytest.raises(ValueError, match="auth provider is required"):
        create_app(agent, None)


def test_index_parts_lists_the_parts_in_the_index(index):
    assert index_parts(index) == ["9999"]


# -- the JSON API ----------------------------------------------------------------------


def test_health_is_open(api, index):
    r = api.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "chunks": index.count(), "parts": ["9999"]}


@pytest.mark.parametrize("headers", [{}, {"Authorization": f"Bearer {OTHER}"}])
def test_ask_needs_the_key(api, headers):
    r = api.post("/ask", json={"question": "What is a preauthorized transfer?"}, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def ask(api, question, **extra):
    return api.post(
        "/ask",
        json={"question": question, **extra},
        headers={"Authorization": f"Bearer {KEY}"},
    )


def test_ask_answers_with_citations(api):
    r = ask(api, "What is a preauthorized transfer?")
    assert r.status_code == 200
    body = r.json()
    assert body["answered"] is True
    assert body["status"] == "answered"
    assert body["refusal_reason"] is None
    assert body["answerer"] == "extractive"
    assert body["claims"][0]["text"].startswith("(i) Preauthorized transfer means")
    assert body["claims"][0]["marks"] == [1]
    assert body["sources"][0]["citation"] == "99 CFR 9999.2(i)"
    assert body["sources"][0]["link"].endswith("/title-99/section-9999.2")


def test_ask_says_why_it_refused(api):
    body = ask(api, "What is the capital of France?").json()
    assert body["answered"] is False
    assert body["status"] == "refused"
    assert body["refusal_reason"]
    assert body["why"] == demo.REFUSAL_LABEL[body["refusal_reason"]]


def test_ask_rejects_bad_input(api):
    assert ask(api, "").status_code == 422
    assert ask(api, "x" * 1001).status_code == 422
    assert ask(api, "   ").status_code == 422
    r = ask(api, "What is a preauthorized transfer?", parts=["1005"])
    assert r.status_code == 422
    assert "unknown part(s) 1005; this index has 9999" in r.json()["detail"]


def test_mcp_routes_stay_out_of_the_openapi_schema(api):
    paths = api.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/health", "/ask"}


# -- the MCP server, over HTTP ------------------------------------------------------------


@pytest.fixture(scope="module")
def mcp_url(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the server didn't start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=10)


def call(url, token, steps):
    async def run():
        async with Client(url, auth=BearerAuth(token) if token else None) as client:
            return await steps(client)

    return asyncio.run(run())


def test_mcp_lists_the_tools(mcp_url):
    async def steps(client):
        return {t.name: t for t in await client.list_tools()}

    tools = call(mcp_url, KEY, steps)
    assert set(tools) == {"ask_regulations", "search_regulations"}
    ask_tool = tools["ask_regulations"]
    assert "citation for every claim" in ask_tool.description
    assert "CFR parts: 9999" in ask_tool.description
    assert ask_tool.input_schema["required"] == ["question"]
    assert ask_tool.annotations.read_only_hint is True


def test_mcp_answers_with_citations(mcp_url):
    async def steps(client):
        return await client.call_tool(
            "ask_regulations", {"question": "What is a preauthorized transfer?"}
        )

    body = call(mcp_url, KEY, steps).structured_content
    assert body["answered"] is True
    assert body["sources"][0]["citation"] == "99 CFR 9999.2(i)"
    assert body["claims"][0]["marks"] == [1]


def test_mcp_refuses_out_of_scope(mcp_url):
    async def steps(client):
        return await client.call_tool(
            "ask_regulations", {"question": "What is the capital of France?"}
        )

    body = call(mcp_url, KEY, steps).structured_content
    assert body["answered"] is False
    assert body["refusal_reason"]


def test_mcp_search_returns_k_passages(mcp_url, index):
    async def steps(client):
        return await client.call_tool(
            "search_regulations", {"query": "preauthorized transfer", "k": 2}
        )

    result = call(mcp_url, KEY, steps)
    passages = result.structured_content["result"]
    assert len(passages) == 2
    assert passages[0]["citation"] == "99 CFR 9999.2(i)"
    assert {"citation", "text", "score", "link"} == set(passages[0])


def test_mcp_tool_errors_reach_the_client(mcp_url):
    async def steps(client):
        return await client.call_tool(
            "ask_regulations", {"question": "What is a transfer?", "parts": ["1005"]}
        )

    with pytest.raises(ToolError, match="unknown part"):
        call(mcp_url, KEY, steps)

    async def too_many(client):
        return await client.call_tool("search_regulations", {"query": "transfer", "k": 500})

    with pytest.raises(ToolError):
        call(mcp_url, KEY, too_many)


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
MCP_HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.mark.parametrize("token", [None, OTHER, KEY[:-1]])
def test_mcp_needs_the_key(api, mcp_url, token):
    """The point of app.mcp(auth=...): FastAPI's dependencies don't guard MCP requests."""
    headers = dict(MCP_HEADERS)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = api.post("/mcp", json=INITIALIZE, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Bearer")

    async def steps(client):
        return await client.list_tools()

    with pytest.raises(Exception):  # noqa: B017 - the client's error type varies by version
        call(mcp_url, token, steps)


def test_mcp_lets_the_key_in_at_the_http_level(api):
    headers = {**MCP_HEADERS, "Authorization": f"Bearer {KEY}"}
    r = api.post("/mcp", json=INITIALIZE, headers=headers)
    assert r.status_code == 200


# -- the command line ---------------------------------------------------------------------


def test_serve_needs_a_key(monkeypatch):
    monkeypatch.delenv("GPA_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="set GPA_API_KEY"):
        cli.main(["serve"])
    monkeypatch.setenv("GPA_API_KEY", "short")
    with pytest.raises(SystemExit, match="at least 32"):
        cli.main(["serve"])


def test_serve_needs_an_index(monkeypatch, tmp_path):
    monkeypatch.setenv("GPA_API_KEY", KEY)
    with pytest.raises(SystemExit, match="no index"):
        cli.main(["serve", "--qdrant", str(tmp_path / "missing")])


def test_serve_runs_the_app(monkeypatch, tmp_path):
    monkeypatch.setenv("GPA_API_KEY", KEY)
    corpus = tmp_path / "corpus"
    demo.build_index(corpus, "2026-01-01", "hashing-512", [(99, "9999")], fetch=lambda *a: XML)
    cli.main(
        ["index", "build", "--corpus", str(corpus), "--qdrant", str(tmp_path / "q")]
        + ["--model", "hashing-512"]
    )
    served = {}

    def fake_run(app, host, port, log_level):
        served.update(host=host, port=port)
        with TestClient(app) as client:
            served["health"] = client.get("/health").json()
            served["open"] = client.post("/ask", json={"question": "x"}).status_code

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert cli.main(["serve", "--qdrant", str(tmp_path / "q")]) == 0
    assert served["host"] == "127.0.0.1"
    assert served["port"] == 8000
    assert served["health"]["parts"] == ["9999"]
    assert served["open"] == 401

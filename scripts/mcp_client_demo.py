"""Call a running ``policy-assistant serve`` over MCP, the way an agent would, and write
what happened as Markdown.

    GPA_API_KEY=... policy-assistant serve --qdrant data/qdrant &
    GPA_API_KEY=... python scripts/mcp_client_demo.py --out examples/mcp-run.md

It connects with FastMCP's client over Streamable HTTP, lists the tools, asks an
in-scope and an out-of-scope question, searches once, and checks that a request without
the key is turned away. It exits non-zero if any of that doesn't behave as expected.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone

import httpx
from fastmcp import Client
from fastmcp.client.auth import BearerAuth

# The landing page's examples: the first the extractive answerer answers in CI's live job,
# the second is out of scope and should be refused.
QUESTIONS = (
    "When must a financial institution give a customer an annual privacy notice?",
    "Which credit card has the best travel rewards?",
)
SEARCH = "Can a creditor ask about an applicant's marital status?"


def block(value) -> str:
    return "```json\n" + json.dumps(value, indent=2) + "\n```"


async def run(url: str, key: str) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    problems: list[str] = []

    # 1. Without the key, the MCP endpoint answers 401 before any tool runs.
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "mcp-client-demo", "version": "1"},
        },
    }
    async with httpx.AsyncClient() as http:
        r = await http.post(
            url, json=initialize, headers={"Accept": "application/json, text/event-stream"}
        )
    lines += ["## Without the key", "", f"`POST {url}` with no token: HTTP {r.status_code}", ""]
    if r.status_code != 401:
        problems.append(f"expected 401 without a key, got {r.status_code}")

    async with Client(url, auth=BearerAuth(key)) as client:
        # 2. What an agent sees when it connects.
        tools = await client.list_tools()
        lines += ["## Tools the server offers", ""]
        for tool in tools:
            lines += [f"### `{tool.name}`", "", tool.description or "", ""]
            lines += ["Input schema:", "", block(tool.input_schema), ""]
        names = {t.name for t in tools}
        if names != {"ask_regulations", "search_regulations"}:
            problems.append(f"unexpected tools {sorted(names)}")

        # 3. Tool calls.
        bodies = []
        for question in QUESTIONS:
            result = await client.call_tool("ask_regulations", {"question": question})
            bodies.append(result.structured_content)
            lines += [f"## `ask_regulations`: {question}", "", block(bodies[-1]), ""]
        answered, refused = bodies
        if not answered.get("answered"):
            problems.append("the in-scope question was refused")
        if refused.get("answered"):
            problems.append("the out-of-scope question was answered")

        result = await client.call_tool("search_regulations", {"query": SEARCH, "k": 3})
        passages = result.structured_content["result"]
        lines += [f"## `search_regulations`: {SEARCH} (k = 3)", "", block(passages), ""]
        if len(passages) != 3:
            problems.append(f"search returned {len(passages)} passages, not 3")
    return lines, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    parser.add_argument("--out", help="write the Markdown here (default: print it)")
    args = parser.parse_args()
    key = os.environ.get("GPA_API_KEY", "").split(",")[0].strip()
    if not key:
        raise SystemExit("set GPA_API_KEY to the key the server was started with")

    lines, problems = asyncio.run(run(args.url, key))
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")  # noqa: UP017
    head = [
        "# An MCP client calling the Grounded Policy Assistant",
        "",
        f"Recorded {when} by `scripts/mcp_client_demo.py` against "
        "`policy-assistant serve` (extractive answerer, no model), over Streamable HTTP.",
        "",
    ]
    text = "\n".join(head + lines).rstrip() + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

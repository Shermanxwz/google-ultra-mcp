"""Official Google Gemini Notebook (NotebookLM) MCP client for Google Ultra MCP.

Connects to Google's hosted NotebookLM MCP endpoint (https://notebook.googleapis.com/mcp)
using Google Application Default Credentials (refresh_token) and exposes all official
notebook/source tools inside google-ultra-mcp.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from colab_official_mcp import _parse_mcp_http_body, sanitize_input_schema

OFFICIAL_NOTEBOOK_MCP_URL = os.environ.get(
    "GOOGLE_NOTEBOOK_MCP_URL", "https://notebook.googleapis.com/mcp"
)
DEFAULT_ADC_FILE = Path(
    os.environ.get(
        "GOOGLE_NOTEBOOK_ADC_FILE",
        "/etc/google-ultra-mcp/notebook-adc.json",
    )
)
DEFAULT_USER_PROJECT = os.environ.get(
    "GOOGLE_NOTEBOOK_USER_PROJECT", os.environ.get("GOOGLE_CLOUD_PROJECT", "")
)
TOKEN_URI = "https://oauth2.googleapis.com/token"
PROTOCOL_VERSION = "2025-03-26"


class OfficialNotebookMCPClient:
    def __init__(
        self,
        *,
        mcp_url: str = OFFICIAL_NOTEBOOK_MCP_URL,
        adc_file: Path = DEFAULT_ADC_FILE,
        user_project: str = DEFAULT_USER_PROJECT,
        tools_cache_ttl: float = 300.0,
    ) -> None:
        self.mcp_url = mcp_url
        self.adc_file = Path(adc_file)
        self.user_project = user_project
        self.tools_cache_ttl = tools_cache_ttl
        self._client: httpx.AsyncClient | None = None
        self._token_lock = asyncio.Lock()
        self._tools_lock = asyncio.Lock()
        self._access_token: str | None = None
        self._token_expiry: float = 0.0
        self._tools_cache: list[dict[str, Any]] = []
        self._tool_names: set[str] = set()
        self._tools_cached_at: float = 0.0
        self._rpc_id: int = 0

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                http2=False,
                follow_redirects=False,
                timeout=httpx.Timeout(connect=15.0, read=120.0, write=60.0, pool=15.0),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def has_tool(self, name: str) -> bool:
        return name in self._tool_names

    async def _get_access_token(self, *, force_refresh: bool = False) -> str:
        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._access_token and now < self._token_expiry - 60:
                return self._access_token
            if not self.adc_file.exists():
                raise RuntimeError(f"Notebook ADC file not found: {self.adc_file}")
            creds = json.loads(self.adc_file.read_text(encoding="utf-8"))
            resp = await self._get_client().post(
                TOKEN_URI,
                data={
                    "client_id": creds["client_id"],
                    "client_secret": creds["client_secret"],
                    "refresh_token": creds["refresh_token"],
                    "grant_type": "refresh_token",
                },
                timeout=20.0,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Google OAuth refresh failed ({resp.status_code}): {resp.text[:200]}"
                )
            data = resp.json()
            token = data.get("access_token")
            if not token:
                raise RuntimeError("Google OAuth refresh returned no access_token")
            self._access_token = str(token)
            self._token_expiry = time.monotonic() + float(data.get("expires_in", 3600))
            return self._access_token

    async def _rpc(
        self, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self._rpc_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._rpc_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        last_err: Exception | None = None
        for attempt in range(2):
            token = await self._get_access_token(force_refresh=(attempt == 1))
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": PROTOCOL_VERSION,
            }
            if self.user_project:
                headers["x-goog-user-project"] = self.user_project
            resp = await self._get_client().post(
                self.mcp_url,
                headers=headers,
                json=payload,
            )
            if resp.status_code == 401 and attempt == 0:
                continue
            if resp.status_code != 200:
                last_err = RuntimeError(
                    f"Notebook MCP HTTP {resp.status_code}: {resp.text[:300]}"
                )
                break
            body = _parse_mcp_http_body(
                resp.headers.get("content-type", "application/json"), resp.text
            )
            if "error" in body and body["error"]:
                err = body["error"]
                raise RuntimeError(
                    f"Notebook MCP RPC error {err.get('code')}: {err.get('message')}"
                )
            return body.get("result") or {}
        raise last_err or RuntimeError("Notebook MCP RPC failed")

    async def list_official_tools(
        self, *, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        async with self._tools_lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._tools_cache
                and (now - self._tools_cached_at) < self.tools_cache_ttl
            ):
                return list(self._tools_cache)
            try:
                res = await self._rpc("tools/list", {})
                raw_tools = res.get("tools") or []
                normalized: list[dict[str, Any]] = []
                names: set[str] = set()
                for t in raw_tools:
                    if not isinstance(t, dict) or not t.get("name"):
                        continue
                    name = str(t["name"])
                    desc = str(t.get("description") or "").strip()
                    if not desc.startswith("[Gemini Notebook]"):
                        desc = f"[Gemini Notebook] {desc}" if desc else "[Gemini Notebook]"
                    schema = sanitize_input_schema(t.get("inputSchema"))
                    item = {
                        "name": name,
                        "description": desc,
                        "inputSchema": schema,
                    }
                    if t.get("annotations"):
                        item["annotations"] = t["annotations"]
                    normalized.append(item)
                    names.add(name)
                if normalized:
                    self._tools_cache = normalized
                    self._tool_names = names
                    self._tools_cached_at = now
                return list(self._tools_cache)
            except Exception:
                return list(self._tools_cache)

    async def call_official_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return await self._rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )

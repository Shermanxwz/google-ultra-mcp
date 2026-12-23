#!/usr/bin/env python3
"""Loopback OAuth 2.0 client-credentials bridge for agent-web Colab inference."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route


class BridgeConfigError(ValueError):
    """Raised when loopback or least-privilege configuration invariants fail."""


def _require_secret_file(path_str: str) -> tuple[str, float]:
    path = Path(path_str)
    st = path.stat()
    if st.st_mode & 0o077:
        raise BridgeConfigError(f"Secret file must not be group/world accessible: {path}")
    secret = path.read_text(encoding="utf-8").strip()
    if not secret or any(ch in secret for ch in "\r\n\0"):
        raise BridgeConfigError(f"Invalid secret content in {path}")
    return secret, st.st_mtime


def load_bridge_env(env: dict[str, str] | None = None) -> dict[str, Any]:
    src = env if env is not None else os.environ
    host = src.get("COLAB_INFER_BRIDGE_HOST", "127.0.0.1").strip()
    port = int(src.get("COLAB_INFER_BRIDGE_PORT", "18771"))
    if host != "127.0.0.1" or not (1 <= port <= 65535):
        raise BridgeConfigError("Bridge must bind explicit IPv4 loopback 127.0.0.1")
    gateway_base = src.get("COLAB_INFER_GATEWAY_BASE_URL", "http://127.0.0.1:18770").strip().rstrip("/")
    gw = urlsplit(gateway_base)
    if gw.scheme != "http" or gw.hostname != "127.0.0.1" or not gw.port:
        raise BridgeConfigError("Gateway base URL must target explicit IPv4 loopback")
    token_url = src.get("COLAB_INFER_TOKEN_URL", "").strip()
    tu = urlsplit(token_url)
    if tu.username or tu.password or not tu.netloc or (tu.scheme != "https" and tu.hostname != "127.0.0.1"):
        raise BridgeConfigError("Token URL must be HTTPS or explicit IPv4 loopback without embedded credentials")
    resource = src.get("COLAB_INFER_RESOURCE", "").strip()
    ru = urlsplit(resource)
    if ru.scheme != "https" or not ru.netloc or not ru.path.endswith("/google-ultra/colab"):
        raise BridgeConfigError("Resource must be the dedicated HTTPS /google-ultra/colab identifier")
    scope = src.get("COLAB_INFER_SCOPE", "google_ultra_colab_infer").strip()
    if scope != "google_ultra_colab_infer":
        raise BridgeConfigError("Bridge scope must be exclusively google_ultra_colab_infer")
    client_id = src.get("COLAB_INFER_CLIENT_ID", "").strip()
    client_secret_file = src.get("COLAB_INFER_CLIENT_SECRET_FILE", "").strip()
    channel_secret_file = src.get("COLAB_INFER_CHANNEL_SECRET_FILE", "").strip()
    if not client_id or not client_secret_file or not channel_secret_file:
        raise BridgeConfigError("Client ID, client secret file, and channel secret file are required")
    _require_secret_file(client_secret_file)
    _require_secret_file(channel_secret_file)
    return {
        "host": host,
        "port": port,
        "gateway_base": gateway_base,
        "token_url": token_url,
        "resource": resource,
        "scope": scope,
        "client_id": client_id,
        "client_secret_file": client_secret_file,
        "channel_secret_file": channel_secret_file,
    }


def create_bridge_app(cfg: dict[str, Any], client: httpx.AsyncClient | None = None) -> Starlette:
    token_lock = asyncio.Lock()
    token_cache: dict[str, Any] = {"access_token": None, "expires_at": 0.0}
    secret_cache: dict[str, Any] = {"channel": None, "channel_mtime": -1.0, "client": None, "client_mtime": -1.0}

    def _get_channel_secret() -> str:
        p = Path(cfg["channel_secret_file"])
        mt = p.stat().st_mtime
        if secret_cache["channel"] is None or mt != secret_cache["channel_mtime"]:
            val, mt = _require_secret_file(cfg["channel_secret_file"])
            secret_cache["channel"] = val
            secret_cache["channel_mtime"] = mt
        return secret_cache["channel"]

    def _get_client_secret() -> str:
        p = Path(cfg["client_secret_file"])
        mt = p.stat().st_mtime
        if secret_cache["client"] is None or mt != secret_cache["client_mtime"]:
            val, mt = _require_secret_file(cfg["client_secret_file"])
            secret_cache["client"] = val
            secret_cache["client_mtime"] = mt
        return secret_cache["client"]

    async def _mint_oauth_token(http_client: httpx.AsyncClient, *, force: bool = False) -> str:
        now = time.monotonic()
        if not force and token_cache["access_token"] and now < token_cache["expires_at"]:
            return token_cache["access_token"]
        async with token_lock:
            now = time.monotonic()
            if not force and token_cache["access_token"] and now < token_cache["expires_at"]:
                return token_cache["access_token"]
            resp = await http_client.post(
                cfg["token_url"],
                data={
                    "grant_type": "client_credentials",
                    "client_id": cfg["client_id"],
                    "client_secret": _get_client_secret(),
                    "resource": cfg["resource"],
                    "scope": cfg["scope"],
                },
                headers={"Accept": "application/json"},
                timeout=10.0,
            )
            if resp.status_code != 200:
                raise PermissionError(f"token_endpoint_{resp.status_code}")
            payload = resp.json()
            if not isinstance(payload, dict) or payload.get("refresh_token"):
                raise PermissionError("invalid_token_grant")
            access_token = payload.get("access_token")
            expires_in = payload.get("expires_in", 300)
            if (not isinstance(access_token, str) or not access_token
                    or type(expires_in) not in (int, float) or not math.isfinite(expires_in) or expires_in <= 0):
                raise PermissionError("invalid_token_fields")
            ttl = max(1.0, min(float(expires_in) - 30.0, 270.0)) if expires_in > 35 else max(1.0, float(expires_in) * 0.5)
            token_cache["access_token"] = access_token
            token_cache["expires_at"] = time.monotonic() + ttl
            return access_token

    async def proxy(request: Request) -> Response:
        auth = request.headers.get("authorization", "")
        supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        try:
            expected = _get_channel_secret()
        except Exception:
            return JSONResponse({"error": {"message": "Bridge secret unavailable", "type": "server_error"}}, status_code=500)
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            return JSONResponse({"error": "invalid_token"}, status_code=401)

        http_client: httpx.AsyncClient = getattr(request.app.state, "client", None) or client
        rest = request.path_params.get("rest", "")
        target_url = f"{cfg['gateway_base']}/colab-v1/{rest}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"
        body = await request.body()

        base_headers: dict[str, str] = {}
        for h in ("content-type", "accept", "x-session-id"):
            val = request.headers.get(h)
            if val:
                base_headers[h] = val

        upstream_resp: httpx.Response | None = None
        for attempt in range(2):
            try:
                oauth_token = await _mint_oauth_token(http_client, force=(attempt > 0))
            except Exception:
                return JSONResponse({"error": {"message": "OAuth token acquisition failed", "type": "oauth_error"}}, status_code=502)
            req = http_client.build_request(
                method=request.method,
                url=target_url,
                headers={**base_headers, "Authorization": f"Bearer {oauth_token}"},
                content=body,
                timeout=httpx.Timeout(connect=10.0, read=1500.0, write=60.0, pool=15.0),
            )
            try:
                upstream_resp = await http_client.send(req, stream=True)
            except httpx.TimeoutException:
                return JSONResponse({"error": {"message": "Colab gateway timeout", "type": "upstream_timeout"}}, status_code=504)
            except httpx.TransportError:
                return JSONResponse({"error": {"message": "Colab gateway unavailable", "type": "upstream_unavailable"}}, status_code=502)
            if upstream_resp.status_code == 401 and attempt == 0:
                await upstream_resp.aclose()
                upstream_resp = None
                continue
            break

        assert upstream_resp is not None
        resp_headers = {}
        for h in ("content-type", "cache-control"):
            val = upstream_resp.headers.get(h)
            if val:
                resp_headers[h] = val

        if resp_headers.get("content-type", "").startswith("text/event-stream"):
            async def sse_body():
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                finally:
                    await upstream_resp.aclose()
            return StreamingResponse(sse_body(), status_code=upstream_resp.status_code, headers=resp_headers)

        raw = await upstream_resp.aread()
        await upstream_resp.aclose()
        return Response(content=raw, status_code=upstream_resp.status_code, headers=resp_headers)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        owns = client is None
        app.state.client = client or httpx.AsyncClient(follow_redirects=False, http2=False)
        try:
            yield
        finally:
            if owns:
                await app.state.client.aclose()

    return Starlette(
        routes=[
            Route("/colab-v1/{rest:path}", proxy, methods=["GET", "POST"]),
            Route("/v1/{rest:path}", proxy, methods=["GET", "POST"]),
        ],
        lifespan=lifespan,
    )


def main() -> None:
    cfg = load_bridge_env()
    app = create_bridge_app(cfg)
    uvicorn.run(app, host=cfg["host"], port=cfg["port"], log_level="warning")


if __name__ == "__main__":
    main()

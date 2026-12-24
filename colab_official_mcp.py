"""Dynamic official Google Colab MCP (`https://colaboratory.googleapis.com/mcp`) bridge.

Provides:
1. Direct ADC OAuth2 token acquisition/caching without spawning `gcloud` subprocesses.
2. Live `tools/list` discovery from Google's hosted `colaboratory.googleapis.com/mcp`
   with TTL caching and JSON-Schema sanitization so future official Google updates
   (new tools, parameters, specs, descriptions) propagate automatically.
3. Pass-through `tools/call` forwarding under the `colab_api_<name>` namespace with
   safety guards protecting the active `gguf-llm` inference runtime.
4. Official runtime proxy binary/text file operations (`PUT /api/contents/{path}`
   with automatic chunking and `GET /files/{path}` downloads) using `get_runtime`'s
   `connectionInfo.url` and `X-Colab-Runtime-Proxy-Token`.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

OFFICIAL_COLAB_MCP_URL = os.environ.get(
    "COLAB_OFFICIAL_MCP_URL",
    "https://colaboratory.googleapis.com/mcp",
)
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
TOOL_PREFIX = "colab_api_"
DEFAULT_TOOLS_CACHE_TTL_SECONDS = 900.0  # 15 min live refresh window
DEFAULT_TIMEOUT_SECONDS = 120.0
EXECUTE_CODE_TIMEOUT_SECONDS = 630.0  # Official execute_code ceiling is 600s
UPLOAD_CHUNK_RAW_BYTES = 18 * 1024 * 1024  # ~24 MiB base64 JSON, well under 50 MB limit
MAX_DOWNLOAD_INLINE_BYTES = 5 * 1024 * 1024  # 5 MiB inline base64/text cap

PROTECTED_LLM_SESSION_NAME = "gguf-llm"
PROTECTED_CODE_PATTERNS = (
    "colab_llm_worker",
    "llama-server",
    "llm_config.json",
    "pkill",
    "killall",
)


def sanitize_input_schema(schema: Any) -> dict[str, Any]:
    """Dereference local $defs/$ref and strip vendor keywords for broad MCP client compatibility."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    defs: dict[str, Any] = {}
    if isinstance(schema.get("definitions"), dict):
        defs.update(schema["definitions"])
    if isinstance(schema.get("$defs"), dict):
        defs.update(schema["$defs"])

    def walk(node: Any, seen_refs: frozenset[str], depth: int) -> Any:
        if not isinstance(node, dict):
            return node
        if depth > 6:
            return {"type": "object", "additionalProperties": True}

        ref = node.get("$ref")
        if isinstance(ref, str):
            ref_name = ""
            if ref.startswith("#/$defs/"):
                ref_name = ref[len("#/$defs/"):]
            elif ref.startswith("#/definitions/"):
                ref_name = ref[len("#/definitions/"):]
            if not ref_name or ref_name in seen_refs or not isinstance(defs.get(ref_name), dict):
                return {
                    "type": "object",
                    "description": f"Nested {ref_name} object" if ref_name else "Object",
                    "additionalProperties": True,
                }
            resolved = walk(defs[ref_name], seen_refs | {ref_name}, depth + 1)
            # Preserve sibling description on the referencing property when present.
            if isinstance(resolved, dict) and isinstance(node.get("description"), str):
                desc = node["description"]
                resolved = {**resolved, "description": desc[:217] + "..." if len(desc) > 220 else desc}
            return resolved

        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "definitions", "$schema", "$id", "examples", "readOnly") or k.startswith("x-"):
                continue
            if k == "const":
                out["enum"] = [v]
                continue
            if k == "description" and isinstance(v, str):
                out["description"] = v[:217] + "..." if len(v) > 220 else v
                continue
            if k == "properties" and isinstance(v, dict):
                out["properties"] = {pk: walk(pv, seen_refs, depth + 1) for pk, pv in v.items()}
                continue
            if k == "items":
                if isinstance(v, list):
                    out["items"] = [walk(it, seen_refs, depth + 1) for it in v]
                else:
                    out["items"] = walk(v, seen_refs, depth + 1)
                continue
            if k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                non_null = [b for b in v if not (isinstance(b, dict) and b.get("type") == "null")]
                if len(non_null) == 1:
                    unwrapped = walk(non_null[0], seen_refs, depth + 1)
                    if isinstance(unwrapped, dict):
                        out.update(unwrapped)
                        continue
                out[k] = [walk(b, seen_refs, depth + 1) for b in v[:6]]
                continue
            if k == "additionalProperties" and isinstance(v, dict):
                out["additionalProperties"] = walk(v, seen_refs, depth + 1)
                continue
            out[k] = v

        if "type" not in out and "properties" in out:
            out["type"] = "object"
        return out

    cleaned = walk(schema, frozenset(), 0)
    if not isinstance(cleaned, dict):
        return {"type": "object", "properties": {}}
    if "type" not in cleaned:
        cleaned["type"] = "object"
    if cleaned.get("type") == "object" and "properties" not in cleaned:
        cleaned["properties"] = {}
    return cleaned


def normalize_official_tool(tool: dict[str, Any]) -> dict[str, Any] | None:
    """Wrap one upstream official Colab MCP tool under the `colab_api_` namespace."""
    raw_name = str(tool.get("name") or "").strip()
    if not raw_name:
        return None
    desc = str(tool.get("description") or "").strip()
    if len(desc) > 540:
        desc = desc[:537] + "..."
    prefixed_desc = f"[Official Colab MCP: {raw_name}] {desc}" if desc else f"[Official Colab MCP: {raw_name}]"

    raw_ann = tool.get("annotations") if isinstance(tool.get("annotations"), dict) else {}
    read_only = bool(raw_ann.get("readOnlyHint", False))
    annotations: dict[str, Any] = {
        "readOnlyHint": read_only,
        "openWorldHint": bool(raw_ann.get("openWorldHint", True)),
    }
    if not read_only:
        annotations["destructiveHint"] = bool(raw_ann.get("destructiveHint", False))
        annotations["idempotentHint"] = bool(raw_ann.get("idempotentHint", False))

    title = str(tool.get("title") or "").strip()
    if not title:
        title = "Official Colab: " + raw_name.replace("_", " ").title()

    return {
        "name": f"{TOOL_PREFIX}{raw_name}",
        "title": title,
        "description": prefixed_desc,
        "inputSchema": sanitize_input_schema(tool.get("inputSchema")),
        "annotations": annotations,
    }


def _parse_mcp_http_body(content_type: str, raw_text: str) -> dict[str, Any]:
    """Parse either direct JSON or SSE (`text/event-stream`) MCP response body."""
    if "text/event-stream" in (content_type or "").lower():
        data_lines: list[str] = []
        last_json: dict[str, Any] | None = None
        for line in raw_text.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            elif not line.strip() and data_lines:
                chunk = "\n".join(data_lines).strip()
                data_lines.clear()
                if chunk:
                    try:
                        parsed = json.loads(chunk)
                        if isinstance(parsed, dict):
                            last_json = parsed
                    except json.JSONDecodeError:
                        pass
        if data_lines:
            chunk = "\n".join(data_lines).strip()
            if chunk:
                parsed = json.loads(chunk)
                if isinstance(parsed, dict):
                    last_json = parsed
        if last_json is not None:
            return last_json
        raise ValueError("Empty SSE response from official Colab MCP")
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Non-object JSON response from official Colab MCP")
    return parsed


def _redact_connection_tokens(obj: Any) -> Any:
    """Strip short-lived runtime proxy tokens from summary responses like `colab_usage`."""
    if isinstance(obj, list):
        return [_redact_connection_tokens(item) for item in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "connectionInfo" and isinstance(v, dict):
                out[k] = {
                    ck: ("<redacted>" if ck == "token" else cv)
                    for ck, cv in v.items()
                }
            else:
                out[k] = _redact_connection_tokens(v)
        return out
    return obj


def _extract_runtime_id(name_or_id: str) -> str:
    """Normalize `runtimes/{id}` or `runtimes/{id}/sessions/{sid}` to `{id}`."""
    text = (name_or_id or "").strip().strip("/")
    if not text:
        return ""
    parts = text.split("/")
    if len(parts) >= 2 and parts[0] == "runtimes":
        return parts[1]
    return parts[0]


def get_protected_llm_runtime_ids(sessions_file: Path | None = None) -> set[str]:
    """Read active `gguf-llm` endpoint identifier(s) from colab-cli's sessions store."""
    path = sessions_file or (Path.home() / ".config/colab-cli/sessions.json")
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()

    entries: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if PROTECTED_LLM_SESSION_NAME in data and isinstance(data[PROTECTED_LLM_SESSION_NAME], dict):
            entries.append(data[PROTECTED_LLM_SESSION_NAME])
        elif isinstance(data.get("sessions"), dict) and isinstance(data["sessions"].get(PROTECTED_LLM_SESSION_NAME), dict):
            entries.append(data["sessions"][PROTECTED_LLM_SESSION_NAME])
        elif isinstance(data.get("sessions"), list):
            entries.extend(x for x in data["sessions"] if isinstance(x, dict) and x.get("name") == PROTECTED_LLM_SESSION_NAME)
    elif isinstance(data, list):
        entries.extend(x for x in data if isinstance(x, dict) and x.get("name") == PROTECTED_LLM_SESSION_NAME)

    protected: set[str] = set()
    for entry in entries:
        for field in ("endpoint", "runtime_id", "runtime"):
            val = str(entry.get(field) or "").strip()
            if val:
                protected.add(val)
                rid = _extract_runtime_id(val)
                if rid:
                    protected.add(rid)
    return protected


def _sanitize_remote_path(remote_path: str) -> str:
    """Normalize a remote Colab path for `/api/contents/{path}` and `/files/{path}`."""
    cleaned = (remote_path or "").strip()
    if cleaned in ("", ".", "/"):
        return ""
    # Strip leading /content/ if user passed absolute Colab working dir path, or leading /
    cleaned = cleaned.lstrip("/")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError("remote_path must not contain '..' path traversal segments")
    return "/".join(parts)


class OfficialColabMCPClient:
    """Async client for Google's hosted `https://colaboratory.googleapis.com/mcp`."""

    def __init__(
        self,
        *,
        adc_path: str | Path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / ".config/gcloud/application_default_credentials.json")),
        quota_project: str = os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
        endpoint_url: str = OFFICIAL_COLAB_MCP_URL,
        cache_ttl_seconds: float = DEFAULT_TOOLS_CACHE_TTL_SECONDS,
        sessions_file: Path | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.adc_path = Path(adc_path)
        self.quota_project = quota_project
        self.endpoint_url = endpoint_url
        self.cache_ttl_seconds = cache_ttl_seconds
        self.sessions_file = sessions_file
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._token: str | None = None
        self._token_expiry: float = 0.0
        self._token_lock = asyncio.Lock()
        self._tools_cache: list[dict[str, Any]] = []
        self._tools_cache_ts: float = 0.0
        self._tools_raw_names: set[str] = set()
        self._tools_lock = asyncio.Lock()
        self._req_counter = 0

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(timeout=httpx.Timeout(DEFAULT_TIMEOUT_SECONDS, connect=15.0))
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    async def _get_access_token(self, *, force_refresh: bool = False) -> tuple[str, str]:
        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._token and now < self._token_expiry - 60.0:
                return self._token, self.quota_project

            if not self.adc_path.is_file():
                raise RuntimeError(f"ADC credentials file not found: {self.adc_path}")
            adc = json.loads(self.adc_path.read_text(encoding="utf-8"))
            quota_project = (self.quota_project or "").strip() or str(adc.get("quota_project_id") or "").strip()
            client_id = str(adc.get("client_id") or "").strip()
            client_secret = str(adc.get("client_secret") or "").strip()
            refresh_token = str(adc.get("refresh_token") or "").strip()
            if not (client_id and client_secret and refresh_token):
                raise RuntimeError("ADC file is missing client_id, client_secret, or refresh_token")

            client = self._get_client()
            resp = await client.post(
                OAUTH_TOKEN_URL,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=20.0,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"ADC token refresh failed (HTTP {resp.status_code})")
            payload = resp.json()
            access_token = str(payload.get("access_token") or "").strip()
            if not access_token:
                raise RuntimeError("ADC token refresh returned empty access_token")
            expires_in = float(payload.get("expires_in") or 3500.0)
            self._token = access_token
            self._token_expiry = now + max(120.0, expires_in)
            self.quota_project = quota_project
            return access_token, quota_project

    async def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        self._req_counter += 1
        req_id = self._req_counter
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params

        client = self._get_client()
        for attempt in range(2):
            token, quota_project = await self._get_access_token(force_refresh=(attempt == 1))
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "X-Goog-User-Project": quota_project,
            }
            resp = await client.post(self.endpoint_url, json=body, headers=headers, timeout=timeout)
            if resp.status_code == 401 and attempt == 0:
                continue
            if resp.status_code >= 400:
                # Official MCP sometimes embeds a valid JSON-RPC error/result body even on 4xx.
                try:
                    parsed_err = _parse_mcp_http_body(resp.headers.get("content-type", ""), resp.text)
                    if "result" in parsed_err or "error" in parsed_err:
                        return parsed_err
                except Exception:
                    pass
                raise RuntimeError(f"Official Colab MCP HTTP {resp.status_code}: {resp.text[:400]}")
            return _parse_mcp_http_body(resp.headers.get("content-type", ""), resp.text)
        raise RuntimeError("Official Colab MCP authentication failed after token refresh")

    async def list_official_tools(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        """Return sanitized official tools under `colab_api_*`, refreshing dynamically on TTL."""
        now = time.monotonic()
        if not force_refresh and self._tools_cache and self._tools_cache_ts > 0.0 and (now - self._tools_cache_ts) < self.cache_ttl_seconds:
            return copy.deepcopy(self._tools_cache)

        async with self._tools_lock:
            now = time.monotonic()
            if not force_refresh and self._tools_cache and self._tools_cache_ts > 0.0 and (now - self._tools_cache_ts) < self.cache_ttl_seconds:
                return copy.deepcopy(self._tools_cache)
            try:
                resp = await self._rpc("tools/list", {}, timeout=20.0)
                raw_tools = (resp.get("result") or {}).get("tools") or []
                normalized: list[dict[str, Any]] = []
                raw_names: set[str] = set()
                for tool in raw_tools:
                    if not isinstance(tool, dict):
                        continue
                    item = normalize_official_tool(tool)
                    if item is not None:
                        normalized.append(item)
                        raw_names.add(str(tool.get("name") or "").strip())
                if normalized:
                    self._tools_cache = normalized
                    self._tools_raw_names = raw_names
                    self._tools_cache_ts = time.monotonic()
            except Exception:
                # Graceful degradation: keep last-known snapshot rather than breaking local tools.
                pass
            return copy.deepcopy(self._tools_cache)

    def _check_protected_runtime(self, official_name: str, arguments: dict[str, Any]) -> str | None:
        protected = get_protected_llm_runtime_ids(self.sessions_file)
        if not protected:
            return None

        target_candidates: list[str] = []
        for field in ("name", "runtime", "session", "parent"):
            val = str(arguments.get(field) or "").strip()
            if val:
                target_candidates.append(val)
                rid = _extract_runtime_id(val)
                if rid:
                    target_candidates.append(rid)

        hits_protected = any(cand in protected for cand in target_candidates)
        if not hits_protected:
            return None

        if official_name in ("delete_runtime", "delete_session"):
            return (
                "Protected runtime: this runtime backs the active 'gguf-llm' inference server. "
                "Use `colab_llm_stop` instead so the SSH forwarder and gateway state shut down cleanly."
            )
        if official_name == "execute_code":
            code_str = str(arguments.get("code") or "")
            if any(pat in code_str for pat in PROTECTED_CODE_PATTERNS):
                return (
                    "Protected runtime: refusing to execute destructive/process-killing code against "
                    "the active 'gguf-llm' inference runtime. Create or select a separate runtime for experiments."
                )
        return None

    async def call_official_tool(
        self,
        prefixed_or_raw_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Forward a `colab_api_*` call directly to `colaboratory.googleapis.com/mcp`."""
        official_name = (
            prefixed_or_raw_name[len(TOOL_PREFIX):]
            if prefixed_or_raw_name.startswith(TOOL_PREFIX)
            else prefixed_or_raw_name
        )
        args = dict(arguments or {})

        # Honor Google's official idempotency guidance automatically when callers omit UUIDs.
        auto_id_note: dict[str, str] = {}
        if official_name == "create_runtime" and not str(args.get("requestId") or "").strip():
            args["requestId"] = str(uuid.uuid4())
            auto_id_note["requestId"] = args["requestId"]
        elif (
            official_name == "execute_code"
            and str(args.get("session") or "").strip()
            and not str(args.get("runtime") or "").strip()
            and not str(args.get("executionId") or "").strip()
        ):
            args["executionId"] = str(uuid.uuid4())
            auto_id_note["executionId"] = args["executionId"]

        guard_err = self._check_protected_runtime(official_name, args)
        if guard_err:
            return {
                "content": [{"type": "text", "text": json.dumps({"ok": False, "error": guard_err}, ensure_ascii=False)}],
                "structuredContent": {"ok": False, "error": guard_err},
                "isError": True,
            }

        timeout = EXECUTE_CODE_TIMEOUT_SECONDS if official_name == "execute_code" else DEFAULT_TIMEOUT_SECONDS
        resp = await self._rpc("tools/call", {"name": official_name, "arguments": args}, timeout=timeout)
        if "error" in resp and isinstance(resp["error"], dict):
            err_msg = resp["error"].get("message") or json.dumps(resp["error"], ensure_ascii=False)
            return {
                "content": [{"type": "text", "text": f"Official Colab MCP error: {err_msg}"}],
                "structuredContent": {"ok": False, "error": err_msg},
                "isError": True,
            }
        result = resp.get("result")
        if not isinstance(result, dict):
            return {
                "content": [{"type": "text", "text": json.dumps(resp, ensure_ascii=False)}],
                "isError": True,
            }
        if auto_id_note and isinstance(result.get("structuredContent"), dict):
            result = {
                **result,
                "structuredContent": {**result["structuredContent"], "_clientGenerated": auto_id_note},
            }
        return result

    async def get_structured(self, official_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call an official tool and return its parsed dict payload (raising on error)."""
        res = await self.call_official_tool(official_name, arguments)
        if res.get("isError"):
            text = ""
            for item in res.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "text":
                    text += str(item.get("text") or "")
            raise RuntimeError(text.strip() or f"Official tool {official_name} returned error")
        sc = res.get("structuredContent")
        if isinstance(sc, dict):
            return sc
        for item in res.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                return json.loads(str(item.get("text") or "{}"))
        return {}

    async def fetch_usage_enrichment(self) -> dict[str, Any]:
        """Collect official subscription tier, eligible specs, and active runtimes (tokens redacted)."""
        out: dict[str, Any] = {}
        results = await asyncio.gather(
            self.get_structured("get_subscription"),
            self.get_structured("list_runtime_specs"),
            self.get_structured("list_runtimes"),
            return_exceptions=True,
        )
        sub_res, specs_res, rt_res = results
        if isinstance(sub_res, dict):
            out["official_subscription"] = sub_res
        else:
            out["official_subscription_error"] = str(sub_res)

        if isinstance(specs_res, dict):
            specs = specs_res.get("runtimeSpecs") or []
            out["official_eligible_specs"] = [
                {
                    "variant": (s.get("key") or {}).get("variant"),
                    "accelerator": (s.get("key") or {}).get("accelerator"),
                    "shape": (s.get("key") or {}).get("shape"),
                }
                for s in specs
                if isinstance(s, dict) and s.get("eligible") is True
            ]
        else:
            out["official_specs_error"] = str(specs_res)

        if isinstance(rt_res, dict):
            runtimes = rt_res.get("runtimes") or []
            out["official_active_runtimes"] = _redact_connection_tokens(runtimes)
        else:
            out["official_runtimes_error"] = str(rt_res)
        return out

    async def fetch_active_runtimes_redacted(self) -> dict[str, Any]:
        """Return official active runtimes with proxy tokens redacted."""
        try:
            rt_res = await self.get_structured("list_runtimes")
            return {
                "ok": True,
                "runtimes": _redact_connection_tokens(rt_res.get("runtimes") or []),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    async def _get_runtime_connection(self, runtime_name: str) -> tuple[str, str]:
        norm_name = runtime_name.strip()
        if not norm_name.startswith("runtimes/"):
            norm_name = f"runtimes/{norm_name}"
        rt = await self.get_structured("get_runtime", {"name": norm_name})
        conn = rt.get("connectionInfo") if isinstance(rt.get("connectionInfo"), dict) else {}
        url = str(conn.get("url") or "").rstrip("/")
        token = str(conn.get("token") or "").strip()
        if not url or not token:
            raise RuntimeError(f"Runtime {norm_name} did not return connectionInfo.url/token")
        return url, token

    async def _ensure_parent_dirs(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        norm_path: str,
        *,
        include_leaf: bool = False,
    ) -> None:
        """Create remote directories one level per request via PUT /api/contents/{dir}."""
        parts = [p for p in norm_path.split("/") if p]
        dir_parts = parts if include_leaf else parts[:-1]
        if not dir_parts:
            return
        prefix = ""
        for part in dir_parts:
            prefix = f"{prefix}/{part}" if prefix else part
            target = f"{url}/api/contents/{quote(prefix, safe='/')}"
            # Skip already-existing directories cleanly (GET returns 200 if present).
            probe = await client.get(target, headers=headers, params={"content": "0"}, timeout=30.0)
            if probe.status_code == 200:
                continue
            resp = await client.put(target, headers=headers, json={"type": "directory"}, timeout=60.0)
            if resp.status_code >= 400 and resp.status_code != 409:
                raise RuntimeError(f"Failed creating directory '{prefix}' (HTTP {resp.status_code}): {resp.text[:200]}")

    async def runtime_files_action(
        self,
        *,
        runtime_name: str,
        action: str,
        remote_path: str = "",
        content: str = "",
        content_base64: str = "",
        local_path: str = "",
        range_start: int | None = None,
        range_end: int | None = None,
    ) -> dict[str, Any]:
        """Execute official Colab proxy-token file operations (supports mkdir, Range, binary & chunked upload)."""
        norm_path = _sanitize_remote_path(remote_path)
        url, proxy_token = await self._get_runtime_connection(runtime_name)
        headers = {"X-Colab-Runtime-Proxy-Token": proxy_token}
        client = self._get_client()
        encoded_path = quote(norm_path, safe="/")

        if action == "mkdir":
            if not encoded_path:
                return {"ok": False, "error": "remote_path is required for mkdir (e.g. 'content/subdir')"}
            await self._ensure_parent_dirs(client, url, headers, norm_path, include_leaf=True)
            return {"ok": True, "runtime": runtime_name, "created_dir": norm_path}

        if action == "ls":
            target = f"{url}/api/contents/{encoded_path}" if encoded_path else f"{url}/api/contents"
            resp = await client.get(target, headers=headers, timeout=60.0)
            if resp.status_code >= 400:
                return {"ok": False, "status_code": resp.status_code, "error": resp.text[:400]}
            payload = resp.json()
            entries = payload.get("content") if isinstance(payload, dict) and isinstance(payload.get("content"), list) else []
            summary = [
                {
                    "name": e.get("name"),
                    "path": e.get("path"),
                    "type": e.get("type"),
                    "size": e.get("size"),
                    "last_modified": e.get("last_modified"),
                }
                for e in entries
                if isinstance(e, dict)
            ]
            return {"ok": True, "runtime": runtime_name, "path": norm_path or "/", "entries": summary}

        if action == "rm":
            if not encoded_path:
                return {"ok": False, "error": "remote_path is required for rm"}
            resp = await client.delete(f"{url}/api/contents/{encoded_path}", headers=headers, timeout=60.0)
            if resp.status_code >= 400:
                return {"ok": False, "status_code": resp.status_code, "error": resp.text[:400]}
            return {"ok": True, "runtime": runtime_name, "deleted": norm_path}

        if action in ("upload", "upload_base64", "upload_local_file"):
            if not encoded_path:
                return {"ok": False, "error": "remote_path is required for upload"}
            if action == "upload_local_file":
                lp = Path(local_path).expanduser()
                if not lp.is_file():
                    return {"ok": False, "error": f"Local file not found: {lp}"}
                raw_bytes = lp.read_bytes()
            elif action == "upload_base64":
                raw_bytes = base64.b64decode(content_base64, validate=True)
            else:
                raw_bytes = content.encode("utf-8")

            await self._ensure_parent_dirs(client, url, headers, norm_path, include_leaf=False)
            target = f"{url}/api/contents/{encoded_path}"
            total_bytes = len(raw_bytes)
            if total_bytes <= UPLOAD_CHUNK_RAW_BYTES:
                body = {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(raw_bytes).decode("ascii"),
                }
                resp = await client.put(target, headers=headers, json=body, timeout=120.0)
                if resp.status_code >= 400:
                    return {"ok": False, "status_code": resp.status_code, "error": resp.text[:400]}
                return {"ok": True, "runtime": runtime_name, "path": norm_path, "bytes_uploaded": total_bytes, "chunks": 1}

            chunks = [raw_bytes[i : i + UPLOAD_CHUNK_RAW_BYTES] for i in range(0, total_bytes, UPLOAD_CHUNK_RAW_BYTES)]
            for idx, part in enumerate(chunks, start=1):
                chunk_num = -1 if idx == len(chunks) else idx
                body = {
                    "type": "file",
                    "format": "base64",
                    "chunk": chunk_num,
                    "content": base64.b64encode(part).decode("ascii"),
                }
                resp = await client.put(target, headers=headers, json=body, timeout=180.0)
                if resp.status_code >= 400:
                    return {
                        "ok": False,
                        "status_code": resp.status_code,
                        "failed_chunk": idx,
                        "error": resp.text[:400],
                    }
            return {"ok": True, "runtime": runtime_name, "path": norm_path, "bytes_uploaded": total_bytes, "chunks": len(chunks)}

        if action in ("download", "download_base64", "download_local_file"):
            if not encoded_path:
                return {"ok": False, "error": "remote_path is required for download"}
            target = f"{url}/files/{encoded_path}"
            dl_headers = dict(headers)
            if range_start is not None or range_end is not None:
                start = max(0, int(range_start or 0))
                if range_end is not None:
                    end = int(range_end)
                    if end < start:
                        return {"ok": False, "error": "range_end must be >= range_start"}
                    dl_headers["Range"] = f"bytes={start}-{end}"
                else:
                    dl_headers["Range"] = f"bytes={start}-"
            if action == "download_local_file":
                if not local_path.strip():
                    return {"ok": False, "error": "local_path is required for download_local_file"}
                dest = Path(local_path).expanduser()
                dest.parent.mkdir(parents=True, exist_ok=True)
                total = 0
                async with client.stream("GET", target, headers=dl_headers, timeout=300.0) as resp:
                    if resp.status_code >= 400:
                        err_body = (await resp.aread()).decode("utf-8", errors="replace")
                        return {"ok": False, "status_code": resp.status_code, "error": err_body[:400]}
                    with dest.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                            fh.write(chunk)
                            total += len(chunk)
                return {"ok": True, "runtime": runtime_name, "path": norm_path, "local_path": str(dest), "bytes_downloaded": total, "partial": resp.status_code == 206}

            resp = await client.get(target, headers=dl_headers, timeout=120.0)
            if resp.status_code >= 400:
                return {"ok": False, "status_code": resp.status_code, "error": resp.text[:400]}
            raw_bytes = resp.content
            if len(raw_bytes) > MAX_DOWNLOAD_INLINE_BYTES:
                return {
                    "ok": False,
                    "error": (
                        f"File is {len(raw_bytes)} bytes (> {MAX_DOWNLOAD_INLINE_BYTES} inline cap). "
                        "Use action='download_local_file' with local_path for large binary downloads."
                    ),
                    "size_bytes": len(raw_bytes),
                }
            if action == "download_base64":
                return {
                    "ok": True,
                    "runtime": runtime_name,
                    "path": norm_path,
                    "size_bytes": len(raw_bytes),
                    "partial": resp.status_code == 206,
                    "content_base64": base64.b64encode(raw_bytes).decode("ascii"),
                }
            return {
                "ok": True,
                "runtime": runtime_name,
                "path": norm_path,
                "size_bytes": len(raw_bytes),
                "partial": resp.status_code == 206,
                "content": raw_bytes.decode("utf-8", errors="replace")[:200000],
            }

        return {"ok": False, "error": f"Unsupported official runtime file action: {action}"}

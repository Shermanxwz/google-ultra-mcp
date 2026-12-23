#!/usr/bin/env python3
"""OAuth 2.0 Protected Resource Gateway and Colab GPU On-Demand Proxy for Google Ultra MCP."""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import secrets
import signal
import subprocess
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

from model_catalog import CATALOG
from llm_manager import CONTEXT_TARGETS, _exposed_model_for_mode

FORWARD_REQ_HEADERS = ("content-type", "accept", "mcp-session-id", "last-event-id", "mcp-protocol-version")
FORWARD_RESP_HEADERS = ("content-type", "mcp-session-id", "cache-control")
COLAB_USAGE_REFRESH_TIMEOUT_SECONDS = 18.0
COLAB_ALLOC_MAX_ROUNDS = 0
COLAB_ALLOC_MAX_WAIT_SECONDS = 0.0
COLAB_ALLOC_RETRY_INTERVAL_SECONDS = 15.0



_XML_TAIL_RE = re.compile(r"(?:\s*<tool_call>\s*[\s\S]*?\s*</tool_call>\s*)+\Z")
_XML_BLOCK_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>")
_XML_FUNC_RE = re.compile(r"\A<function=([A-Za-z0-9_.:-]+)>\s*([\s\S]*?)\s*</function>\Z")
_XML_PRM_RE = re.compile(r"<parameter=([A-Za-z0-9_.:-]+)>([\s\S]*?)</parameter>")
_XML_NAME_RE = re.compile(r"\A[A-Za-z0-9_.:-]+\Z")
_XML_OPEN = "<tool_call"


def _xml_prefix_len(s: str) -> int:
    for k in range(min(len(s), len(_XML_OPEN) - 1), 0, -1):
        if s.endswith(_XML_OPEN[:k]):
            return k
    return 0


def _parse_json_tool_item(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    fn_obj = item.get("function") if isinstance(item.get("function"), dict) else {}
    raw_name = item.get("name") or fn_obj.get("name") or ""
    if not isinstance(raw_name, str) or not _XML_NAME_RE.match(raw_name.strip()):
        return None
    name = raw_name.strip()
    if "arguments" in item:
        raw_args = item["arguments"]
    elif "parameters" in item:
        raw_args = item["parameters"]
    else:
        raw_args = fn_obj.get("arguments", {})
    if isinstance(raw_args, str):
        st = raw_args.strip()
        if not st:
            arg_str = "{}"
        else:
            try:
                parsed = json.loads(st)
                arg_str = json.dumps(parsed, ensure_ascii=False) if isinstance(parsed, dict) else json.dumps({"value": parsed}, ensure_ascii=False)
            except Exception:
                arg_str = json.dumps({"raw": raw_args}, ensure_ascii=False)
    elif isinstance(raw_args, dict):
        arg_str = json.dumps(raw_args, ensure_ascii=False)
    elif raw_args is None:
        arg_str = "{}"
    else:
        arg_str = json.dumps({"value": raw_args}, ensure_ascii=False)
    return {"id": f"call_xml_{secrets.token_hex(6)}", "type": "function", "function": {"name": name, "arguments": arg_str}}


def _extract_xml_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(text, str) or "<tool_call>" not in text:
        return text, []
    m = _XML_TAIL_RE.search(text)
    if not m or text[: m.start()].count("```") % 2 == 1:
        return text, []
    calls: list[dict[str, Any]] = []
    for bm in _XML_BLOCK_RE.finditer(m.group(0)):
        inner = bm.group(1).strip()
        fm = _XML_FUNC_RE.match(inner)
        if fm:
            args: dict[str, Any] = {}
            for pm in _XML_PRM_RE.finditer(fm.group(2)):
                v = pm.group(2)
                v = v[2:] if v.startswith("\r\n") else (v[1:] if v.startswith("\n") else v)
                v = v[:-2] if v.endswith("\r\n") else (v[:-1] if v.endswith("\n") else v)
                st = v.strip()
                if (st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]")):
                    try:
                        args[pm.group(1)] = json.loads(st)
                        continue
                    except Exception:
                        pass
                args[pm.group(1)] = v
            calls.append({"id": f"call_xml_{secrets.token_hex(6)}", "type": "function",
                          "function": {"name": fm.group(1), "arguments": json.dumps(args, ensure_ascii=False)}})
            continue
        if (inner.startswith("{") and inner.endswith("}")) or (inner.startswith("[") and inner.endswith("]")):
            try:
                parsed_json = json.loads(inner)
            except Exception:
                return text, []
            items = parsed_json if isinstance(parsed_json, list) else [parsed_json]
            if not items:
                return text, []
            for it in items:
                conv = _parse_json_tool_item(it)
                if not conv:
                    return text, []
                calls.append(conv)
            continue
        return text, []
    return (text[: m.start()].rstrip(), calls) if calls else (text, [])


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


async def verify_oauth_token(
    token: str,
    config: dict[str, Any],
    client: httpx.AsyncClient,
    *,
    required_scope: str | None = None,
    public_url: str | None = None,
) -> bool:
    if not isinstance(token, str) or not token or len(token) > 16384:
        return False
    scope = required_scope or config.get("required_scope", "google_ultra")
    target_public_url = public_url or config["public_url"]
    try:
        resp = await client.post(
            config["introspection_endpoint"],
            data={"token": token},
            auth=httpx.BasicAuth(config["introspection_client_id"], config["introspection_client_secret"]),
            headers={"Accept": "application/json"},
            timeout=10.0,
        )
        if resp.status_code != 200:
            return False
        payload = resp.json()
    except Exception:
        return False
    if not isinstance(payload, dict) or payload.get("active") is not True:
        return False
    if payload.get("iss") != config["issuer"] or payload.get("sub") not in config["allowed_subjects"]:
        return False
    if config.get("authorized_client_id") and payload.get("client_id", payload.get("azp")) != config["authorized_client_id"]:
        return False
    binding = payload.get("resource", payload.get("aud"))
    audiences = [binding] if isinstance(binding, str) else binding
    if (not isinstance(audiences, list) or any(not isinstance(a, str) for a in audiences)
            or target_public_url not in audiences):
        return False
    raw_scopes = payload.get("scope", payload.get("scopes"))
    scopes = raw_scopes.split() if isinstance(raw_scopes, str) else raw_scopes
    if not isinstance(scopes, list) or any(not isinstance(s, str) for a in scopes for s in [a]) or scope not in scopes:
        return False
    expires = payload.get("exp")
    if (type(expires) not in (int, float) or (isinstance(expires, float) and not math.isfinite(expires))
            or expires <= time.time() or expires > 2**63 - 1):
        return False
    return True


def _make_handlers(config: dict[str, Any], route_cfg: dict[str, Any], client: httpx.AsyncClient | None):
    scope = route_cfg.get("required_scope", "google_ultra")
    pub_url = route_cfg["public_url"]
    meta_url = route_cfg["metadata_url"]
    up_url = route_cfg["upstream_url"]

    async def resource_metadata(request: Request) -> Response:
        return JSONResponse({
            "resource": pub_url,
            "authorization_servers": [config["issuer"]],
            "scopes_supported": [scope],
            "bearer_methods_supported": ["header"],
        })

    async def proxy_mcp(request: Request) -> Response:
        origin = request.headers.get("origin")
        expected = urlsplit(config["public_url"])
        allowed_origins = config.get("allowed_origins", [f"{expected.scheme}://{expected.netloc}"])
        if origin is not None and origin not in allowed_origins:
            return JSONResponse({"error": "invalid_origin"}, status_code=403)
        auth_header = request.headers.get("authorization", "")
        token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        http_client: httpx.AsyncClient = getattr(request.app.state, "client", None) or client
        verify_cfg = config
        if route_cfg.get("introspection_client_id") or route_cfg.get("introspection_client_secret"):
            verify_cfg = dict(
                config,
                introspection_client_id=route_cfg.get("introspection_client_id", config["introspection_client_id"]),
                introspection_client_secret=route_cfg.get("introspection_client_secret", config["introspection_client_secret"]),
            )
        if not await verify_oauth_token(token, verify_cfg, http_client, required_scope=scope, public_url=pub_url):
            return JSONResponse(
                {"error": "invalid_token", "error_description": "Authentication required"},
                status_code=401,
                headers={
                    "WWW-Authenticate": (
                        f'Bearer error="invalid_token", error_description="Authentication required", '
                        f'resource_metadata="{meta_url}"'
                    )
                },
            )

        if route_cfg.get("google_adc_file"):
            adc_cache = getattr(request.app.state, "_google_adc_cache", None)
            if adc_cache is None:
                adc_cache = {}
                request.app.state._google_adc_cache = adc_cache
            adc_file = route_cfg["google_adc_file"]
            cached = adc_cache.get(adc_file)
            if not cached or time.time() >= cached[1] - 60:
                creds = json.loads(Path(adc_file).read_text(encoding="utf-8"))
                tresp = await http_client.post(
                    "https://oauth2.googleapis.com/token",
                    data={
                        "client_id": creds["client_id"],
                        "client_secret": creds["client_secret"],
                        "refresh_token": creds["refresh_token"],
                        "grant_type": "refresh_token",
                    },
                    timeout=20.0,
                )
                if tresp.status_code != 200:
                    return JSONResponse({"error": "upstream_auth_failed"}, status_code=502)
                tdata = tresp.json()
                cached = (tdata["access_token"], time.time() + float(tdata.get("expires_in", 3600)))
                adc_cache[adc_file] = cached
            headers = {"Authorization": f"Bearer {cached[0]}"}
            if route_cfg.get("google_project"):
                headers["x-goog-user-project"] = route_cfg["google_project"]
        else:
            headers = {}
            if config.get("relay_secret"):
                headers["X-Playwright-Relay-Secret"] = config["relay_secret"]
        for h in FORWARD_REQ_HEADERS:
            val = request.headers.get(h)
            if val:
                headers[h] = val

        body = await request.body()
        req = http_client.build_request(
            method=request.method,
            url=up_url,
            headers=headers,
            content=body,
            timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=15.0),
        )
        try:
            upstream_resp = await http_client.send(req, stream=True)
        except httpx.TimeoutException:
            return JSONResponse({"error": "upstream_timeout"}, status_code=504)
        except httpx.TransportError:
            return JSONResponse({"error": "upstream_unavailable"}, status_code=502)
        resp_headers = {}
        for h in FORWARD_RESP_HEADERS:
            val = upstream_resp.headers.get(h)
            if val:
                resp_headers[h] = val

        async def stream_body():
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )

    return resource_metadata, proxy_mcp


def _make_colab_handler(config: dict[str, Any], client: httpx.AsyncClient | None):
    ultra_url = config.get("upstream_url") or ((config.get("extra_routes") or {}).get("google-ultra") or {}).get("upstream_url", "")
    relay_secret = config.get("relay_secret", "")
    state_dir = Path(config.get("state_dir", "/tmp"))
    boot_state_path = state_dir / "colab_gateway_boot_state.json"
    forwarder_state_path = state_dir / "colab_ssh_forwarder_state.json"
    default_pid_file = (
        "/tmp/colab_ssh_forwarder.pid"
        if str(state_dir) == "/var/lib/google-ultra-gateway"
        else str(state_dir / "colab_ssh_forwarder.pid")
    )
    forwarder_pid_path = Path(
        config.get("forwarder_pid_file")
        or os.environ.get("COLAB_FORWARDER_PID_FILE")
        or default_pid_file
    )
    usage_cache_path = state_dir / "colab_gateway_usage_cache_v2.json"
    gcloud_cache_path = state_dir / "gcloud_gateway_official_v4.json"

    def _read_forwarder_failure(min_ts: float) -> dict[str, Any] | None:
        try:
            if not forwarder_state_path.exists():
                return None
            data = json.loads(forwarder_state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("ok") is not False:
                return None
            ts = float(data.get("ts") or 0.0)
            if min_ts > 0.0 and ts < (min_ts - 2.0):
                return None
            return data
        except Exception:
            return None

    def _clear_forwarder_state() -> None:
        try:
            forwarder_state_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _load_boot_state() -> dict[str, Any]:
        try:
            if boot_state_path.exists():
                return json.loads(boot_state_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {"mode": None, "started_at": 0.0, "until": 0.0, "manual_stopped": False}

    def _save_boot_state(st: dict[str, Any]) -> None:
        try:
            boot_state_path.write_text(json.dumps(st), encoding="utf-8")
        except Exception:
            pass

    boot_state: dict[str, Any] = _load_boot_state()
    usage_cache: dict[str, Any] = {"bal": None, "ts": 0.0, "refreshing": False}
    try:
        if usage_cache_path.exists():
            usage_cache.update(json.loads(usage_cache_path.read_text(encoding="utf-8")))
            usage_cache["refreshing"] = False
    except Exception:
        pass

    gcloud_cache: dict[str, Any] = {
        "total_credit": None, "remaining_credit": None, "used_credit": None,
        "gross_cost": None, "credits_applied": None, "net_cost": None,
        "today_gross_cost": None, "today_credits_applied": None, "today_net_cost": None,
        "total_gross_cost": None, "total_credits_applied": None, "total_net_cost": None,
        "invoice_month": None, "currency": "USD",
        "bq_dataset": None, "bq_table": None, "bq_ready": False,
        "bq_has_data": False, "bq_row_count": 0, "bq_month_row_count": 0,
        "bq_first_usage_at": None, "bq_last_usage_at": None,
        "bq_services": [], "bq_credits": [],
        "active_vms": None, "vm_summary": None,
        "billing_account": config.get("billing_account"),
        "billing_display_name": None, "open": None,
        "official_ts": 0.0, "compute_ts": 0.0, "bq_ts": 0.0,
        "attempt_ts": 0.0, "refreshing": False,
        "official_error": "not_yet_fetched", "compute_error": "not_yet_fetched",
    }
    try:
        if gcloud_cache_path.exists():
            gcloud_cache.update(json.loads(gcloud_cache_path.read_text(encoding="utf-8")))
            gcloud_cache["refreshing"] = False
    except Exception:
        pass

    async def _call_ultra_tool(http_client: httpx.AsyncClient, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not ultra_url:
            return {}
        try:
            resp = await http_client.post(
                ultra_url,
                json={
                    "jsonrpc": "2.0",
                    "id": int(time.time() * 1000),
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    **({"X-Playwright-Relay-Secret": relay_secret} if relay_secret else {}),
                },
                timeout=httpx.Timeout(connect=15.0, read=480.0, write=30.0, pool=15.0),
            )
            data = resp.json()
            return (data.get("result") or {}).get("structuredContent") or {}
        except Exception:
            return {}

    DEFAULT_COLAB_GPU_RATES: dict[str, float] = {
        "L4": 1.68,
        "A100_STD": 5.4,
        "G4": 10.05,
        "A100": 13.1,
        "H100": 18.0,
    }

    def _gpu_rate_key(mode: str | None, gpu_name: str | None) -> str:
        g = str(gpu_name or "").upper()
        if "H100" in g:
            return "H100"
        if "G4" in g or "6000" in g or "BLACKWELL" in g:
            return "G4"
        if "L4" in g:
            return "L4"
        if "40GB" in g or "A100_STD" in g:
            return "A100_STD"
        if "A100" in g:
            return "A100"
        if mode == "daily":
            return "L4"
        if mode in ("flash", "muse"):
            return "G4"
        return "A100_STD"

    def _effective_gpu_rate(gpu_key: str) -> float:
        obs = usage_cache.get("observed_rates")
        if isinstance(obs, dict):
            raw_v = obs.get(gpu_key)
            if isinstance(raw_v, (int, float)) and 0.1 <= float(raw_v) <= 100.0:
                return round(float(raw_v), 2)
        return DEFAULT_COLAB_GPU_RATES.get(gpu_key, 5.4)

    def _colab_burn_rate(mode: str | None, gpu_name: str | None) -> float:
        return _effective_gpu_rate(_gpu_rate_key(mode, gpu_name))

    def _save_usage_cache() -> None:
        try:
            saved_u: dict[str, Any] = {"bal": usage_cache.get("bal"), "ts": usage_cache.get("ts", 0.0)}
            if usage_cache.get("email"):
                saved_u["email"] = usage_cache["email"]
                saved_u["email_ts"] = usage_cache.get("email_ts", 0.0)
            if isinstance(usage_cache.get("observed_rates"), dict) and usage_cache["observed_rates"]:
                saved_u["observed_rates"] = usage_cache["observed_rates"]
            if usage_cache.get("live_burn_rate") is not None:
                saved_u["live_burn_rate"] = usage_cache["live_burn_rate"]
            if usage_cache.get("live_active_assignments") is not None:
                saved_u["live_active_assignments"] = usage_cache["live_active_assignments"]
            if usage_cache.get("live_rate_gpu"):
                saved_u["live_rate_gpu"] = usage_cache["live_rate_gpu"]
            usage_cache_path.write_text(json.dumps(saved_u), encoding="utf-8")
        except Exception:
            pass

    def _clear_boot_error() -> None:
        boot_state.pop("last_error", None)
        boot_state.pop("last_error_code", None)
        boot_state.pop("last_error_at", None)
        boot_state.pop("last_error_mode", None)
        boot_state.pop("last_error_detail", None)
        boot_state.pop("last_attempts", None)

    def _clear_queue_state() -> None:
        boot_state.pop("stage", None)
        boot_state.pop("message", None)
        boot_state.pop("queue_round", None)
        boot_state.pop("queue_max_rounds", None)
        boot_state.pop("allocated_gpu", None)
        boot_state.pop("preferred_gpu", None)

    def _mode_gpu_chain(target_mode: str) -> list[str]:
        if target_mode in ("flash", "muse"):
            return ["G4", "A100", "H100"]
        if target_mode == "max":
            return ["A100_STD"]
        return ["L4"]

    def _gpu_display_name(target_mode: str, allocated_gpu: str | None = None) -> str:
        ag = str(allocated_gpu or "").upper()
        if "H100" in ag:
            return "H100 80GB"
        if "G4" in ag:
            return "G4 96GB"
        if "A100_STD" in ag:
            return "A100 40GB"
        if "A100" in ag:
            return "A100 80GB"
        if "L4" in ag:
            return "L4 24GB"
        return "" if target_mode in ("flash", "muse") else ("A100 40GB" if target_mode == "max" else "L4 24GB")

    def _extract_launch_error(res: Any, target_mode: str) -> tuple[str, str]:
        if isinstance(res, dict):
            code = str(res.get("error_code") or "").strip()
            msg = str(res.get("error") or "").strip()
            if code and msg:
                return code, msg
            raw = json.dumps(res, ensure_ascii=False)
        else:
            raw = str(res or "")
        low = raw.lower()
        if "401" in low or "403" in low or "unauthenticated" in low or "credentials" in low:
            return ("COLAB_AUTH_ERROR", "Google Colab 认证异常，请检查 ADC 授权状态。")
        if (
            "412" in low
            or "precondition failed" in low
            or "allocation refused" in low
            or "usage limit" in low
            or "temporary usage" in low
            or "rate limit" in low
        ):
            return (
                "COLAB_USAGE_LIMIT_412",
                f"Google Colab 触发动态限流冷却 (412)，{target_mode} 已停止重试（0 扣费），建议等待 15-30 分钟后再试或切 L4 日常版。",
            )
        if "400" in low or "backend rejected accelerator" in low or "entitlement" in low:
            return ("COLAB_ENTITLEMENT_400", f"Google Colab 账号无 {target_mode} 对应显卡配额 (400)（0 扣费）。")
        if "503" in low or "service unavailable" in low or "capacity" in low or "no backend" in low:
            return (
                "COLAB_CAPACITY_503",
                f"Google Colab 当前缺卡 (503)，{target_mode} 启动失败（0 扣费），请稍后重试。",
            )
        if "timeout" in low or "timed out" in low:
            return ("COLAB_TIMEOUT", f"Google Colab 启动 {target_mode} 超时未响应，请稍后重试。")
        return ("COLAB_ALLOC_FAILED", f"Google Colab 启动 {target_mode} 失败，请稍后重试。")

    def _attempt_tag(item: dict[str, Any]) -> str:
        gpu = str(item.get("gpu") or "GPU")
        cat = str(item.get("category") or "other")
        st = item.get("http_status")
        if cat == "usage_limit_412":
            return f"{gpu}:{st or 412}"
        if cat == "capacity_503":
            return f"{gpu}:{st or 503}"
        if cat == "entitlement_400":
            return f"{gpu}:{st or 400}"
        if cat == "auth_error":
            return f"{gpu}:{st or 401}"
        if cat == "timeout":
            return f"{gpu}:超时"
        return f"{gpu}:{st}" if st else f"{gpu}:失败"

    def _compact_attempts(items: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not isinstance(items, list):
            return out
        for it in items[:8]:
            if not isinstance(it, dict):
                continue
            out.append({
                "gpu": str(it.get("gpu") or ""),
                "category": str(it.get("category") or ""),
                "httpStatus": it.get("http_status"),
                "elapsedSec": it.get("elapsed_sec"),
                "snippet": str(it.get("snippet") or "")[:180],
            })
        return out

    launch_task: asyncio.Task | None = None
    launch_gen: int = 0

    def _cancel_launch_task() -> None:
        nonlocal launch_gen, launch_task
        launch_gen += 1
        if launch_task is not None and not launch_task.done():
            launch_task.cancel()

    async def _close_launch_task() -> None:
        nonlocal launch_gen, launch_task
        launch_gen += 1
        if launch_task is not None and not launch_task.done():
            launch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await launch_task

    def _start_launch_bg(
        http_client: httpx.AsyncClient,
        target_mode: str,
        idle_mins: int,
        launch_ts: float,
        preferred_gpu: str = "",
        start_round: int = 1,
    ) -> asyncio.Task:
        nonlocal launch_gen, launch_task
        launch_gen += 1
        if launch_task is not None and not launch_task.done():
            launch_task.cancel()
        my_gen = launch_gen
        launch_task = asyncio.create_task(
            _launch_colab_bg(http_client, target_mode, idle_mins, launch_ts, my_gen, preferred_gpu, start_round=start_round)
        )
        return launch_task

    async def _launch_colab_bg(
        http_client: httpx.AsyncClient,
        target_mode: str,
        idle_mins: int,
        launch_ts: float,
        my_gen: int,
        preferred_gpu: str = "",
        start_round: int = 1,
    ) -> None:
        base_chain = _mode_gpu_chain(target_mode)
        pref = str(preferred_gpu or "").strip().upper()
        if pref and pref != "AUTO":
            if pref == "A100":
                pinned = [g for g in base_chain if g in ("A100", "A100_STD")]
            else:
                pinned = [g for g in base_chain if g == pref]
            if pinned:
                base_chain = pinned
        max_rounds = max(0, int(COLAB_ALLOC_MAX_ROUNDS))
        max_wait = max(0.0, float(COLAB_ALLOC_MAX_WAIT_SECONDS))
        retry_interval = max(0.0, float(COLAB_ALLOC_RETRY_INTERVAL_SECONDS))

        skip_gpus: set[str] = set()
        blocked_tags: dict[str, str] = {}
        last_res: dict[str, Any] = {}
        last_attempts_compact: list[dict[str, Any]] = []
        last_breakdown = ""
        round_num = max(1, int(start_round))

        try:
            while True:
                if my_gen != launch_gen or boot_state.get("manual_stopped"):
                    return
                active_gpus = [g for g in base_chain if g not in skip_gpus]
                if not active_gpus:
                    break

                round_tag = f"{round_num}/{max_rounds}" if max_rounds > 0 else f"{round_num}"
                if round_num == 1:
                    boot_state["stage"] = "allocating"
                    boot_state["message"] = f"正在申请 {' / '.join(active_gpus)} 实例…"
                else:
                    boot_state["stage"] = "queuing"
                    boot_state["message"] = f"第 {round_tag} 轮蹲卡中（{' / '.join(active_gpus)}）…"
                boot_state["queue_round"] = round_num
                if max_rounds > 0:
                    boot_state["queue_max_rounds"] = max_rounds
                else:
                    boot_state.pop("queue_max_rounds", None)
                boot_state["until"] = max(float(boot_state.get("until") or 0.0), time.time() + 360.0)
                _save_boot_state(boot_state)

                call_args: dict[str, Any] = {"mode": target_mode, "idle_timeout_minutes": idle_mins}
                if pref and pref != "AUTO":
                    call_args["gpu"] = pref
                if round_num > 1:
                    call_args["round"] = round_num
                if skip_gpus:
                    call_args["skip_gpus"] = sorted(skip_gpus)

                try:
                    res = await _call_ultra_tool(http_client, "colab_llm_start", call_args)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    res = {"ok": False, "error": str(exc)}

                if my_gen != launch_gen or boot_state.get("manual_stopped"):
                    if isinstance(res, dict) and res.get("ok"):
                        with contextlib.suppress(Exception):
                            await _call_ultra_tool(http_client, "colab_llm_stop", {})
                    return

                if isinstance(res, dict) and res.get("ok"):
                    alloc_gpu = str(res.get("gpu") or "").strip()
                    reattached = bool(res.get("reattached"))
                    post_window = 1080.0 if target_mode in ("flash", "muse") else (600.0 if target_mode == "max" else 420.0)
                    boot_state["until"] = max(float(boot_state.get("until") or 0.0), time.time() + post_window)
                    boot_state["stage"] = "allocating"
                    if alloc_gpu:
                        boot_state["allocated_gpu"] = alloc_gpu
                    if reattached:
                        boot_state["message"] = f"检测到运行中的 {_gpu_display_name(target_mode, alloc_gpu) or 'GPU'} 实例，正在重连 SSH 隧道…"
                    else:
                        boot_state["message"] = f"已分配 {_gpu_display_name(target_mode, alloc_gpu) or 'GPU'} 实例，正在启动模型服务…"
                    boot_state.pop("queue_round", None)
                    boot_state.pop("queue_max_rounds", None)
                    _clear_boot_error()
                    _save_boot_state(boot_state)
                    print(
                        f"[colab-alloc] gateway mode={target_mode} round={round_num} status={'reattached' if reattached else 'allocated'} gpu={alloc_gpu or target_mode}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return

                last_res = res if isinstance(res, dict) else {"ok": False, "error": str(res or "")}
                if last_res.get("cancelled"):
                    return

                raw_attempts = last_res.get("attempts")
                round_tags: dict[str, str] = dict(blocked_tags)
                if isinstance(raw_attempts, list):
                    last_attempts_compact = _compact_attempts(raw_attempts)
                    for item in raw_attempts:
                        if not isinstance(item, dict):
                            continue
                        g_name = str(item.get("gpu") or "").upper()
                        tag = _attempt_tag(item)
                        if g_name:
                            round_tags[g_name] = tag
                            if item.get("category") in ("usage_limit_412", "entitlement_400"):
                                skip_gpus.add(g_name)
                                blocked_tags[g_name] = tag

                for bg in (last_res.get("blocked_gpus") or []):
                    bg_u = str(bg or "").strip().upper()
                    if bg_u:
                        skip_gpus.add(bg_u)
                        blocked_tags.setdefault(bg_u, f"{bg_u}:412")
                        round_tags.setdefault(bg_u, blocked_tags[bg_u])

                ordered_tags = [round_tags[g] for g in base_chain if g in round_tags]
                last_breakdown = " / ".join(ordered_tags) if ordered_tags else str(last_res.get("breakdown") or "")

                err_code_now, _ = _extract_launch_error(last_res, target_mode)
                is_retryable = bool(last_res.get("retryable") is True)
                remaining_gpus = [g for g in base_chain if g not in skip_gpus]
                elapsed = max(0.0, time.time() - launch_ts)
                round_tag = f"{round_num}/{max_rounds}" if max_rounds > 0 else f"{round_num}"
                print(
                    f"[colab-alloc] gateway mode={target_mode} round={round_tag} "
                    f"code={err_code_now} retryable={is_retryable} elapsed={elapsed:.1f}s "
                    f"breakdown={last_breakdown or '-'}",
                    file=sys.stderr,
                    flush=True,
                )

                can_retry = (
                    is_retryable
                    and bool(remaining_gpus)
                    and (max_rounds <= 0 or round_num < max_rounds)
                    and (max_wait <= 0.0 or elapsed < max_wait)
                )
                if not can_retry:
                    break

                wait_s = int(round(retry_interval))
                boot_state["stage"] = "queuing"
                boot_state["queue_round"] = round_num
                if max_rounds > 0:
                    boot_state["queue_max_rounds"] = max_rounds
                else:
                    boot_state.pop("queue_max_rounds", None)
                boot_state["until"] = max(float(boot_state.get("until") or 0.0), time.time() + 360.0)
                bd_part = f"（{last_breakdown}）" if last_breakdown else ""
                next_tag = f"{round_num + 1}/{max_rounds}" if max_rounds > 0 else f"{round_num + 1}"
                boot_state["message"] = (
                    f"第 {round_num} 轮缺卡{bd_part}，{wait_s}s 后第 {next_tag} 轮"
                    f"继续蹲 {' / '.join(remaining_gpus)}（可随时取消）…"
                )
                _save_boot_state(boot_state)

                if retry_interval > 0.0:
                    await asyncio.sleep(retry_interval)
                round_num += 1
        except asyncio.CancelledError:
            return

        if my_gen != launch_gen or boot_state.get("manual_stopped"):
            return

        st_now = await _get_tunnel_status(http_client)
        if not st_now and abs(float(boot_state.get("started_at") or 0.0) - launch_ts) < 2.0:
            err_code, err_msg = _extract_launch_error(last_res, target_mode)
            if round_num > 1 and last_breakdown:
                if err_code == "COLAB_CAPACITY_503":
                    err_msg = (
                        f"Google Colab 当前缺卡 (503)，已连续蹲卡 {round_num} 轮（{last_breakdown}）均满载，"
                        "本次 0 扣费，请稍后重试或改用 L4 日常版。"
                    )
                elif err_code == "COLAB_TIMEOUT":
                    err_msg = (
                        f"Google Colab 连续 {round_num} 轮申请超时（{last_breakdown}），"
                        "本次 0 扣费，请稍后重试。"
                    )
            detail_parts = []
            for a in last_attempts_compact:
                g = a.get("gpu") or "GPU"
                hs = a.get("httpStatus")
                sn = a.get("snippet") or ""
                detail_parts.append(f"{g}({hs or a.get('category') or 'err'}): {sn}" if sn else f"{g}({hs or a.get('category') or 'err'})")
            detail_str = " ; ".join(detail_parts)[:480] if detail_parts else last_breakdown

            boot_state["until"] = 0.0
            boot_state["mode"] = None
            _clear_queue_state()
            boot_state["last_error"] = err_msg
            boot_state["last_error_code"] = err_code
            boot_state["last_error_at"] = round(time.time(), 3)
            boot_state["last_error_mode"] = target_mode
            if detail_str:
                boot_state["last_error_detail"] = detail_str
            if last_attempts_compact:
                boot_state["last_attempts"] = last_attempts_compact
            _save_boot_state(boot_state)

    async def _get_tunnel_status(http_client: httpx.AsyncClient) -> dict[str, Any] | None:
        if boot_state.get("manual_stopped") and time.time() < float(boot_state.get("stopped_until") or 0.0):
            return None
        try:
            r = await http_client.get("http://127.0.0.1:18088/colab-status", timeout=0.8)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return None

    usage_refresh_task: asyncio.Task | None = None

    async def _refresh_usage_bg(http_client: httpx.AsyncClient) -> None:
        if usage_cache.get("refreshing"):
            return
        usage_cache["refreshing"] = True
        try:
            sc = await asyncio.wait_for(_call_ultra_tool(http_client, "colab_usage", {}),
                                        timeout=COLAB_USAGE_REFRESH_TIMEOUT_SECONDS)
            usage_str = str(sc.get("stdout") or sc.get("compute_usage") or "")
            m_bal = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", usage_str)
            m_rate = re.search(r"Usage rate:\s*([0-9.]+)\s*/hr", usage_str)
            m_assign = re.search(r"Active assignments:\s*(\d+)", usage_str)
            if m_bal:
                usage_cache["bal"] = float(m_bal.group(1))
                usage_cache["ts"] = time.time()
                live_rate = round(float(m_rate.group(1)), 2) if m_rate else None
                live_assign = int(m_assign.group(1)) if m_assign else None
                usage_cache["live_burn_rate"] = live_rate
                usage_cache["live_active_assignments"] = live_assign
                rate_gpu_key = ""
                runtimes = sc.get("official_active_runtimes")
                if live_assign == 1 and live_rate and 0.1 <= live_rate <= 100.0 and isinstance(runtimes, list) and len(runtimes) == 1:
                    spec = (runtimes[0] or {}).get("runtimeSpec") or {}
                    accel = str(spec.get("accelerator") or "").upper()
                    shape = str(spec.get("shape") or "").upper()
                    if accel == "A100":
                        rate_gpu_key = "A100" if shape == "SHAPE_HIGHMEM" else "A100_STD"
                    elif accel in ("G4", "H100", "L4"):
                        rate_gpu_key = accel
                if rate_gpu_key and live_rate:
                    obs = usage_cache.setdefault("observed_rates", {})
                    if isinstance(obs, dict):
                        obs[rate_gpu_key] = live_rate
                    usage_cache["live_rate_gpu"] = rate_gpu_key
                else:
                    usage_cache["live_rate_gpu"] = None
                if adc_path.exists() and (not usage_cache.get("email") or (time.time() - float(usage_cache.get("email_ts") or 0.0) > 3600.0)):
                    try:
                        tok = await _get_gcp_token(http_client)
                        if tok:
                            ti = await http_client.get(f"https://oauth2.googleapis.com/tokeninfo?access_token={tok}", timeout=5.0)
                            if ti.status_code == 200:
                                em = str(ti.json().get("email") or "").strip()
                                if em:
                                    usage_cache["email"] = em
                                    usage_cache["email_ts"] = time.time()
                    except Exception:
                        pass
                _save_usage_cache()
        except Exception:
            pass
        finally:
            usage_cache["refreshing"] = False

    def _usage_refresh(http_client: httpx.AsyncClient) -> asyncio.Task:
        nonlocal usage_refresh_task
        if usage_refresh_task is None or usage_refresh_task.done():
            usage_refresh_task = asyncio.create_task(_refresh_usage_bg(http_client))
        return usage_refresh_task

    async def _close_usage_refresh() -> None:
        if usage_refresh_task is not None and not usage_refresh_task.done():
            usage_refresh_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await usage_refresh_task

    bq_probe_state: dict[str, Any] = {"checked_ts": 0.0, "table": config.get("gcloud_bigquery_table")}

    async def _try_bigquery_credits(http_client: httpx.AsyncClient, tok: str = "") -> bool:
        if not adc_path.exists():
            return False
        now_bq = time.time()
        table_fqn = bq_probe_state.get("table") or gcloud_cache.get("bq_table")
        if not tok:
            tok = await _get_gcp_token(http_client)
        if not tok:
            return False
        hdr = {"Authorization": f"Bearer {tok}", "x-goog-user-project": gcp_project_id}
        if not table_fqn and (now_bq - float(bq_probe_state.get("checked_ts") or 0.0) > 300.0):
            bq_probe_state["checked_ts"] = now_bq
            try:
                ds_r = await http_client.get(
                    f"https://bigquery.googleapis.com/bigquery/v2/projects/{gcp_project_id}/datasets",
                    headers=hdr, timeout=8.0,
                )
                if ds_r.status_code == 200:
                    ds_items = ds_r.json().get("datasets") or []
                    ds_ids = [
                        ((ds.get("datasetReference") or {}).get("datasetId") or "").strip()
                        for ds in ds_items
                    ]
                    ds_ids = [d for d in ds_ids if d]
                    # Prefer billing_export dataset first when present.
                    ds_ids.sort(key=lambda d: (0 if "billing" in d.lower() else 1, d))
                    if ds_ids and any("billing" in d.lower() for d in ds_ids):
                        gcloud_cache["bq_dataset"] = next(d for d in ds_ids if "billing" in d.lower())
                    for ds_id in ds_ids:
                        tb_r = await http_client.get(
                            f"https://bigquery.googleapis.com/bigquery/v2/projects/{gcp_project_id}/datasets/{ds_id}/tables",
                            headers=hdr, timeout=8.0,
                        )
                        if tb_r.status_code == 200:
                            for tb in (tb_r.json().get("tables") or []):
                                tb_id = ((tb.get("tableReference") or {}).get("tableId") or "").strip()
                                if tb_id.startswith("gcp_billing_export_v1_"):
                                    table_fqn = f"{gcp_project_id}.{ds_id}.{tb_id}"
                                    bq_probe_state["table"] = table_fqn
                                    gcloud_cache["bq_dataset"] = ds_id
                                    gcloud_cache["bq_table"] = table_fqn
                                    break
                        if table_fqn:
                            break
            except Exception:
                return False
        if not table_fqn:
            gcloud_cache["bq_ready"] = False
            return False
        try:
            q_sql = (
                "WITH base AS ("
                "  SELECT IFNULL(cost, 0) AS cost_amt, "
                "    IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0) AS cred_amt, "
                "    invoice.month AS inv_month, "
                "    DATE(usage_start_time, 'Asia/Shanghai') AS usage_day_cst, "
                "    usage_start_time, usage_end_time, currency "
                f"  FROM `{table_fqn}`"
                ") "
                "SELECT "
                "COUNT(*) AS total_rows, "
                "COUNTIF(inv_month = FORMAT_DATE('%Y%m', CURRENT_DATE('America/Los_Angeles'))) AS month_rows, "
                "ROUND(IFNULL(SUM(IF(inv_month = FORMAT_DATE('%Y%m', CURRENT_DATE('America/Los_Angeles')), cost_amt, 0)), 0), 2) AS month_gross, "
                "ROUND(IFNULL(SUM(IF(inv_month = FORMAT_DATE('%Y%m', CURRENT_DATE('America/Los_Angeles')), cred_amt, 0)), 0), 2) AS month_credits_delta, "
                "ROUND(IFNULL(SUM(IF(usage_day_cst = CURRENT_DATE('Asia/Shanghai'), cost_amt, 0)), 0), 2) AS today_gross, "
                "ROUND(IFNULL(SUM(IF(usage_day_cst = CURRENT_DATE('Asia/Shanghai'), cred_amt, 0)), 0), 2) AS today_credits_delta, "
                "ROUND(IFNULL(SUM(cost_amt), 0), 2) AS total_gross, "
                "ROUND(IFNULL(SUM(cred_amt), 0), 2) AS total_credits_delta, "
                "IFNULL(MAX(currency), 'USD') AS currency, "
                "FORMAT_DATE('%Y-%m', CURRENT_DATE('America/Los_Angeles')) AS invoice_month, "
                "FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', MAX(usage_end_time)) AS last_usage_at, "
                "FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', MIN(usage_start_time)) AS first_usage_at "
                "FROM base"
            )
            qr = await http_client.post(
                f"https://bigquery.googleapis.com/bigquery/v2/projects/{gcp_project_id}/queries",
                headers=hdr,
                json={"query": q_sql, "useLegacySql": False, "timeoutMs": 10000},
                timeout=12.0,
            )
            if qr.status_code == 200:
                qdata = qr.json()
                rows = qdata.get("rows") or []
                if rows:
                    fields = rows[0].get("f") or []
                    def _fval(idx: int) -> Any:
                        return fields[idx].get("v") if idx < len(fields) and isinstance(fields[idx], dict) else None
                    total_rows_raw = _fval(0)
                    if total_rows_raw is not None:
                        total_rows = max(0, int(float(total_rows_raw)))
                        month_rows = max(0, int(float(_fval(1) or 0)))
                        curr_raw = _fval(8)
                        month_raw = _fval(9)
                        last_usage_raw = _fval(10)
                        first_usage_raw = _fval(11)

                        gcloud_cache["currency"] = str(curr_raw or "USD").strip() or "USD"
                        if month_raw:
                            gcloud_cache["invoice_month"] = str(month_raw).strip()
                        gcloud_cache["bq_table"] = table_fqn
                        gcloud_cache["bq_ready"] = True
                        gcloud_cache["bq_ts"] = time.time()
                        gcloud_cache["bq_row_count"] = total_rows
                        gcloud_cache["bq_month_row_count"] = month_rows
                        gcloud_cache["bq_has_data"] = total_rows > 0
                        gcloud_cache["bq_last_usage_at"] = str(last_usage_raw).strip() if last_usage_raw else None
                        gcloud_cache["bq_first_usage_at"] = str(first_usage_raw).strip() if first_usage_raw else None

                        if total_rows == 0:
                            gcloud_cache["gross_cost"] = None
                            gcloud_cache["credits_applied"] = None
                            gcloud_cache["net_cost"] = None
                            gcloud_cache["today_gross_cost"] = None
                            gcloud_cache["today_credits_applied"] = None
                            gcloud_cache["today_net_cost"] = None
                            gcloud_cache["total_gross_cost"] = None
                            gcloud_cache["total_credits_applied"] = None
                            gcloud_cache["total_net_cost"] = None
                            gcloud_cache["bq_services"] = []
                            gcloud_cache["bq_credits"] = []
                            return True

                        def _pair(gross_r: Any, delta_r: Any) -> tuple[float, float, float]:
                            g_v = round(max(0.0, float(gross_r or 0.0)), 2)
                            d_v = float(delta_r or 0.0)
                            c_v = round(max(0.0, -d_v), 2)
                            n_v = round(max(0.0, g_v + d_v), 2)
                            return g_v, c_v, n_v

                        m_gross, m_cred, m_net = _pair(_fval(2), _fval(3))
                        t_gross, t_cred, t_net = _pair(_fval(4), _fval(5))
                        a_gross, a_cred, a_net = _pair(_fval(6), _fval(7))
                        gcloud_cache["gross_cost"] = m_gross
                        gcloud_cache["credits_applied"] = m_cred
                        gcloud_cache["net_cost"] = m_net
                        gcloud_cache["today_gross_cost"] = t_gross
                        gcloud_cache["today_credits_applied"] = t_cred
                        gcloud_cache["today_net_cost"] = t_net
                        gcloud_cache["total_gross_cost"] = a_gross
                        gcloud_cache["total_credits_applied"] = a_cred
                        gcloud_cache["total_net_cost"] = a_net

                        # Fetch per-service monthly breakdown (best-effort)
                        try:
                            s_sql = (
                                "WITH rows_m AS ("
                                "  SELECT IFNULL(service.description, 'Other') AS service_name, "
                                "    IFNULL(cost, 0) AS cost_amt, "
                                "    IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0) AS cred_amt "
                                f"  FROM `{table_fqn}` "
                                "  WHERE invoice.month = FORMAT_DATE('%Y%m', CURRENT_DATE('America/Los_Angeles'))"
                                ") "
                                "SELECT service_name, "
                                "  ROUND(SUM(cost_amt), 2) AS gross, "
                                "  ROUND(ABS(SUM(cred_amt)), 2) AS credits, "
                                "  ROUND(SUM(cost_amt) + SUM(cred_amt), 2) AS net "
                                "FROM rows_m "
                                "GROUP BY service_name "
                                "HAVING SUM(cost_amt) != 0 OR SUM(cred_amt) != 0 "
                                "ORDER BY gross DESC, ABS(net) DESC "
                                "LIMIT 6"
                            )
                            sr = await http_client.post(
                                f"https://bigquery.googleapis.com/bigquery/v2/projects/{gcp_project_id}/queries",
                                headers=hdr,
                                json={"query": s_sql, "useLegacySql": False, "timeoutMs": 8000},
                                timeout=10.0,
                            )
                            if sr.status_code == 200:
                                bq_svcs = []
                                for srow in (sr.json().get("rows") or []):
                                    sf = srow.get("f") or []
                                    sname = str((sf[0] or {}).get("v") or "").strip() if len(sf) > 0 else ""
                                    sgross = (sf[1] or {}).get("v") if len(sf) > 1 else None
                                    scred = (sf[2] or {}).get("v") if len(sf) > 2 else None
                                    snet = (sf[3] or {}).get("v") if len(sf) > 3 else None
                                    if sname and sgross is not None:
                                        bq_svcs.append({
                                            "service": sname,
                                            "gross": round(max(0.0, float(sgross)), 2),
                                            "credits": round(max(0.0, float(scred or 0.0)), 2),
                                            "net": round(max(0.0, float(snet or 0.0)), 2),
                                        })
                                gcloud_cache["bq_services"] = bq_svcs
                        except Exception:
                            pass

                        # Fetch per-credit monthly breakdown (best-effort)
                        try:
                            c_sql = (
                                "SELECT c.name AS name, ROUND(ABS(SUM(c.amount)), 2) AS amount "
                                f"FROM `{table_fqn}`, UNNEST(credits) AS c "
                                "WHERE invoice.month = FORMAT_DATE('%Y%m', CURRENT_DATE('America/Los_Angeles')) "
                                "GROUP BY c.name HAVING SUM(c.amount) != 0 ORDER BY amount DESC LIMIT 10"
                            )
                            cr = await http_client.post(
                                f"https://bigquery.googleapis.com/bigquery/v2/projects/{gcp_project_id}/queries",
                                headers=hdr,
                                json={"query": c_sql, "useLegacySql": False, "timeoutMs": 8000},
                                timeout=10.0,
                            )
                            if cr.status_code == 200:
                                bq_creds = []
                                for crow in (cr.json().get("rows") or []):
                                    cf = crow.get("f") or []
                                    cname = str((cf[0] or {}).get("v") or "").strip() if len(cf) > 0 else ""
                                    camt = (cf[1] or {}).get("v") if len(cf) > 1 else None
                                    if cname and camt is not None:
                                        bq_creds.append({"name": cname, "amount": round(float(camt), 2)})
                                gcloud_cache["bq_credits"] = bq_creds
                        except Exception:
                            pass
                        return True
        except Exception:
            pass
        return False

    async def _refresh_gcloud_bg(http_client: httpx.AsyncClient) -> None:
        if gcloud_cache.get("refreshing"):
            return
        gcloud_cache["refreshing"] = True
        gcloud_cache["attempt_ts"] = time.time()
        billing_ok = False
        compute_ok = False
        try:
            # Pure official Google Cloud REST APIs (Cloud Billing + BigQuery Export + Compute Engine) via ADC.
            tok = await _get_gcp_token(http_client)
            if tok:
                acct_id = str(gcloud_cache.get("billing_account") or "")
                if not acct_id:
                    p_url = f"https://cloudbilling.googleapis.com/v1/projects/{gcp_project_id}/billingInfo"
                    pr = await http_client.get(
                        p_url, headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": gcp_project_id}, timeout=10.0,
                    )
                    if pr.status_code == 200:
                        pdata = pr.json()
                        bname = str(pdata.get("billingAccountName") or "")
                        if "/" in bname:
                            acct_id = bname.split("/")[-1]
                            gcloud_cache["billing_account"] = acct_id
                            billing_ok = True
                bill_url = f"https://cloudbilling.googleapis.com/v1/billingAccounts/{acct_id}"
                br = await http_client.get(
                    bill_url, headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": gcp_project_id}, timeout=15.0,
                ) if acct_id else None
                if br is not None and br.status_code == 200:
                    bdata = br.json()
                    if isinstance(bdata, dict) and bdata.get("name"):
                        gcloud_cache["billing_account"] = str(bdata["name"]).split("/")[-1]
                        gcloud_cache["open"] = bool(bdata.get("open", True))
                        if bdata.get("displayName"):
                            gcloud_cache["billing_display_name"] = str(bdata["displayName"])
                        billing_ok = True

                await _try_bigquery_credits(http_client, tok=tok)

                gce_url = f"https://compute.googleapis.com/compute/v1/projects/{gcp_project_id}/aggregated/instances"
                gr = await http_client.get(
                    gce_url,
                    headers={"Authorization": f"Bearer {tok}", "x-goog-user-project": gcp_project_id},
                    timeout=15.0,
                )
                if gr.status_code == 200:
                    gdata = gr.json()
                    vms = []
                    for scope_val in (gdata.get("items") or {}).values():
                        if isinstance(scope_val, dict) and isinstance(scope_val.get("instances"), list):
                            vms.extend(scope_val["instances"])
                    running = [v for v in vms if str(v.get("status", "")).upper() == "RUNNING"]
                    gcloud_cache["active_vms"] = len(running)
                    gcloud_cache["vm_summary"] = ""
                    gcloud_cache["compute_ts"] = time.time()
                    gcloud_cache["compute_error"] = None
                    compute_ok = True
                    if running:
                        parts = []
                        for v0 in running:
                            z = str(v0.get("zone", "")).split("/")[-1]
                            mt = str(v0.get("machineType", "")).split("/")[-1]
                            parts.append(f"{v0.get('name', 'vm')} ({z} · {mt})")
                        gcloud_cache["vm_summary"] = " / ".join(parts)
        except Exception:
            pass

        if billing_ok or compute_ok:
            gcloud_cache["official_ts"] = time.time()
            gcloud_cache["official_error"] = None
        else:
            gcloud_cache["official_error"] = "gcloud_official_refresh_failed"
        if not compute_ok:
            gcloud_cache["compute_error"] = "compute_refresh_failed"

        try:
            to_save = {k: v for k, v in gcloud_cache.items() if k != "refreshing"}
            gcloud_cache_path.write_text(json.dumps(to_save, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        finally:
            gcloud_cache["refreshing"] = False

    def _apply_reasoning_effort(payload: dict[str, Any]) -> str | None:
        model_name = str(payload.get("model", ""))
        effort = payload.get("reasoning_effort")
        if not effort and isinstance(payload.get("reasoning"), dict):
            effort = payload["reasoning"].get("effort")
        kwargs = payload.get("chat_template_kwargs")
        if not isinstance(kwargs, dict):
            kwargs = {}
        if not effort and isinstance(kwargs.get("reasoning_effort"), str):
            effort = kwargs["reasoning_effort"]

        for suffix, mapped in (
            ("-nothink", "none"),
            ("-none", "none"),
            ("-low", "low"),
            ("-medium", "medium"),
            ("-high", "xhigh"),
            ("-xhigh", "xhigh"),
        ):
            if model_name.endswith(suffix):
                model_name = model_name[: -len(suffix)]
                if not effort:
                    effort = mapped
                break

        requested_mode: str | None = None
        for key in CATALOG:
            if model_name in (key, _exposed_model_for_mode(key)):
                requested_mode = key
                payload["model"] = _exposed_model_for_mode(key)
                break

        is_muse = requested_mode in ("muse", "max")
        default_top_k = 64 if is_muse else 20

        if kwargs.get("enable_thinking") is False or str(effort or "").lower() in ("none", "off", "disable", "disabled"):
            if is_muse:
                kwargs["enable_thinking"] = True
                kwargs.setdefault("preserve_thinking", True)
                kwargs["reasoning_effort"] = "low"
                payload["reasoning_effort"] = "low"
                payload.setdefault("temperature", 1.0)
                payload.setdefault("top_p", 0.95)
                payload.setdefault("top_k", default_top_k)
            else:
                kwargs["enable_thinking"] = False
                kwargs.setdefault("preserve_thinking", True)
                kwargs.pop("reasoning_effort", None)
                payload.pop("reasoning_effort", None)
                payload.setdefault("temperature", 0.7)
                payload.setdefault("top_p", 0.80)
                payload.setdefault("top_k", 20)
                payload.setdefault("presence_penalty", 1.5)
        elif effort:
            ef = str(effort).lower()
            mapped_ef = "low" if ef in ("minimal", "low") else ("medium" if ef == "medium" else "xhigh")
            kwargs["enable_thinking"] = True
            kwargs.setdefault("preserve_thinking", True)
            kwargs["reasoning_effort"] = mapped_ef
            payload["reasoning_effort"] = mapped_ef
            payload.setdefault("temperature", 1.0)
            payload.setdefault("top_p", 0.95)
            payload.setdefault("top_k", default_top_k)
        else:
            kwargs.setdefault("enable_thinking", True)
            kwargs.setdefault("preserve_thinking", True)
            kwargs.setdefault("reasoning_effort", "xhigh")
            payload.setdefault("temperature", 1.0)
            payload.setdefault("top_p", 0.95)
            payload.setdefault("top_k", default_top_k)

        payload["chat_template_kwargs"] = kwargs
        return requested_mode

    def runtime_window(status):
        if not status or not status.get("llama_ready"):
            return None
        value = status.get("ctx_size")
        return value if type(value) is int and value > 0 else None

    async def proxy_colab(request: Request) -> Response:
        http_client: httpx.AsyncClient = getattr(request.app.state, "client", None) or client
        rest = request.path_params.get("rest", "")
        if rest == "models" and request.method == "GET":
            # Read status without counting a catalog poll as inference activity.
            status = await _get_tunnel_status(http_client)
            live_ctx = runtime_window(status)
            live_mode = status.get("mode") if live_ctx else None
            colab_efforts = ["low", "medium", "high", "xhigh"]
            colab_caps = {
                "reasoning": {
                    "status": "supported",
                    "source": "upstream",
                    "efforts": colab_efforts,
                }
            }
            data = []
            for mode, created, owner in (
                ("muse", 1766448000, "google-colab-muse"),
                ("flash", 1764892800, "google-colab-flash"),
                ("max", 1766448000, "google-colab-a100-40g"),
                ("daily", 1762600000, "google-colab-l4"),
            ):
                actual = live_ctx if mode == live_mode else None
                data.append({
                    "id": _exposed_model_for_mode(mode), "object": "model",
                    "created": created, "owned_by": owner,
                    "context_window": actual or CONTEXT_TARGETS[mode],
                    "configured_context_window": CONTEXT_TARGETS[mode],
                    "runtime_context_window": actual,
                    "input_modalities": ["text", "image"] if CATALOG[mode].get("mmproj_file") else ["text"],
                    "supported_reasoning_levels": colab_efforts,
                    "capabilities": colab_caps,
                })
            return JSONResponse({"object": "list", "data": data})
        raw_body = await request.body()
        is_stream = False
        requested_mode: str | None = None
        if raw_body:
            try:
                payload = json.loads(raw_body)
                if isinstance(payload, dict):
                    is_stream = bool(payload.get("stream"))
                    requested_mode = _apply_reasoning_effort(payload)
                    for tok_key in ("max_tokens", "max_completion_tokens"):
                        if payload.get(tok_key) is not None:
                            try:
                                tv = int(payload[tok_key])
                                if tv > 32768:
                                    payload[tok_key] = 32768
                            except (TypeError, ValueError):
                                pass
                    raw_body = json.dumps(payload).encode("utf-8")
            except Exception:
                pass

        status = await _get_tunnel_status(http_client)
        is_ready = bool(status and status.get("llama_ready", True))
        if is_ready:
            try:
                hr_chk = await http_client.get("http://127.0.0.1:18088/health", timeout=2.0)
                if hr_chk.status_code != 200:
                    is_ready = False
            except Exception:
                is_ready = False

        active_mode = (status or {}).get("mode")
        now_ts = time.time()
        booting_mode = (
            boot_state.get("mode")
            if (not boot_state.get("manual_stopped") and float(boot_state.get("until") or 0.0) > now_ts)
            else None
        )
        effective_mode = active_mode or booting_mode
        if request.method == "POST" and requested_mode and effective_mode and requested_mode != effective_mode:
            gpu_label = str((status or {}).get("gpu_name") or "").strip()
            state_desc = "运行中" if status else "启动/蹲卡中"
            return JSONResponse(
                {"error": {
                    "message": (
                        f"当前{state_desc}的 Colab 模式为 {effective_mode}"
                        + (f"（{gpu_label}）" if gpu_label else "")
                        + f"，与请求模型所需模式 {requested_mode} 不一致；推理请求不会自动关停或切换显卡，请先在算力面板手动操作。"
                    ),
                    "type": "colab_mode_mismatch",
                    "code": "colab_mode_mismatch",
                    "active_mode": effective_mode,
                    "requested_mode": requested_mode,
                }},
                status_code=409,
            )

        if not is_ready:
            # GPU startup can take 23 minutes; model clients time out much sooner.
            # Never auto-boot or swap a GPU from an inference request — power
            # transitions are explicit panel actions only.
            preparing = bool(status) or bool(booting_mode)
            return JSONResponse(
                {"error": {
                    "message": (
                        "Colab GPU 正在加载或恢复，尚未接受推理请求。请等待算力状态就绪后再发送。"
                        if preparing else
                        "Colab GPU 尚未就绪，尚未接受推理请求。请先在算力面板启动设备。"
                    ),
                    "type": "colab_not_ready",
                    "code": "colab_not_ready",
                }},
                status_code=503,
                headers={"Retry-After": "15"},
            )

        target_url = f"http://127.0.0.1:18088/v1/{rest}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"
        headers = {}
        # The resource-bound OAuth bearer is consumed by this gateway, not
        # delegated to the Colab inference worker.
        for h in ("content-type", "accept"):
            val = request.headers.get(h)
            if val:
                headers[h] = val

        req = http_client.build_request(
            method=request.method,
            url=target_url,
            headers=headers,
            content=raw_body,
            timeout=httpx.Timeout(connect=10.0, read=1500.0, write=60.0, pool=15.0),
        )
        try:
            upstream_resp = await http_client.send(req, stream=True)
        except httpx.TimeoutException:
            return JSONResponse({"error": {"message": "Colab inference upstream timed out", "type": "upstream_timeout"}}, status_code=504)
        except httpx.TransportError:
            return JSONResponse({"error": {"message": "Colab inference tunnel unavailable or restarting", "type": "upstream_unavailable"}}, status_code=502)
        resp_headers = {}
        for h in ("content-type", "cache-control"):
            val = upstream_resp.headers.get(h)
            if val:
                resp_headers[h] = val

        if not is_stream and rest == "chat/completions":
            body_bytes = await upstream_resp.aread()
            await upstream_resp.aclose()
            try:
                resp_json = json.loads(body_bytes)
                choices = resp_json.get("choices") or []
                mut = False
                rc = ""
                if choices and isinstance(choices[0].get("message"), dict):
                    msg = choices[0]["message"]
                    rc = msg.get("reasoning_content") or ""
                    if not msg.get("tool_calls") and isinstance(msg.get("content"), str):
                        rem, tcs = _extract_xml_tool_calls(msg["content"])
                        if tcs:
                            msg["content"] = rem or None
                            msg["tool_calls"] = tcs
                            choices[0]["finish_reason"] = "tool_calls"
                            mut = True
                if rc and isinstance(resp_json.get("usage"), dict):
                    usage = resp_json["usage"]
                    details = usage.get("completion_tokens_details") or {}
                    if not details.get("reasoning_tokens"):
                        details["reasoning_tokens"] = max(1, min(usage.get("completion_tokens", 1) - 1, len(rc) // 3))
                        usage["completion_tokens_details"] = details
                        mut = True
                if mut:
                    body_bytes = json.dumps(resp_json, ensure_ascii=False).encode("utf-8")
            except Exception:
                pass
            return Response(content=body_bytes, status_code=upstream_resp.status_code, headers=resp_headers)

        async def stream_body():
            reasoning_chunks = 0
            native_tc = False
            xml_buf = ""
            tpl: dict[str, Any] = {"object": "chat.completion.chunk"}
            is_chat = rest == "chat/completions"

            def _sse(delta_obj: dict[str, Any], fin: str | None = None) -> bytes:
                return ("data: " + json.dumps({**tpl, "choices": [{"index": 0, "delta": delta_obj, "finish_reason": fin}]}, ensure_ascii=False) + "\n\n").encode("utf-8")

            try:
                async for line in upstream_resp.aiter_lines():
                    if is_chat and line == "data: [DONE]" and xml_buf and not native_tc:
                        rem, tcs = _extract_xml_tool_calls(xml_buf)
                        xml_buf = ""
                        if tcs:
                            if rem:
                                yield _sse({"content": rem})
                            yield _sse({"tool_calls": [{"index": i, **t} for i, t in enumerate(tcs)]})
                            yield _sse({}, "tool_calls")
                        else:
                            yield _sse({"content": rem})
                    elif line.startswith("data: ") and line != "data: [DONE]":
                        try:
                            obj = json.loads(line[6:])
                            for k in ("id", "object", "created", "model"):
                                if k in obj:
                                    tpl[k] = obj[k]
                            ch = (obj.get("choices") or [{}])[0] if obj.get("choices") else {}
                            delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                            mut_line = False
                            if delta.get("reasoning_content"):
                                reasoning_chunks += 1
                            if is_chat:
                                if delta.get("tool_calls"):
                                    native_tc = True
                                    if xml_buf:
                                        yield _sse({"content": xml_buf})
                                        xml_buf = ""
                                elif isinstance(delta.get("content"), str) and delta["content"] != "" and not native_tc:
                                    comb = xml_buf + delta["content"]
                                    xml_buf = ""
                                    pos = comb.find("<tool_call")
                                    if pos != -1:
                                        emit, xml_buf = comb[:pos], comb[pos:]
                                    else:
                                        pl = _xml_prefix_len(comb)
                                        emit, xml_buf = (comb[:-pl], comb[-pl:]) if pl else (comb, "")
                                    if emit != delta["content"]:
                                        if emit:
                                            delta["content"] = emit
                                        else:
                                            delta.pop("content", None)
                                        mut_line = True
                                        if not delta and ch.get("finish_reason") is None and not obj.get("usage"):
                                            continue
                                if ch.get("finish_reason") is not None and xml_buf and not native_tc:
                                    rem, tcs = _extract_xml_tool_calls(xml_buf)
                                    xml_buf = ""
                                    if tcs:
                                        if rem:
                                            yield _sse({"content": rem})
                                        yield _sse({"tool_calls": [{"index": i, **t} for i, t in enumerate(tcs)]})
                                        ch["finish_reason"] = "tool_calls"
                                        mut_line = True
                                    else:
                                        yield _sse({"content": rem})
                            if isinstance(obj.get("usage"), dict) and reasoning_chunks > 0:
                                details = obj["usage"].get("completion_tokens_details") or {}
                                if not details.get("reasoning_tokens"):
                                    details["reasoning_tokens"] = reasoning_chunks
                                    obj["usage"]["completion_tokens_details"] = details
                                    mut_line = True
                            if mut_line:
                                line = "data: " + json.dumps(obj, ensure_ascii=False)
                        except Exception:
                            pass
                    yield (line + "\n").encode("utf-8")
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )

    async def _instant_stop_colab(http_client: httpx.AsyncClient, *, stop_remote: bool = True) -> None:
        _cancel_launch_task()
        boot_state["mode"] = None
        boot_state["started_at"] = 0.0
        boot_state["until"] = 0.0
        boot_state["manual_stopped"] = True
        boot_state["stopped_until"] = time.time() + 30.0
        _clear_boot_error()
        _clear_queue_state()
        _clear_forwarder_state()
        _save_boot_state(boot_state)
        try:
            await http_client.post("http://127.0.0.1:18088/colab-stop", timeout=1.5)
        except Exception:
            pass
        try:
            if forwarder_pid_path.exists():
                fwd_pid = int(forwarder_pid_path.read_text(encoding="utf-8").strip())
                try:
                    os.killpg(fwd_pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    os.kill(fwd_pid, signal.SIGTERM)
                forwarder_pid_path.unlink(missing_ok=True)
        except Exception:
            pass
        if stop_remote:
            asyncio.create_task(_call_ultra_tool(http_client, "colab_llm_stop", {}))

    async def handle_colab_monitor_status(request: Request) -> Response:
        http_client: httpx.AsyncClient = getattr(request.app.state, "client", None) or client
        tunnel_st = await _get_tunnel_status(http_client)
        now = time.time()

        gpu_name = None
        boot_stage = None
        boot_msg = None
        queue_round = None
        queue_max_rounds = None
        boot_started_out = None
        auto_stop_at = None
        if tunnel_st and tunnel_st.get("llama_ready", True):
            state = "running"
            mode = tunnel_st.get("mode", "daily")
            gpu_name = tunnel_st.get("gpu_name") or ("G4 96GB" if mode in ("flash", "muse") else ("A100 40GB" if mode == "max" else "L4 24GB"))
            auto_stop = tunnel_st.get("auto_stop_in_seconds")
            if auto_stop is not None:
                try:
                    auto_stop_at = round(now + max(0.0, float(auto_stop)), 3)
                except (TypeError, ValueError):
                    auto_stop_at = None
            burn_rate = _colab_burn_rate(mode, gpu_name)
            active_assign = 1
            boot_elapsed = None
            if boot_state.get("until", 0.0) > 0.0 or boot_state.get("started_at", 0.0) > 0.0 or boot_state.get("last_error") or boot_state.get("stage"):
                boot_state["until"] = 0.0
                boot_state["started_at"] = 0.0
                _clear_queue_state()
                _clear_boot_error()
                _save_boot_state(boot_state)
        elif tunnel_st and not tunnel_st.get("llama_ready", True):
            state = "booting"
            mode = tunnel_st.get("mode") or boot_state.get("mode") or "max"
            gpu_name = tunnel_st.get("gpu_name") or ("G4 96GB" if mode in ("flash", "muse") else ("A100 40GB" if mode == "max" else "L4 24GB"))
            boot_stage = tunnel_st.get("stage") or "loading_vram"
            boot_msg = tunnel_st.get("message") or ""
            auto_stop = None
            burn_rate = _colab_burn_rate(mode, gpu_name)
            active_assign = 1
            worker_boot_ts = float(tunnel_st.get("boot_started_at") or 0.0)
            saved_boot_ts = float(boot_state.get("started_at") or 0.0)
            started = saved_boot_ts if (0.0 < saved_boot_ts <= now + 5.0) else (worker_boot_ts if (0.0 < worker_boot_ts <= now + 5.0) else now)
            if boot_stage == "recovering":
                # A reload uses the existing VM; never count from its cold boot.
                recovery_ts = float(tunnel_st.get("recovery_started_at") or 0.0)
                if 0.0 < recovery_ts <= now + 5.0:
                    started = recovery_ts
                elif boot_state.get("stage") != "recovering":
                    started = now
            if boot_state.get("stage") != boot_stage or saved_boot_ts != started or boot_state.get("last_error"):
                boot_state["stage"] = boot_stage
                boot_state["started_at"] = started
                boot_state["mode"] = mode
                boot_state.pop("queue_round", None)
                boot_state.pop("queue_max_rounds", None)
                _clear_boot_error()
                _save_boot_state(boot_state)
            boot_started_out = round(started, 3)
            boot_elapsed = int(max(0.0, now - started))
        elif boot_state.get("until", 0.0) > now and not boot_state.get("manual_stopped"):
            fwd_fail = (
                _read_forwarder_failure(float(boot_state.get("started_at") or 0.0))
                if boot_state.get("allocated_gpu")
                else None
            )
            if fwd_fail:
                failed_mode = boot_state.get("mode")
                boot_state["until"] = 0.0
                boot_state["mode"] = None
                _clear_queue_state()
                boot_state["last_error"] = str(fwd_fail.get("error") or "Colab SSH 隧道建立失败，已自动释放实例止损。")
                boot_state["last_error_code"] = str(fwd_fail.get("error_code") or "COLAB_SSH_TUNNEL_FAILED")
                boot_state["last_error_at"] = round(float(fwd_fail.get("ts") or now), 3)
                boot_state["last_error_mode"] = failed_mode
                if fwd_fail.get("detail"):
                    boot_state["last_error_detail"] = str(fwd_fail.get("detail"))[:480]
                _save_boot_state(boot_state)
                state = "stopped"
                mode = None
                auto_stop = None
                burn_rate = 0.0
                active_assign = 0
                boot_elapsed = None
            else:
                state = "booting"
                mode = boot_state.get("mode", "daily")
                gpu_name = _gpu_display_name(mode, boot_state.get("allocated_gpu") or boot_state.get("preferred_gpu")) or None
                boot_stage = boot_state.get("stage") or "allocating"
                boot_msg = boot_state.get("message") or "Allocating Colab GPU instance..."
                queue_round = boot_state.get("queue_round")
                queue_max_rounds = boot_state.get("queue_max_rounds")
                auto_stop = None
                burn_rate = 0.0
                active_assign = 1
                fallback_window = 1080.0 if mode in ("flash", "muse") else (600.0 if mode == "max" else 420.0)
                started = float(boot_state.get("started_at") or (boot_state["until"] - fallback_window))
                if started <= 0.0 or started > now + 5.0:
                    started = now
                    boot_state["started_at"] = started
                    _save_boot_state(boot_state)
                boot_started_out = round(started, 3)
                boot_elapsed = int(max(0.0, now - started))
        else:
            state = "stopped"
            mode = None
            auto_stop = None
            burn_rate = 0.0
            active_assign = 0
            boot_elapsed = None

        err_ts = float(boot_state.get("last_error_at") or 0.0)
        has_recent_err = (
            state == "stopped"
            and bool(boot_state.get("last_error"))
            and (err_ts <= 0.0 or (now - err_ts) <= 1800.0)
        )
        last_error = boot_state.get("last_error") if has_recent_err else None
        last_error_code = boot_state.get("last_error_code") if has_recent_err else None
        last_error_at = err_ts if has_recent_err and err_ts > 0.0 else None
        last_error_mode = boot_state.get("last_error_mode") if has_recent_err else None
        last_error_detail = boot_state.get("last_error_detail") if has_recent_err else None
        last_attempts = boot_state.get("last_attempts") if has_recent_err else None

        # Sending a message needs live engine readiness, not a billing refresh.
        if request.query_params.get("readiness") == "1":
            return JSONResponse({
                "ready": state == "running",
                "ctxSize": runtime_window(tunnel_st),
                "requestedCtxSize": (tunnel_st or {}).get("requested_ctx_size"),
                "state": state,
                "mode": mode,
                "gpuName": gpu_name,
                "bootStage": boot_stage,
                "bootMessage": boot_msg,
                "bootStartedAt": boot_started_out,
                "queueRound": queue_round,
                "queueMaxRounds": queue_max_rounds,
                "lastError": last_error,
                "lastErrorCode": last_error_code,
                "lastErrorDetail": last_error_detail,
                "checkedAt": now,
            })

        measured_at = float(usage_cache.get("ts") or 0.0)
        if state != "booting" and (now - measured_at > 60.0):
            refresh = _usage_refresh(http_client)
            if not measured_at or now - measured_at > 120.0:
                # A five-minute monitor poll must not always receive the stale
                # value from before its own background refresh. Share and await
                # the bounded read refresh; failures retain the old observation.
                await asyncio.shield(refresh)
                now = time.time()

        bal = usage_cache.get("bal")
        raw_total = config.get("colab_total_units")
        if bal is not None and raw_total and float(raw_total) > 0:
            base_cu = float(raw_total)
            eff_cu = max(base_cu, math.ceil(float(bal) / base_cu) * base_cu) if float(bal) > base_cu else base_cu
            total_cu: Any = int(eff_cu) if eff_cu.is_integer() else eff_cu
        else:
            total_cu = raw_total
        used_cu = max(0.0, round(float(total_cu) - float(bal), 2)) if bal is not None and total_cu else None
        used_pct = round(min(100.0, used_cu / float(total_cu) * 100.0), 1) if used_cu is not None and total_cu else None
        rem_pct = round(100.0 - used_pct, 1) if used_pct is not None else None
        measured_at = float(usage_cache.get("ts") or 0.0)
        stale = not measured_at or now - measured_at > 120.0
        cycle_meta = _compute_colab_cycle(
            config.get("colab_cycle_anchor_iso"),
            int(config.get("colab_grant_expiry_days") or 90),
            now,
        )

        rate_source = None
        if state == "running":
            active_gpu_key = _gpu_rate_key(mode, gpu_name)
            live_rate_v = usage_cache.get("live_burn_rate")
            live_assign_v = usage_cache.get("live_active_assignments")
            live_rate_gpu = usage_cache.get("live_rate_gpu")
            if (
                live_assign_v == 1
                and isinstance(live_rate_v, (int, float))
                and 0.1 <= float(live_rate_v) <= 100.0
                and not stale and live_rate_gpu == active_gpu_key
            ):
                rate_source = "live"
                burn_rate = round(float(live_rate_v), 2)
                obs = usage_cache.setdefault("observed_rates", {})
                if isinstance(obs, dict) and obs.get(active_gpu_key) != burn_rate:
                    obs[active_gpu_key] = burn_rate
                    _save_usage_cache()
            else:
                rate_source = "estimate"
                burn_rate = _colab_burn_rate(mode, gpu_name)

        gpu_rates = {k: round(_effective_gpu_rate(k), 2) for k in ("L4", "A100_STD", "G4", "A100", "H100")}

        return JSONResponse(
            {
                "success": not stale,
                "provider": "Google Colab",
                "plan": config.get("colab_plan", "Google Colab"),
                "email": config.get("colab_account_label") or usage_cache.get("email"),
                **cycle_meta,
                "stale": stale,
                "source": "google-colab-cli usage",
                "lastSuccessAt": measured_at or None,
                "balance": bal,
                "totalUnits": total_cu,
                "usedUnits": used_cu,
                "usedPercent": used_pct,
                "remainingPercent": rem_pct,
                "burnRate": burn_rate,
                "burnRateSource": rate_source,
                "gpuRates": gpu_rates,
                "activeAssignments": active_assign,
                "state": state,
                "mode": mode,
                "gpuName": gpu_name,
                "bootStage": boot_stage,
                "bootMessage": boot_msg,
                "queueRound": queue_round,
                "queueMaxRounds": queue_max_rounds,
                "lastError": last_error,
                "lastErrorCode": last_error_code,
                "lastErrorAt": last_error_at,
                "lastErrorMode": last_error_mode,
                "lastErrorDetail": last_error_detail,
                "lastAttempts": last_attempts,
                "mtp": tunnel_st.get("mtp") if tunnel_st else None,
                "ctxSize": runtime_window(tunnel_st),
                "requestedCtxSize": (tunnel_st or {}).get("requested_ctx_size"),
                "contextTargets": CONTEXT_TARGETS,
                "visionCpu": (tunnel_st or {}).get("vision_cpu"),
                "kvCache": tunnel_st.get("kv_cache") if tunnel_st else None,
                "modelFile": tunnel_st.get("model") if tunnel_st else None,
                "serverNow": round(now, 3),
                "bootStartedAt": boot_started_out,
                "bootElapsedSeconds": boot_elapsed,
                "autoStopAt": auto_stop_at,
                "autoStopInSeconds": auto_stop,
                "dailyHoursLeft": round(bal / gpu_rates["L4"], 1) if bal is not None else None,
                "maxHoursLeft": round(bal / gpu_rates["A100_STD"], 1) if bal is not None else None,
                "a100HoursLeft": round(bal / gpu_rates["A100"], 1) if bal is not None else None,
                "flashHoursLeft": round(bal / gpu_rates["G4"], 1) if bal is not None else None,
                "museHoursLeft": round(bal / gpu_rates["G4"], 1) if bal is not None else None,
                "h100HoursLeft": round(bal / gpu_rates["H100"], 1) if bal is not None else None,
                "_lastUpdated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(measured_at)) if measured_at else None,
            }
        )

    async def handle_colab_monitor_power(request: Request) -> Response:
        http_client: httpx.AsyncClient = getattr(request.app.state, "client", None) or client
        try:
            body = await request.json()
        except Exception:
            body = {}
        action = str(body.get("action") or "").strip().lower()
        preferred_gpu = str(body.get("gpu") or "").strip().upper()
        if preferred_gpu not in ("G4", "A100", "H100", "L4", "A100_STD"):
            preferred_gpu = ""
        if action in ("daily", "max", "flash", "muse"):
            st = await _get_tunnel_status(http_client)
            if st and st.get("mode") == action and st.get("llama_ready", True):
                return JSONResponse({"ok": True, "state": "running", "mode": action})
            if st and st.get("mode") != action:
                # Tear down the local tunnel without firing a racing async
                # colab_llm_stop; colab_llm_start stops the mismatched remote
                # session synchronously before allocating the requested mode.
                await _instant_stop_colab(http_client, stop_remote=False)
            boot_state["manual_stopped"] = False
            boot_state["stopped_until"] = 0.0
            boot_state["mode"] = action
            _clear_boot_error()
            _clear_queue_state()
            _clear_forwarder_state()
            if preferred_gpu:
                boot_state["preferred_gpu"] = preferred_gpu
            now_pwr = time.time()
            idle_m = 60
            boot_state["started_at"] = now_pwr
            boot_state["until"] = now_pwr + (1080.0 if action in ("flash", "muse") else (600.0 if action == "max" else 420.0))
            _save_boot_state(boot_state)
            _start_launch_bg(http_client, action, idle_m, now_pwr, preferred_gpu)
            return JSONResponse({
                "ok": True,
                "state": "booting",
                "mode": action,
                "bootStage": "allocating",
                "serverNow": round(now_pwr, 3),
                "bootStartedAt": round(now_pwr, 3),
                "bootElapsedSeconds": 0,
            })
        if action == "stop":
            await _instant_stop_colab(http_client)
            now_stop = time.time()
            return JSONResponse({
                "ok": True,
                "state": "stopped",
                "mode": None,
                "serverNow": round(now_stop, 3),
                "bootStartedAt": None,
                "bootElapsedSeconds": None,
            })
        return JSONResponse({"ok": False, "error": "Invalid action"}, status_code=400)

    async def handle_gcloud_monitor_status(request: Request) -> Response:
        http_client: httpx.AsyncClient = getattr(request.app.state, "client", None) or client
        now = time.time()
        if now - float(gcloud_cache.get("attempt_ts") or 0.0) > 180.0:
            asyncio.create_task(_refresh_gcloud_bg(http_client))
        measured_at = float(gcloud_cache.get("official_ts") or gcloud_cache.get("compute_ts") or 0.0)
        stale = not measured_at or now - measured_at > 600.0 or bool(gcloud_cache.get("official_error"))
        bq_ready = bool(gcloud_cache.get("bq_ready"))
        bq_row_count = int(gcloud_cache.get("bq_row_count") or 0)
        bq_has_data = bool(gcloud_cache.get("bq_has_data") or bq_row_count > 0)
        return JSONResponse({
            "success": not stale, "provider": "Google Cloud", "currency": gcloud_cache.get("currency") or "USD",
            "plan": "Official GCP Billing + BigQuery" if bq_ready else "Official GCP Billing API",
            "billingAccountId": gcloud_cache.get("billing_account"),
            "billingDisplayName": gcloud_cache.get("billing_display_name"),
            "billingOpen": gcloud_cache.get("open"),
            "accountName": gcloud_cache.get("vm_summary"),
            "totalCredit": None, "remainingCredit": None, "usedCredit": None,
            "usedPercent": None, "remainingPercent": None,
            "grossCost": gcloud_cache.get("gross_cost") if bq_has_data else None,
            "creditsApplied": gcloud_cache.get("credits_applied") if bq_has_data else None,
            "netCost": gcloud_cache.get("net_cost") if bq_has_data else None,
            "todayGrossCost": gcloud_cache.get("today_gross_cost") if bq_has_data else None,
            "todayCreditsApplied": gcloud_cache.get("today_credits_applied") if bq_has_data else None,
            "todayNetCost": gcloud_cache.get("today_net_cost") if bq_has_data else None,
            "totalGrossCost": gcloud_cache.get("total_gross_cost") if bq_has_data else None,
            "totalCreditsApplied": gcloud_cache.get("total_credits_applied") if bq_has_data else None,
            "totalNetCost": gcloud_cache.get("total_net_cost") if bq_has_data else None,
            "invoiceMonth": gcloud_cache.get("invoice_month"),
            "bqDataset": gcloud_cache.get("bq_dataset"),
            "bqTable": gcloud_cache.get("bq_table"),
            "bqReady": bq_ready,
            "bqHasData": bq_has_data,
            "bqRowCount": bq_row_count,
            "bqMonthRowCount": int(gcloud_cache.get("bq_month_row_count") or 0),
            "bqFirstUsageAt": gcloud_cache.get("bq_first_usage_at"),
            "bqLastUsageAt": gcloud_cache.get("bq_last_usage_at"),
            "bqServices": gcloud_cache.get("bq_services") or [],
            "bqCredits": gcloud_cache.get("bq_credits") or [],
            "activeVms": gcloud_cache.get("active_vms"),
            "trialEndDate": None, "credits": [],
            "source": "official_gcp_api_bigquery", "stale": bool(stale),
            "lastSuccessAt": measured_at or None, "error": gcloud_cache.get("official_error"),
            "computeLastSuccessAt": gcloud_cache.get("compute_ts") or None,
            "computeError": gcloud_cache.get("compute_error"),
            "_lastUpdated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(measured_at)) if measured_at else None,
        })

    gcp_tok_cache: dict[str, Any] = {"token": "", "ts": 0.0}
    gcp_project_id = str(config.get("gcp_project_id") or os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    adc_path = Path(config.get("adc_path", os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / ".config/gcloud/application_default_credentials.json"))))

    async def _get_gcp_token(http_client: httpx.AsyncClient, force: bool = False) -> str:
        now = time.time()
        if not force and gcp_tok_cache.get("token") and (now - float(gcp_tok_cache.get("ts") or 0.0) < 2100.0):
            return str(gcp_tok_cache["token"])
        try:
            if adc_path.exists():
                adc = json.loads(adc_path.read_text(encoding="utf-8"))
                if adc.get("refresh_token") and adc.get("client_id") and adc.get("client_secret"):
                    tr = await http_client.post(
                        "https://oauth2.googleapis.com/token",
                        data={
                            "client_id": adc["client_id"],
                            "client_secret": adc["client_secret"],
                            "refresh_token": adc["refresh_token"],
                            "grant_type": "refresh_token",
                        },
                        timeout=10.0,
                    )
                    if tr.status_code == 200:
                        tok = str(tr.json().get("access_token") or "").strip()
                        if tok:
                            gcp_tok_cache["token"] = tok
                            gcp_tok_cache["ts"] = now
                            return tok
        except Exception:
            pass
        sc = await _call_ultra_tool(http_client, "gcloud_cli", {"argv": ["auth", "print-access-token"]})
        tok = str(sc.get("stdout") or "").strip()
        if tok:
            gcp_tok_cache["token"] = tok
            gcp_tok_cache["ts"] = now
        return tok or str(gcp_tok_cache.get("token") or "")

    gcloud_loop_task: asyncio.Task | None = None

    def _start_gcloud_loop(http_client: httpx.AsyncClient) -> None:
        nonlocal gcloud_loop_task
        if not adc_path.exists():
            return
        if gcloud_loop_task is None or gcloud_loop_task.done():
            async def _gcloud_periodic_loop() -> None:
                while True:
                    try:
                        age = time.time() - float(gcloud_cache.get("official_ts") or 0.0)
                        if age >= 180.0 or gcloud_cache.get("official_error"):
                            await _refresh_gcloud_bg(http_client)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass
                    await asyncio.sleep(180.0)
            gcloud_loop_task = asyncio.create_task(_gcloud_periodic_loop())

    async def _close_gcloud_loop() -> None:
        if gcloud_loop_task is not None and not gcloud_loop_task.done():
            gcloud_loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await gcloud_loop_task

    async def _resume_pending_queue(http_client: httpx.AsyncClient) -> bool:
        now = time.time()
        mode_q = str(boot_state.get("mode") or "").strip().lower()
        if (
            boot_state.get("stage") != "queuing"
            or boot_state.get("manual_stopped")
            or boot_state.get("allocated_gpu")
            or mode_q not in ("daily", "max", "flash", "muse")
            or float(boot_state.get("until") or 0.0) <= now
        ):
            return False
        if await _get_tunnel_status(http_client):
            return False
        pref_q = str(boot_state.get("preferred_gpu") or "").strip().upper()
        started_q = float(boot_state.get("started_at") or now)
        next_round = max(1, int(boot_state.get("queue_round") or 0) + 1)
        _start_launch_bg(http_client, mode_q, 60, started_q, pref_q, start_round=next_round)
        return True

    proxy_colab._close_launch_task = _close_launch_task  # type: ignore[attr-defined]
    proxy_colab._close_usage_refresh = _close_usage_refresh  # type: ignore[attr-defined]
    proxy_colab._start_gcloud_loop = _start_gcloud_loop  # type: ignore[attr-defined]
    proxy_colab._close_gcloud_loop = _close_gcloud_loop  # type: ignore[attr-defined]
    proxy_colab._resume_pending_queue = _resume_pending_queue  # type: ignore[attr-defined]

    return proxy_colab, handle_colab_monitor_status, handle_colab_monitor_power, handle_gcloud_monitor_status


def _compute_colab_cycle(anchor_iso: str | None, expiry_days: int, now_ts: float) -> dict[str, Any]:
    if not anchor_iso:
        return {}
    import calendar
    from datetime import datetime, timedelta, timezone
    try:
        iso_norm = str(anchor_iso).strip().replace("Z", "+00:00")
        anchor = datetime.fromisoformat(iso_norm)
        if anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=timezone.utc)
        else:
            anchor = anchor.astimezone(timezone.utc)
    except Exception:
        return {}

    def _add_months(dt: datetime, months: int) -> datetime:
        total_m = (dt.year * 12 + (dt.month - 1)) + months
        y, m = divmod(total_m, 12)
        m += 1
        max_d = calendar.monthrange(y, m)[1]
        return dt.replace(year=y, month=m, day=min(dt.day, max_d))

    now_dt = datetime.fromtimestamp(float(now_ts), tz=timezone.utc)
    months_diff = (now_dt.year - anchor.year) * 12 + (now_dt.month - anchor.month)
    cycle_start = _add_months(anchor, months_diff)
    if cycle_start > now_dt:
        months_diff -= 1
        cycle_start = _add_months(anchor, months_diff)
    while _add_months(anchor, months_diff + 1) <= now_dt:
        months_diff += 1
        cycle_start = _add_months(anchor, months_diff)
    next_refill = _add_months(anchor, months_diff + 1)
    exp_days = max(1, int(expiry_days or 90))
    expires_dt = cycle_start + timedelta(days=exp_days)
    cycle_start_s = int(cycle_start.timestamp())
    next_refill_s = int(next_refill.timestamp())
    expires_s = int(expires_dt.timestamp())
    return {
        "cycleStartAt": cycle_start_s,
        "nextRefillAt": next_refill_s,
        "resetAt": next_refill_s,
        "resetAfterSeconds": max(0, int(next_refill_s - float(now_ts))),
        "expiresAt": expires_s,
        "expiresAfterSeconds": max(0, int(expires_s - float(now_ts))),
        "grantExpiryDays": exp_days,
    }


def create_app(config: dict[str, Any], client: httpx.AsyncClient | None = None) -> Starlette:
    resource_metadata, proxy_mcp = _make_handlers(config, config, client)
    proxy_colab, handle_colab_monitor_status, handle_colab_monitor_power, handle_gcloud_monitor_status = _make_colab_handler(config, client)

    def protected_api(handler, *, monitor_scope: str | None = None, colab_infer_scope: str | None = None):
        async def guarded(request: Request) -> Response:
            origin = request.headers.get("origin")
            expected = urlsplit(config["public_url"])
            allowed = config.get("allowed_origins", [f"{expected.scheme}://{expected.netloc}"])
            if origin is not None and origin not in allowed:
                return JSONResponse({"error": "invalid_origin"}, status_code=403)
            auth = request.headers.get("authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            http_client = getattr(request.app.state, "client", None) or client
            authorized = await verify_oauth_token(token, config, http_client)
            # The monitor service account is an additional, narrowly scoped grant.
            # It is never consulted by inference or MCP routes.
            grant = config.get("monitor_oauth")
            if not authorized and monitor_scope and isinstance(grant, dict):
                audience = grant.get("public_url")
                subjects = grant.get("allowed_subjects")
                service_client = grant.get("client_id")
                if (isinstance(audience, str) and audience and audience != config["public_url"]
                        and isinstance(subjects, list) and subjects
                        and all(isinstance(subject, str) and subject for subject in subjects)
                        and isinstance(service_client, str) and service_client):
                    monitor_config = dict(config, public_url=audience, allowed_subjects=subjects,
                                          required_scope=monitor_scope, authorized_client_id=service_client)
                    authorized = await verify_oauth_token(token, monitor_config, http_client)
            # The agent-web Colab inference service account is isolated strictly to /colab-v1/*.
            infer_grant = config.get("colab_infer_oauth")
            monitor_aud = grant.get("public_url") if isinstance(grant, dict) else None
            if not authorized and colab_infer_scope and isinstance(infer_grant, dict):
                audience = infer_grant.get("public_url")
                subjects = infer_grant.get("allowed_subjects")
                service_client = infer_grant.get("client_id")
                if (isinstance(audience, str) and audience and audience != config["public_url"]
                        and audience != monitor_aud
                        and isinstance(subjects, list) and subjects
                        and all(isinstance(subject, str) and subject for subject in subjects)
                        and isinstance(service_client, str) and service_client):
                    infer_config = dict(config, public_url=audience, allowed_subjects=subjects,
                                        required_scope=colab_infer_scope, authorized_client_id=service_client)
                    authorized = await verify_oauth_token(token, infer_config, http_client)
            if not authorized:
                return JSONResponse({"error": "invalid_token"}, status_code=401,
                                    headers={"WWW-Authenticate": f'Bearer resource_metadata="{config["metadata_url"]}"'})
            return await handler(request)
        return guarded

    routes = [
        Route("/.well-known/oauth-protected-resource/google-ultra/mcp", resource_metadata, methods=["GET"]),
        Route("/google-ultra/mcp", proxy_mcp, methods=["GET", "POST", "DELETE"]),
        Route("/mcp", proxy_mcp, methods=["GET", "POST", "DELETE"]),
        Route("/colab-v1/{rest:path}", protected_api(proxy_colab, colab_infer_scope="google_ultra_colab_infer"), methods=["GET", "POST"]),
        Route("/colab-monitor/status", protected_api(handle_colab_monitor_status, monitor_scope="google_ultra_monitor_read"), methods=["GET"]),
        Route("/colab-monitor/power", protected_api(handle_colab_monitor_power, monitor_scope="google_ultra_monitor_power"), methods=["POST"]),
        Route("/gcloud-monitor/status", protected_api(handle_gcloud_monitor_status, monitor_scope="google_ultra_monitor_read"), methods=["GET"]),
    ]
    for slug, extra in (config.get("extra_routes") or {}).items():
        ext_meta, ext_proxy = _make_handlers(config, extra, client)
        routes.append(Route(f"/.well-known/oauth-protected-resource/{slug}/mcp", ext_meta, methods=["GET"]))
        routes.append(Route(f"/{slug}/mcp", ext_proxy, methods=["GET", "POST", "DELETE"]))

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        owns_client = client is None
        app.state.client = client or httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0"),
            http2=False,
            follow_redirects=False,
        )
        if owns_client and hasattr(proxy_colab, '_start_gcloud_loop'):
            proxy_colab._start_gcloud_loop(app.state.client)
        if owns_client and hasattr(proxy_colab, '_resume_pending_queue'):
            await proxy_colab._resume_pending_queue(app.state.client)
        try:
            yield
        finally:
            if hasattr(proxy_colab, '_close_launch_task'):
                await proxy_colab._close_launch_task()
            if hasattr(proxy_colab, '_close_gcloud_loop'):
                await proxy_colab._close_gcloud_loop()
            if hasattr(proxy_colab, '_close_usage_refresh'):
                await proxy_colab._close_usage_refresh()
            if owns_client:
                await app.state.client.aclose()

    return Starlette(
        routes=routes,
        lifespan=lifespan,
    )


def main() -> None:
    config_path = Path(sys.argv[1] if len(sys.argv) > 1 else "/etc/google-ultra-gateway/config.json")
    config = load_config(config_path)
    app = create_app(config)
    uvicorn.run(app, host=config.get("host", "127.0.0.1"), port=int(config.get("port", 18770)), log_level="warning")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Google Cloud (gcloud) & Google Colab Pro+ (colab-cli) Official ADC MCP Server."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from colab_official_mcp import OfficialColabMCPClient, TOOL_PREFIX
from notebook_official_mcp import OfficialNotebookMCPClient
from llm_manager import start_colab_llm, status_colab_llm, stop_colab_llm, sync_models_to_drive

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

ADC_FILE = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / ".config/gcloud/application_default_credentials.json"))
DEFAULT_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

BASE_ENV = {
    **os.environ,
    "PATH": os.environ.get("PATH", os.defpath),
    "HOME": str(Path.home()),
    "GOOGLE_APPLICATION_CREDENTIALS": ADC_FILE,
    "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE": ADC_FILE,
    "CLOUDSDK_CORE_DISABLE_PROMPTS": "1",
}

official_notebook = OfficialNotebookMCPClient()
official_colab = OfficialColabMCPClient(
    adc_path=ADC_FILE,
    quota_project=DEFAULT_PROJECT,
)


async def run_cmd(argv: list[str], timeout: float = 300.0, stdin_text: str | None = None) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=BASE_ENV,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(stdin_text.encode("utf-8") if stdin_text is not None else None),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return {"ok": False, "exit_code": -1, "error": f"Command timed out after {timeout}s", "stdout": "", "stderr": ""}
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": stdout_b.decode("utf-8", errors="replace").strip(),
        "stderr": stderr_b.decode("utf-8", errors="replace").strip(),
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "colab_llm_start",
        "title": "Start on-demand GGUF inference",
        "description": "Allocate a Colab GPU, serve the selected model through the local bridge and stop after the idle timeout. Inspect runtime status for actual capacity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["daily", "max", "flash", "muse"], "default": "daily", "description": "Select a profile from the configured model catalog."},
                "idle_timeout_minutes": {"type": "integer", "default": 60, "description": "Auto-shutdown VM after N minutes of no API requests."},
                "ctx_size": {"type": "integer", "minimum": 1024, "description": "Optional context ceiling. Omit for the mode default. Read ctx_size after startup for actual capacity."},
                "skip_gpus": {"type": "array", "items": {"type": "string"}, "description": "Optional GPU types to skip on retry rounds (e.g. ones that hit 412 rate limits)."},
                "round": {"type": "integer", "default": 1, "description": "Optional allocation queue round number for diagnostics."}
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    },
    {
        "name": "colab_llm_status",
        "title": "Check On-Demand Colab LLM & agent-web Bridge Status",
        "description": "Check loading progress, health, idle countdown, and compute-unit balance of the active Colab inference session.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "colab_llm_stop",
        "title": "Stop On-Demand Colab LLM Immediately",
        "description": "Terminate the active gguf-llm Colab GPU VM and stop compute-unit consumption immediately.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "colab_drive_sync",
        "title": "Cache configured model files in Google Drive",
        "description": "Start a CPU runtime to cache the GGUF catalog and llama.cpp binaries in Drive. The runtime stops on completion.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
    },
    {
        "name": "colab_usage",
        "title": "Check Colab Pro+ Compute Units, Subscription & Eligible Specs",
        "description": "Show Google Colab Pro+/Ultra compute-unit balance and hourly burn rate via ADC, enriched with official Colab MCP subscription tier, eligible CPU/GPU/TPU specs, and active runtimes.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "colab_sessions",
        "title": "List Active Colab Runtime Sessions (CLI + Official API)",
        "description": "List all active Google Colab sessions from colab-cli alongside active runtimes (`runtimes/{id}`) from Google's official Colab MCP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Optional colab-cli session name to inspect detailed status.", "default": ""}
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "colab_new",
        "title": "Provision New Colab CPU/GPU/TPU Runtime",
        "description": "Allocate a new Google Colab runtime VM (CPU, T4, L4, G4, A100, H100, or TPU v5e1/v6e1).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Session identifier.", "default": "default"},
                "gpu": {"type": "string", "description": "GPU type: '', 'T4', 'L4', 'G4', 'A100', 'H100'.", "default": ""},
                "tpu": {"type": "string", "description": "TPU type: '', 'v5e1', 'v6e1'.", "default": ""},
                "high_mem": {"type": "boolean", "description": "Request high-RAM machine shape.", "default": False},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    },
    {
        "name": "colab_exec",
        "title": "Execute Python Code on Active Colab Session",
        "description": "Execute Python code on an active Colab runtime session, optionally installing packages first via `uv`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute on the remote Colab kernel."},
                "session_name": {"type": "string", "description": "Target session name.", "default": ""},
                "install_packages": {"type": "array", "items": {"type": "string"}, "default": []},
                "timeout_seconds": {"type": "integer", "default": 300},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    },
    {
        "name": "colab_run_ephemeral",
        "title": "Run Ephemeral Script on Fresh Colab GPU/TPU & Auto-Stop",
        "description": "Provision a fresh Colab VM, run a script, and request automatic teardown (`colab run`). After a timeout or interruption, verify the runtime was released; --keep intentionally retains it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python script source code to execute."},
                "gpu": {"type": "string", "description": "GPU type: '', 'T4', 'L4', 'G4', 'A100', 'H100'.", "default": ""},
                "tpu": {"type": "string", "description": "TPU type: '', 'v5e1', 'v6e1'.", "default": ""},
                "high_mem": {"type": "boolean", "default": False},
                "keep": {"type": "boolean", "default": False},
                "timeout_seconds": {"type": "integer", "default": 540},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    },
    {
        "name": "colab_files",
        "title": "Manage Files & Binary Transfers on Colab VM",
        "description": "List (`ls`), create directories (`mkdir`), upload/download text or binary (`upload`, `download`, `upload_base64`, `download_base64`, `upload_local_file`, `download_local_file` with optional byte `range_start`/`range_end`), delete (`rm`), or mount Google Drive (`drivemount`). Pass `runtime_name` (`runtimes/{id}` from `colab_api_list_runtimes`) to use Google's official proxy-token API (paths are absolute without leading slash, e.g. `content/data.csv`, with automatic parent-dir creation & chunked uploads), or `session_name` for colab-cli.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "ls",
                        "mkdir",
                        "upload",
                        "download",
                        "upload_base64",
                        "download_base64",
                        "upload_local_file",
                        "download_local_file",
                        "rm",
                        "drivemount",
                    ],
                },
                "session_name": {"type": "string", "default": "", "description": "Legacy colab-cli session name."},
                "runtime_name": {"type": "string", "default": "", "description": "Official Colab runtime resource name (`runtimes/{id}`) for direct proxy-token text/binary file operations."},
                "remote_path": {"type": "string", "default": "."},
                "content": {"type": "string", "default": "", "description": "UTF-8 text content for `upload`."},
                "content_base64": {"type": "string", "default": "", "description": "Base64-encoded binary content for `upload_base64`."},
                "local_path": {"type": "string", "default": "", "description": "Host filesystem path for `upload_local_file` or `download_local_file`."},
                "range_start": {"type": "integer", "description": "Optional byte start offset for HTTP Range download (official runtime_name mode)."},
                "range_end": {"type": "integer", "description": "Optional inclusive byte end offset for HTTP Range download (official runtime_name mode)."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
    },
    {
        "name": "colab_stop",
        "title": "Stop & Release Colab Runtime VM",
        "description": "Terminate an active Colab session VM and immediately stop compute-unit consumption.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string", "default": ""}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "gcloud_billing_summary",
        "title": "Inspect GCP Billing Accounts, Projects & Enabled Services",
        "description": "Query Google Cloud billing accounts, linked projects, and active services via official ADC.",
        "inputSchema": {
            "type": "object",
            "properties": {"project": {"type": "string", "default": DEFAULT_PROJECT}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "gcloud_compute_instances",
        "title": "Manage GCE VM Instances (List/Start/Stop/Delete/Describe)",
        "description": "List, describe, start, stop, reset, or delete Google Compute Engine VM instances.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "describe", "start", "stop", "reset", "delete"], "default": "list"},
                "project": {"type": "string", "default": DEFAULT_PROJECT},
                "zone": {"type": "string", "default": ""},
                "name": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
    },
    {
        "name": "gcloud_compute_create_vps",
        "title": "Create Low-Latency GCP VPS Instance",
        "description": "Create a Google Compute Engine VM instance with cost-safe defaults (e.g. asia-east2 Hong Kong or asia-east1 Taiwan, e2-small/e2-micro, pd-standard disk, BBR enabled).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "zone": {"type": "string", "default": "asia-east2-a"},
                "machine_type": {"type": "string", "default": "e2-small"},
                "network_tier": {"type": "string", "enum": ["PREMIUM", "STANDARD"], "default": "PREMIUM"},
                "boot_disk_size_gb": {"type": "integer", "default": 20},
                "boot_disk_type": {"type": "string", "default": "pd-standard"},
                "project": {"type": "string", "default": DEFAULT_PROJECT},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
    },
    {
        "name": "gcloud_cli",
        "title": "Run Official Google Cloud CLI Command",
        "description": "Execute any official `gcloud` command (supply argv without leading `gcloud`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "argv": {"type": "array", "items": {"type": "string"}},
                "project": {"type": "string", "default": ""},
                "timeout_seconds": {"type": "integer", "default": 180},
            },
            "required": ["argv"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
    },
]


async def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "colab_llm_start":
        return await asyncio.shield(start_colab_llm(run_cmd, args))
    if name == "colab_llm_status":
        return await status_colab_llm(run_cmd)
    if name == "colab_llm_stop":
        return await asyncio.shield(stop_colab_llm(run_cmd))
    if name == "colab_drive_sync":
        return await sync_models_to_drive(run_cmd)
    if name == "colab_usage":
        cli_res, official_info = await asyncio.gather(
            run_cmd(["colab", "--auth", "adc", "usage"], timeout=60),
            official_colab.fetch_usage_enrichment(),
        )
        return {**cli_res, **official_info}

    if name == "colab_sessions":
        sname = (args.get("session_name") or "").strip()
        status_cmd = ["colab", "--auth", "adc", "status", "-s", sname] if sname else ["colab", "--auth", "adc", "status"]
        sessions_res, status_res, official_rt = await asyncio.gather(
            run_cmd(["colab", "--auth", "adc", "sessions"], timeout=60),
            run_cmd(status_cmd, timeout=60),
            official_colab.fetch_active_runtimes_redacted(),
        )
        return {"sessions": sessions_res, "status": status_res, "official_runtimes": official_rt}

    if name == "colab_new":
        cmd = ["colab", "--auth", "adc", "new"]
        sname = (args.get("session_name") or "").strip()
        if sname:
            cmd.extend(["-s", sname])
        gpu = (args.get("gpu") or "").strip()
        tpu = (args.get("tpu") or "").strip()
        if gpu:
            cmd.extend(["--gpu", gpu])
        elif tpu:
            cmd.extend(["--tpu", tpu])
        if args.get("high_mem") or gpu.upper() == "A100":
            cmd.append("--high-mem")
        return await run_cmd(cmd, timeout=180)

    if name == "colab_exec":
        sname = (args.get("session_name") or "").strip()
        code_str = str(args.get("code") or "")
        if sname in ("gguf-llm", "") and any(
            pat in code_str
            for pat in ("colab_llm_worker", "llama-server", "llm_config.json", "pkill", "killall")
        ):
            return {
                "ok": False,
                "error": "Protected session: 'gguf-llm' is the active host inference runtime. Do not kill or modify llama-server/colab_llm_worker inside 'gguf-llm'. Use a separate Colab session for experiments.",
            }
        pkgs = [str(p).strip() for p in (args.get("install_packages") or []) if str(p).strip()]
        install_res = None
        if pkgs:
            icmd = ["colab", "--auth", "adc", "install"]
            if sname:
                icmd.extend(["-s", sname])
            icmd.extend(pkgs)
            install_res = await run_cmd(icmd, timeout=240)
        ecmd = ["colab", "--auth", "adc", "exec"]
        if sname:
            ecmd.extend(["-s", sname])
        timeout = float(args.get("timeout_seconds") or 300)
        exec_res = await run_cmd(ecmd, timeout=timeout, stdin_text=str(args.get("code") or ""))
        return {"install": install_res, "execution": exec_res} if install_res else exec_res

    if name == "colab_run_ephemeral":
        code = str(args.get("code") or "")
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            temp_path = tf.name
        try:
            cmd = ["colab", "--auth", "adc", "run"]
            gpu = (args.get("gpu") or "").strip()
            tpu = (args.get("tpu") or "").strip()
            if gpu:
                cmd.extend(["--gpu", gpu])
            elif tpu:
                cmd.extend(["--tpu", tpu])
            if args.get("high_mem"):
                cmd.append("--high-mem")
            if args.get("keep"):
                cmd.append("--keep")
            cmd.append(temp_path)
            timeout = float(args.get("timeout_seconds") or 540)
            return await run_cmd(cmd, timeout=timeout)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    if name == "colab_files":
        action = str(args.get("action") or "ls")
        sname = (args.get("session_name") or "").strip()
        rname = (args.get("runtime_name") or "").strip()
        rpath = str(args.get("remote_path") or ".").strip()
        binary_actions = ("mkdir", "upload_base64", "download_base64", "upload_local_file", "download_local_file")
        if rname or action in binary_actions:
            if not rname:
                return {
                    "ok": False,
                    "error": f"runtime_name (`runtimes/{{id}}` from `colab_api_list_runtimes`) is required for action='{action}'.",
                }
            if action == "drivemount":
                return {
                    "ok": False,
                    "error": "drivemount is a colab-cli action (use session_name) or run `from google.colab import drive; drive.mount('/content/drive')` via `colab_api_execute_code`.",
                }
            return await official_colab.runtime_files_action(
                runtime_name=rname,
                action=action,
                remote_path=rpath,
                content=str(args.get("content") or ""),
                content_base64=str(args.get("content_base64") or ""),
                local_path=str(args.get("local_path") or ""),
                range_start=args.get("range_start"),
                range_end=args.get("range_end"),
            )
        s_args = ["-s", sname] if sname else []
        if action == "ls":
            return await run_cmd(["colab", "--auth", "adc", "ls", *s_args, rpath], timeout=60)
        if action == "rm":
            return await run_cmd(["colab", "--auth", "adc", "rm", *s_args, rpath], timeout=60)
        if action == "drivemount":
            return await run_cmd(["colab", "--auth", "adc", "drivemount", *s_args], timeout=120)
        if action == "upload":
            with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tf:
                tf.write(str(args.get("content") or ""))
                temp_path = tf.name
            try:
                return await run_cmd(["colab", "--auth", "adc", "upload", *s_args, temp_path, rpath], timeout=120)
            finally:
                Path(temp_path).unlink(missing_ok=True)
        if action == "download":
            with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tf:
                temp_path = tf.name
            try:
                res = await run_cmd(["colab", "--auth", "adc", "download", *s_args, rpath, temp_path], timeout=120)
                if res["ok"] and Path(temp_path).is_file():
                    res["content"] = Path(temp_path).read_text(encoding="utf-8", errors="replace")[:200000]
                return res
            finally:
                Path(temp_path).unlink(missing_ok=True)

    if name == "colab_stop":
        cmd = ["colab", "--auth", "adc", "stop"]
        sname = (args.get("session_name") or "").strip()
        if sname:
            cmd.extend(["-s", sname])
        return await run_cmd(cmd, timeout=60)

    if name == "gcloud_billing_summary":
        proj = (args.get("project") or DEFAULT_PROJECT).strip()
        accounts, projects, binfo = await asyncio.gather(
            run_cmd(["gcloud", "billing", "accounts", "list", "--format=json"], timeout=45),
            run_cmd(["gcloud", "projects", "list", "--format=json"], timeout=45),
            run_cmd(["gcloud", "billing", "projects", "describe", proj, "--format=json"], timeout=45),
        )
        return {"billing_accounts": accounts, "projects": projects, "project_billing": binfo}

    if name == "gcloud_compute_instances":
        action = str(args.get("action") or "list")
        proj = (args.get("project") or DEFAULT_PROJECT).strip()
        zone = (args.get("zone") or "").strip()
        inst = (args.get("name") or "").strip()
        if action == "list":
            cmd = ["gcloud", "compute", "instances", "list", f"--project={proj}", "--format=json"]
            return await run_cmd(cmd, timeout=60)
        if not inst or not zone:
            return {"ok": False, "error": "Both 'name' and 'zone' are required for describe/start/stop/reset/delete."}
        cmd = ["gcloud", "compute", "instances", action, inst, f"--zone={zone}", f"--project={proj}", "--quiet", "--format=json"]
        return await run_cmd(cmd, timeout=180)

    if name == "gcloud_compute_create_vps":
        inst = str(args.get("name") or "").strip()
        zone = str(args.get("zone") or "asia-east2-a").strip()
        mtype = str(args.get("machine_type") or "e2-small").strip()
        ntier = str(args.get("network_tier") or "PREMIUM").strip()
        dsize = int(args.get("boot_disk_size_gb") or 20)
        dtype = str(args.get("boot_disk_type") or "pd-standard").strip()
        proj = str(args.get("project") or DEFAULT_PROJECT).strip()
        bbr_startup = "#!/bin/bash\nsysctl -w net.core.default_qdisc=fq\nsysctl -w net.ipv4.tcp_congestion_control=bbr\n"
        cmd = [
            "gcloud", "compute", "instances", "create", inst,
            f"--project={proj}",
            f"--zone={zone}",
            f"--machine-type={mtype}",
            f"--network-tier={ntier}",
            "--no-service-account",
            "--no-scopes",
            "--image-family=ubuntu-2404-lts-amd64",
            "--image-project=ubuntu-os-cloud",
            f"--boot-disk-size={dsize}GB",
            f"--boot-disk-type={dtype}",
            f"--metadata=startup-script={bbr_startup}",
            "--quiet",
            "--format=json",
        ]
        return await run_cmd(cmd, timeout=240)

    if name == "gcloud_cli":
        raw_argv = [str(x) for x in (args.get("argv") or [])]
        if not raw_argv:
            return {"ok": False, "error": "argv cannot be empty"}
        proj = (args.get("project") or "").strip()
        cmd = ["gcloud", *raw_argv]
        if proj and not any(a.startswith("--project") for a in raw_argv):
            cmd.append(f"--project={proj}")
        timeout = float(args.get("timeout_seconds") or 180)
        return await run_cmd(cmd, timeout=timeout)

    raise ValueError(f"Unknown tool: {name}")


async def handle_rpc_message(msg: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or "2025-03-26")
        negotiated = req_ver if req_ver in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "Google-Ultra-MCP", "version": "1.1.0"},
                "instructions": (
                    "Custom MCP server wrapping official Google Cloud (gcloud), Google Colab Pro+/Ultra (google-colab-cli), "
                    "and live auto-synced tools from Google's official hosted Colab MCP (`colaboratory.googleapis.com/mcp`, "
                    "exposed under `colab_api_*` for stateful Jupyter sessions, runtime spec discovery, and structured execution) "
                    "running via Application Default Credentials (ADC)."
                ),
            },
        }, None

    if method in ("notifications/initialized", "notifications/cancelled"):
        return None, None

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}, None

    if method == "tools/list":
        official_tools, notebook_tools = await asyncio.gather(
            official_colab.list_official_tools(),
            official_notebook.list_official_tools(),
        )
        seen = {t["name"] for t in TOOLS}
        merged_tools = [*TOOLS]
        for t in (*official_tools, *notebook_tools):
            if t["name"] not in seen:
                seen.add(t["name"])
                merged_tools.append(t)
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": merged_tools}}, None

    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        try:
            if tname.startswith(TOOL_PREFIX):
                official_result = await official_colab.call_official_tool(tname, targs)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": official_result,
                }, None
            if not official_notebook.has_tool(tname) and tname in {
                "create_notebook", "get_notebook", "list_notebooks", "update_notebook",
                "create_source", "upload_source", "get_source", "list_sources", "read_source_content",
            }:
                await official_notebook.list_official_tools()
            if official_notebook.has_tool(tname):
                nb_result = await official_notebook.call_official_tool(tname, targs)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": nb_result,
                }, None
            out = await dispatch_tool(tname, targs)
            is_err = not bool(out.get("ok", True)) if isinstance(out, dict) and "ok" in out else False
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}],
                    "structuredContent": out if isinstance(out, dict) else {"result": out},
                    "isError": is_err,
                },
            }, None
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }, None

    if msg_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }, None
    return None, None


async def mcp_endpoint(request: Request) -> Response:
    # Reverse proxies must validate public Origins before forwarding. This local
    # transport also rejects unexpected browser Origins when accessed directly.
    origin = request.headers.get("origin")
    allowed_origins = {value for value in os.environ.get("GOOGLE_ULTRA_ALLOWED_ORIGINS", "").split(",") if value}
    if origin is not None and origin not in allowed_origins:
        return JSONResponse({"error": "invalid_origin"}, status_code=403)
    version = request.headers.get("mcp-protocol-version")
    if version is not None and version not in SUPPORTED_VERSIONS:
        return JSONResponse({"error": "unsupported_protocol_version"}, status_code=400)
    if request.method == "DELETE":
        return Response(status_code=405, headers={"Allow": "POST"})
    if request.method == "GET":
        return Response(status_code=405, headers={"Allow": "POST"})

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            status_code=400,
        )

    if isinstance(payload, list):
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "One JSON-RPC message is required per request"}}, status_code=400)

    if isinstance(payload, dict):
        resp, _ = await handle_rpc_message(payload)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(resp)

    return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}, status_code=400)


@contextlib.asynccontextmanager
async def _lifespan(_app: Starlette):
    try:
        yield
    finally:
        await official_colab.aclose()
        await official_notebook.aclose()


app = Starlette(
    routes=[Route("/mcp", mcp_endpoint, methods=["GET", "POST", "DELETE"])],
    lifespan=_lifespan,
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=18930, log_level="warning")

"""On-demand Colab LLM launcher, Google Drive model cache manager, and idle watchdog."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_START_LOCK = asyncio.Lock()
_STOP_EPOCH = 0
_DRIVE_RENEWER_TASK: asyncio.Task | None = None

ALLOC_LOG_PATH = Path(os.environ.get("COLAB_ALLOC_LOG_PATH", "/var/lib/google-ultra-gateway/colab_alloc.jsonl"))
_ALLOC_LOG_FALLBACK = Path("/tmp/colab_alloc.jsonl")
_SECRET_REDACT_RE = re.compile(r"(?i)(bearer\s+[A-Za-z0-9._~+/=-]+|(?:access_token|refresh_token|token|xsrf|secret|password)\s*[=:]\s*[^\s&\"']+)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RICH_BOX_END_RE = re.compile(r"╰[─━]+╯")
_HTTP_STATUS_EXPLICIT_RE = re.compile(r"(?i)(?:http(?:/\d(?:\.\d)?)?\s+|status(?:\s+code)?\s*[=:]?\s*|error\s+)(\d{3})\b")
_HTTP_STATUS_KNOWN_RE = re.compile(r"\b(400|401|403|412|429|500|502|503|504)\b")

from model_catalog import CATALOG, CONTEXT_TARGETS, drive_files, model_id as _exposed_model_for_mode, worker_config

SESSION_NAME = "gguf-llm"
CACHE_SESSION_NAME = "gguf-drive-sync"
ADC_PATH = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / ".config/gcloud/application_default_credentials.json"))
REMOTE_DRIVE_TOKEN_PATH = "/tmp/colab_drive_token.json"
OAUTH_TOKEN_URI = "https://oauth2.googleapis.com/token"
DRIVE_TOKEN_RENEW_INTERVAL_SEC = 35 * 60
DRIVE_TOKEN_RENEW_MAX_ROUNDS = 8
SSH_KEY_PATH = os.environ.get("COLAB_SSH_KEY_PATH", str(Path.home() / ".ssh/id_ed25519_colab_official"))
LLM_WORKER_PATH = str(Path(__file__).with_name("colab_llm_worker.py"))
DRIVE_WORKER_PATH = str(Path(__file__).with_name("colab_drive_worker.py"))
FORWARDER_SCRIPT = str(Path(__file__).with_name("colab_ssh_forwarder.py"))
FORWARDER_PID_FILE = os.environ.get("COLAB_FORWARDER_PID_FILE", "/tmp/colab_ssh_forwarder.pid")
FORWARDER_LOG_FILE = os.environ.get("COLAB_FORWARDER_LOG_FILE", "/tmp/colab_ssh_forwarder.log")
FORWARDER_STATE_FILE = os.environ.get(
    "COLAB_FORWARDER_STATE_FILE",
    "/var/lib/google-ultra-gateway/colab_ssh_forwarder_state.json",
)
LOCAL_FORWARD_PORT = int(os.environ.get("COLAB_LOCAL_PORT", "18088"))


def _mint_short_lived_drive_token(adc_path: str = ADC_PATH, timeout_sec: float = 15.0) -> dict[str, Any]:
    """Exchange host ADC on-host for a short-lived OAuth2 access token only.

    Never sends refresh_token, client_secret, or client_id to remote Colab VMs.
    """
    creds = json.loads(Path(adc_path).read_text(encoding="utf-8"))
    client_id = str(creds.get("client_id") or "").strip()
    client_secret = str(creds.get("client_secret") or "").strip()
    refresh_token = str(creds.get("refresh_token") or "").strip()
    token_uri = str(creds.get("token_uri") or "").strip() or OAUTH_TOKEN_URI
    if not client_id or not refresh_token:
        raise RuntimeError("Host ADC is missing client_id or refresh_token")
    form: dict[str, str] = {
        "grant_type": "refresh_token",
        "client_id": client_id,
        "refresh_token": refresh_token,
    }
    if client_secret:
        form["client_secret"] = client_secret
    req = urllib.request.Request(
        token_uri,
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("Google OAuth token exchange returned no access_token")
    expires_in = max(60.0, float(payload.get("expires_in") or 3600))
    return {
        "access_token": access_token,
        "expires_at": round(time.time() + expires_in, 3),
    }


async def _mint_short_lived_drive_token_async(adc_path: str = ADC_PATH, timeout_sec: float = 15.0) -> dict[str, Any]:
    return await asyncio.to_thread(_mint_short_lived_drive_token, adc_path, timeout_sec)


def _build_remote_token_write_snippet(token_payload: dict[str, Any]) -> str:
    tok_b64 = base64.b64encode(json.dumps(token_payload).encode("utf-8")).decode("ascii")
    return (
        "import base64, os\n"
        f"_p = {REMOTE_DRIVE_TOKEN_PATH!r}\n"
        "_tmp = _p + '.tmp'\n"
        "_fd = os.open(_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        f"os.write(_fd, base64.b64decode('{tok_b64}'))\n"
        "os.close(_fd)\n"
        "os.replace(_tmp, _p)\n"
        "try:\n"
        "    os.unlink(os.path.expanduser('~/.colab_adc.json'))\n"
        "except FileNotFoundError:\n"
        "    pass\n"
    )


def _stop_drive_token_renewer() -> None:
    global _DRIVE_RENEWER_TASK
    task = _DRIVE_RENEWER_TASK
    _DRIVE_RENEWER_TASK = None
    if task is not None and not task.done():
        task.cancel()


def _start_drive_token_renewer(
    run_cmd,
    *,
    interval_sec: float = DRIVE_TOKEN_RENEW_INTERVAL_SEC,
    max_rounds: int = DRIVE_TOKEN_RENEW_MAX_ROUNDS,
) -> asyncio.Task:
    """Keep /tmp/colab_drive_token.json fresh for >60m drive-sync runs without pushing refresh_token."""
    global _DRIVE_RENEWER_TASK
    _stop_drive_token_renewer()

    async def _loop() -> None:
        try:
            for _ in range(max_rounds):
                await asyncio.sleep(interval_sec)
                sess = await run_cmd(["colab", "--auth", "adc", "sessions"], timeout=20)
                out = str((sess or {}).get("stdout") or "")
                if not (sess or {}).get("ok") or CACHE_SESSION_NAME not in out or "No active sessions" in out:
                    return
                try:
                    fresh = await _mint_short_lived_drive_token_async()
                except Exception as exc:
                    print(f"[colab-drive-sync] short-lived token mint failed: {type(exc).__name__}", file=sys.stderr, flush=True)
                    continue
                renew_code = _build_remote_token_write_snippet(fresh) + "print('Drive token renewed.')\n"
                await run_cmd(["colab", "--auth", "adc", "exec", "-s", CACHE_SESSION_NAME], timeout=30, stdin_text=renew_code)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            print(f"[colab-drive-sync] renewer stopped: {type(exc).__name__}", file=sys.stderr, flush=True)

    task = asyncio.create_task(_loop(), name="colab-drive-token-renewer")
    _DRIVE_RENEWER_TASK = task
    return task


def _ensure_official_ssh_key() -> str:
    """Ensure a local ed25519 key exists for official `colab ssh --proxy-mode` (private key stays local)."""
    import subprocess
    key_path = Path(SSH_KEY_PATH)
    if not key_path.exists():
        key_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(key_path.parent, 0o700)
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path), "-C", "colab-cli-official"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    try:
        os.chmod(key_path, 0o600)
    except Exception:
        pass
    return str(key_path)


def _stop_ssh_forwarder() -> None:
    import signal
    pid_path = Path(FORWARDER_PID_FILE)
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pid = 0
            except PermissionError:
                os.kill(pid, signal.SIGTERM)
            if pid > 0:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(pid, 0)
                        time.sleep(0.05)
                    except ProcessLookupError:
                        pid = 0
                        break
                if pid > 0:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
        pid_path.unlink(missing_ok=True)
    try:
        Path(FORWARDER_STATE_FILE).unlink(missing_ok=True)
    except Exception:
        pass


def _start_ssh_forwarder(session_name: str) -> None:
    import subprocess
    import threading
    _stop_ssh_forwarder()
    key_path = _ensure_official_ssh_key()
    env = {**os.environ, "COLAB_FORWARDER_STATE_FILE": FORWARDER_STATE_FILE}
    with open(FORWARDER_LOG_FILE, "a", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [
                sys.executable,
                FORWARDER_SCRIPT,
                session_name,
                "--port",
                str(LOCAL_FORWARD_PORT),
                "--key",
                key_path,
            ],
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    Path(FORWARDER_PID_FILE).write_text(str(proc.pid), encoding="utf-8")
    threading.Thread(
        target=proc.wait,
        daemon=True,
        name=f"reap-colab-forwarder-{proc.pid}",
    ).start()


async def start_colab_llm(run_cmd, args: dict[str, Any]) -> dict[str, Any]:
    async with _START_LOCK:
        return await _start_colab_llm_locked(run_cmd, args)


def _extract_meaningful_error_text(res: dict[str, Any] | None) -> str:
    """Extract the real exception/error tail from CLI output, stripping Rich traceback boxes."""
    err_parts: list[str] = []
    out_parts: list[str] = []
    if isinstance(res, dict):
        for k in ("error", "stderr"):
            v = res.get(k)
            if isinstance(v, str) and v.strip():
                err_parts.append(_ANSI_RE.sub("", v.strip()))
        out_v = res.get("stdout")
        if isinstance(out_v, str) and out_v.strip():
            out_parts.append(_ANSI_RE.sub("", out_v.strip()))
    raw_parts = err_parts if err_parts else out_parts
    if not raw_parts:
        return ""
    raw = "\n".join(raw_parts)

    # Rich (used by typer/colab-cli) wraps tracebacks in ╭──...──╮ ... ╰──...──╯
    # and prints the actual exception line AFTER the closing ╰──...──╯ border.
    matches = list(_RICH_BOX_END_RE.finditer(raw))
    if matches:
        after_box = raw[matches[-1].end():].strip()
        if after_box:
            return after_box

    # Standard Python traceback: take the final non-indented exception line(s).
    if "Traceback (most recent call last):" in raw:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        exc_lines: list[str] = []
        for ln in reversed(lines):
            if ln.startswith("File ") or ln.startswith("Traceback "):
                break
            exc_lines.append(ln)
            if ":" in ln and not ln.startswith("^"):
                break
        if exc_lines:
            return " ".join(reversed(exc_lines))

    return raw


def _sanitize_alloc_snippet(res: dict[str, Any] | None, max_len: int = 240) -> str:
    meaningful = _extract_meaningful_error_text(res)
    combined = re.sub(r"\s+", " ", meaningful).strip()
    if not combined:
        return ""
    combined = _SECRET_REDACT_RE.sub("[REDACTED]", combined)
    if len(combined) > max_len:
        return combined[: max_len - 1] + "…"
    return combined


def _extract_http_status(text: str) -> int | None:
    m = _HTTP_STATUS_EXPLICIT_RE.search(text)
    if m:
        code = int(m.group(1))
        if 400 <= code <= 599:
            return code
    m2 = _HTTP_STATUS_KNOWN_RE.search(text)
    if m2:
        return int(m2.group(1))
    return None


def _classify_single_attempt(res: dict[str, Any] | None) -> tuple[str, int | None, bool, str]:
    """Classify one `colab new` failure into (category, http_status, retryable, snippet)."""
    meaningful = _extract_meaningful_error_text(res)
    snippet = _sanitize_alloc_snippet(res)
    lower = meaningful.lower()
    http_status = _extract_http_status(meaningful)

    if (
        http_status in (401, 403)
        or "unauthorized" in lower
        or "forbidden" in lower
        or "unauthenticated" in lower
        or "credentials" in lower
        or "invalid_grant" in lower
        or "please login" in lower
        or "auth login" in lower
    ):
        return ("auth_error", http_status or (403 if "forbidden" in lower else 401), False, snippet)

    # Check 412 / dynamic usage cooldown BEFORE generic "capacity", because
    # colab-cli translates HTTP 412 into "...temporary usage or capacity limit".
    if (
        http_status in (412, 429)
        or "allocation refused" in lower
        or "precondition failed" in lower
        or "too many requests" in lower
        or "toomanyassignmentserror" in lower
        or "too many active sessions" in lower
        or "temporary usage" in lower
        or "usage limit" in lower
        or "rate limit" in lower
        or "quota exceeded" in lower
    ):
        return ("usage_limit_412", http_status or (429 if "too many requests" in lower else 412), False, snippet)

    if (
        http_status == 400
        or "bad request" in lower
        or "backend rejected accelerator" in lower
        or "may not have quota or entitlement" in lower
    ):
        return ("entitlement_400", http_status or 400, False, snippet)

    if (
        http_status in (502, 503, 504)
        or "service unavailable" in lower
        or "bad gateway" in lower
        or "gateway timeout" in lower
        or "cannot connect to gpu backend" in lower
        or "no backend" in lower
        or "capacity" in lower
        or "resource_exhausted" in lower
    ):
        default_code = 502 if "bad gateway" in lower else (504 if "gateway timeout" in lower else 503)
        return ("capacity_503", http_status or default_code, True, snippet)

    if "timed out" in lower or "timeout" in lower or "readtimeout" in lower or "connecttimeout" in lower:
        return ("timeout", http_status, True, snippet)

    return ("other", http_status, False, snippet)


def _format_attempt_tag(attempt: dict[str, Any]) -> str:
    gpu = str(attempt.get("gpu") or "GPU")
    cat = str(attempt.get("category") or "other")
    status = attempt.get("http_status")
    if cat == "usage_limit_412":
        return f"{gpu}:{status or 412}"
    if cat == "capacity_503":
        return f"{gpu}:{status or 503}"
    if cat == "entitlement_400":
        return f"{gpu}:{status or 400}"
    if cat == "auth_error":
        return f"{gpu}:{status or 401}"
    if cat == "timeout":
        return f"{gpu}:超时"
    return f"{gpu}:{status}" if status else f"{gpu}:失败"


def _log_alloc_event(event: dict[str, Any]) -> None:
    record = {"ts": round(time.time(), 3), **event}
    try:
        summary = (
            f"[colab-alloc] event={record.get('event')} mode={record.get('mode')} "
            f"round={record.get('round', 1)}"
        )
        if record.get("gpu"):
            summary += f" gpu={record.get('gpu')}"
        if record.get("category"):
            summary += f" cat={record.get('category')}"
        if record.get("http_status") is not None:
            summary += f" http={record.get('http_status')}"
        if record.get("elapsed_sec") is not None:
            summary += f" elapsed={record.get('elapsed_sec')}s"
        if record.get("error_code"):
            summary += f" code={record.get('error_code')}"
        if record.get("breakdown"):
            summary += f" breakdown={record.get('breakdown')}"
        if record.get("snippet"):
            summary += f" detail={record.get('snippet')!r}"
        print(summary, file=sys.stderr, flush=True)
    except Exception:
        pass

    line = json.dumps(record, ensure_ascii=False) + "\n"
    for target in (ALLOC_LOG_PATH, _ALLOC_LOG_FALLBACK):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size > 2 * 1024 * 1024:
                backup = target.with_suffix(".jsonl.1")
                target.replace(backup)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line)
            break
        except Exception:
            continue


def _summarize_alloc_attempts(
    attempts: list[dict[str, Any]],
    last_res: dict[str, Any] | None,
    tried_gpus: list[str],
) -> tuple[str, str, bool, list[str], list[str], str]:
    """Summarize all candidate attempts into (error_code, msg, retryable, retryable_gpus, blocked_gpus, breakdown)."""
    if not attempts:
        cat, status, retryable, snippet = _classify_single_attempt(last_res)
        attempts = [{
            "gpu": tried_gpus[-1] if tried_gpus else "GPU",
            "ok": False,
            "category": cat,
            "http_status": status,
            "retryable": retryable,
            "snippet": snippet,
        }]

    breakdown = " / ".join(_format_attempt_tag(a) for a in attempts)
    categories = [str(a.get("category") or "other") for a in attempts]
    retryable_gpus = [str(a["gpu"]) for a in attempts if a.get("retryable")]
    blocked_gpus = [
        str(a["gpu"]) for a in attempts
        if a.get("category") in ("usage_limit_412", "entitlement_400")
    ]

    if any(c == "auth_error" for c in categories):
        return (
            "COLAB_AUTH_ERROR",
            f"Google Colab 认证异常（{breakdown}），请检查 ADC 授权状态。",
            False,
            [],
            blocked_gpus,
            breakdown,
        )

    if all(c == "usage_limit_412" for c in categories):
        return (
            "COLAB_USAGE_LIMIT_412",
            f"Google Colab 触发动态限流冷却 (412)（{breakdown}），已自动停止重试（0 扣费），建议等待 15-30 分钟后再试或切 L4 日常版。",
            False,
            [],
            blocked_gpus,
            breakdown,
        )

    if all(c == "entitlement_400" for c in categories):
        return (
            "COLAB_ENTITLEMENT_400",
            f"Google Colab 账号无对应显卡配额 (400)（{breakdown}），本次 0 扣费。",
            False,
            [],
            blocked_gpus,
            breakdown,
        )

    if any(c == "capacity_503" for c in categories):
        return (
            "COLAB_CAPACITY_503",
            f"Google Colab 当前缺卡 (503)，已依次尝试 {breakdown} 均满载，本次 0 扣费，请稍后重试。",
            bool(retryable_gpus),
            retryable_gpus,
            blocked_gpus,
            breakdown,
        )

    if any(c == "timeout" for c in categories):
        return (
            "COLAB_TIMEOUT",
            f"Google Colab 申请显卡超时未响应（{breakdown}），本次 0 扣费，请稍后重试。",
            bool(retryable_gpus),
            retryable_gpus,
            blocked_gpus,
            breakdown,
        )

    if any(c == "usage_limit_412" for c in categories):
        return (
            "COLAB_USAGE_LIMIT_412",
            f"Google Colab 触发动态限流/拒绝分配 (412)（{breakdown}），已自动停止重试（0 扣费），建议稍后再试或切 L4 日常版。",
            False,
            [],
            blocked_gpus,
            breakdown,
        )

    return (
        "COLAB_ALLOC_FAILED",
        f"Google Colab 启动失败（{breakdown}），请稍后重试或查看服务日志。",
        False,
        [],
        blocked_gpus,
        breakdown,
    )


def _classify_colab_alloc_error(res: dict[str, Any] | None, tried_gpus: list[str]) -> tuple[str, str]:
    """Backward-compatible wrapper summarizing a single colab new failure."""
    cat, status, retryable, snippet = _classify_single_attempt(res)
    attempts = [
        {"gpu": g, "ok": False, "category": cat, "http_status": status, "retryable": retryable, "snippet": snippet}
        for g in (tried_gpus or ["GPU"])
    ]
    code, msg, _, _, _, _ = _summarize_alloc_attempts(attempts, res, tried_gpus)
    return code, msg


def _detect_live_gpu_code(remote_gpu_name: str, sess_out: str, mode: str, fallback_gpu: str) -> str:
    session_line = ""
    for line in str(sess_out or "").splitlines():
        if f"[{SESSION_NAME}]" in line or SESSION_NAME in line:
            session_line = line
            break
    combined = f"{remote_gpu_name} {session_line}".upper()
    if "H100" in combined:
        return "H100"
    if "A100" in combined:
        return "A100_STD" if mode == "max" else "A100"
    if "G4" in combined or "PRO 6000" in combined or "BLACKWELL" in combined:
        return "G4"
    if "L4" in combined:
        return "L4"
    if "T4" in combined:
        return "T4"
    return fallback_gpu


def _matches_preferred_gpu(preferred_gpu: str, detected_gpu: str) -> bool:
    pref = str(preferred_gpu or "").strip().upper()
    if not pref or pref == "AUTO":
        return True
    det = str(detected_gpu or "").strip().upper()
    if pref == "A100":
        return det in ("A100", "A100_STD")
    return det == pref


async def _probe_live_worker_status(run_cmd) -> dict[str, Any] | None:
    probe_code = (
        "import urllib.request\n"
        "try:\n"
        "    r = urllib.request.urlopen('http://127.0.0.1:8000/colab-status', timeout=3)\n"
        "    print(r.read().decode('utf-8'))\n"
        "except Exception:\n"
        "    pass\n"
    )
    res = await run_cmd(["colab", "--auth", "adc", "exec", "-s", SESSION_NAME], timeout=18, stdin_text=probe_code)
    if not isinstance(res, dict) or not res.get("ok"):
        return None
    for line in reversed(str(res.get("stdout") or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict) and parsed.get("ok") is True:
                return parsed
        except Exception:
            continue
    return None


async def _start_colab_llm_locked(run_cmd, args: dict[str, Any]) -> dict[str, Any]:
    my_epoch = _STOP_EPOCH
    mode = str(args.get("mode") or "daily").strip().lower()
    mode = mode.removeprefix("colab-")
    if mode not in ("daily", "max", "flash", "muse"):
        mode = "daily"
    round_num = max(1, int(args.get("round") or 1))
    raw_skip = args.get("skip_gpus") or []
    skip_gpus = {str(g).strip().upper() for g in raw_skip if str(g).strip()}
    preferred_gpu = str(args.get("gpu") or "").strip().upper()
    force_restart = bool(args.get("force_restart"))
    gpu = "L4" if mode == "daily" else ("G4" if mode in ("flash", "muse") else "A100_STD")
    default_idle = 60
    idle_minutes = int(args.get("idle_timeout_minutes") or default_idle)
    default_ctx = CONTEXT_TARGETS[mode]
    ctx_size = int(args.get("ctx_size", default_ctx))
    if not 1024 <= ctx_size <= default_ctx:
        return {"ok": False, "step": "ctx_size", "error": f"Expected 1024..{default_ctx} for {mode}"}
    model_file = CATALOG[mode]["model_file"]

    usage_pre = await run_cmd(["colab", "--auth", "adc", "usage"], timeout=25)
    if "Active assignments: 0" not in str(usage_pre.get("stdout") or ""):
        sess_pre = await run_cmd(["colab", "--auth", "adc", "sessions"], timeout=25)
        sess_out = str(sess_pre.get("stdout") or "")
        if SESSION_NAME in sess_out:
            if not force_restart and _STOP_EPOCH == my_epoch:
                live_info = await _probe_live_worker_status(run_cmd)
                if live_info:
                    remote_mode = str(live_info.get("mode") or "").strip().lower()
                    remote_stage = str(live_info.get("stage") or "").strip().lower()
                    remote_gpu_name = str(live_info.get("gpu_name") or "").strip()
                    detected_gpu = _detect_live_gpu_code(remote_gpu_name, sess_out, mode, gpu)
                    if (
                        remote_mode == mode
                        and remote_stage not in ("error", "stopped", "stopping")
                        and _matches_preferred_gpu(preferred_gpu, detected_gpu)
                        and _STOP_EPOCH == my_epoch
                    ):
                        if args.get("ctx_size") is not None and live_info.get("requested_ctx_size") != ctx_size:
                            return {"ok": False, "step": "ctx_size", "error":
                                    "A model with a different or unknown context ceiling is running. Stop it before changing ctx_size."}
                        _start_ssh_forwarder(SESSION_NAME)
                        _log_alloc_event({
                            "event": "tunnel_reattached",
                            "mode": mode,
                            "round": round_num,
                            "gpu": detected_gpu,
                            "stage": remote_stage,
                        })
                        exposed_model = _exposed_model_for_mode(mode)
                        return {
                            "ok": True,
                            "reattached": True,
                            "ctx_size": live_info.get("ctx_size") if live_info.get("llama_ready") else None,
                            "session_name": SESSION_NAME,
                            "mode": mode,
                            "gpu": detected_gpu,
                            "model_file": str(live_info.get("model") or model_file),
                            "idle_timeout_minutes": idle_minutes,
                            "exposed_models": [exposed_model],
                            "compute_usage": usage_pre.get("stdout"),
                        }
            _stop_ssh_forwarder()
            await run_cmd(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], timeout=45)
        else:
            _stop_ssh_forwarder()
    else:
        _stop_ssh_forwarder()

    async def _check_recoverable_session() -> str | None:
        s_chk = await run_cmd(["colab", "--auth", "adc", "sessions"], timeout=25)
        out = str(s_chk.get("stdout") or "")
        for line in out.splitlines():
            if f"[{SESSION_NAME}]" in line or SESSION_NAME in line:
                for hw in ("G4", "A100", "H100", "L4", "T4"):
                    if hw in line:
                        return hw
                return gpu
        return None

    # Ordered fallback candidates: keep H100 last (highest CU/h) so it only backs up
    # when both G4 and A100 High-RAM pools are unavailable. Use 0 inner 0.5s retries
    # so a full pool moves cleanly to the next tier; polite multi-round polling is
    # orchestrated by gateway.py with 20s spacing and immediate cancellation support.
    if mode in ("flash", "muse"):
        candidates = [
            ("G4", ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=38", "colab", "--auth", "adc", "new", "-s", SESSION_NAME, "--gpu", "G4"], 95),
            ("A100", ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=38", "colab", "--auth", "adc", "new", "-s", SESSION_NAME, "--gpu", "A100", "--high-mem"], 95),
            ("H100", ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=38", "colab", "--auth", "adc", "new", "-s", SESSION_NAME, "--gpu", "H100"], 95),
        ]
    elif mode == "max":
        candidates = [
            ("A100_STD", ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=38", "colab", "--auth", "adc", "new", "-s", SESSION_NAME, "--gpu", "A100"], 95),
        ]
    else:
        # Daily eco mode strictly targets L4 — never fall back to A100_STD.
        candidates = [
            ("L4", ["env", "COLAB_CLI_ASSIGN_RETRIES=0", "COLAB_CLI_REQUEST_TIMEOUT=38", "colab", "--auth", "adc", "new", "-s", SESSION_NAME, "--gpu", "L4"], 95),
        ]

    if preferred_gpu and preferred_gpu != "AUTO":
        if preferred_gpu == "A100":
            pinned = [(g, cmd, to) for (g, cmd, to) in candidates if g.upper() in ("A100", "A100_STD")]
        else:
            pinned = [(g, cmd, to) for (g, cmd, to) in candidates if g.upper() == preferred_gpu]
        if pinned:
            candidates = pinned
    active_candidates = [(g, cmd, to) for (g, cmd, to) in candidates if g.upper() not in skip_gpus]
    if not active_candidates:
        return {
            "ok": False,
            "step": "colab_new",
            "gpu": gpu,
            "tried_gpus": [],
            "attempts": [],
            "error_code": "COLAB_USAGE_LIMIT_412",
            "error": "Google Colab 所有候选显卡均已触发限流或不可用，已自动停止重试（0 扣费）。",
            "retryable": False,
            "retryable_gpus": [],
            "blocked_gpus": sorted(skip_gpus),
            "breakdown": "",
        }

    tried_gpus: list[str] = []
    attempts: list[dict[str, Any]] = []
    new_res: dict[str, Any] = {"ok": False}
    for cand_gpu, cand_cmd, cand_timeout in active_candidates:
        if _STOP_EPOCH != my_epoch:
            _log_alloc_event({"event": "cancelled", "mode": mode, "round": round_num, "gpu": cand_gpu})
            return {
                "ok": False,
                "cancelled": True,
                "step": "colab_new",
                "gpu": cand_gpu,
                "tried_gpus": tried_gpus,
                "attempts": attempts,
                "error_code": "COLAB_CANCELLED",
                "error": "已取消启动 Colab 实例（0 扣费）。",
                "retryable": False,
                "retryable_gpus": [],
                "blocked_gpus": [],
            }
        gpu = cand_gpu
        tried_gpus.append(cand_gpu)
        t0 = time.monotonic()
        new_res = await run_cmd(cand_cmd, timeout=cand_timeout)
        elapsed_sec = round(max(0.0, time.monotonic() - t0), 2)
        if new_res.get("ok"):
            _log_alloc_event({
                "event": "gpu_allocated",
                "mode": mode,
                "round": round_num,
                "gpu": cand_gpu,
                "high_mem": "--high-mem" in cand_cmd,
                "elapsed_sec": elapsed_sec,
            })
            break
        rec_hw = await _check_recoverable_session()
        if rec_hw:
            gpu = rec_hw
            new_res = {"ok": True, "recovered": True, "gpu": gpu}
            _log_alloc_event({
                "event": "gpu_recovered",
                "mode": mode,
                "round": round_num,
                "gpu": gpu,
                "elapsed_sec": elapsed_sec,
            })
            break
        cat, http_status, retryable, snippet = _classify_single_attempt(new_res)
        attempt_rec = {
            "gpu": cand_gpu,
            "high_mem": "--high-mem" in cand_cmd,
            "ok": False,
            "category": cat,
            "http_status": http_status,
            "retryable": retryable,
            "exit_code": new_res.get("exit_code"),
            "elapsed_sec": elapsed_sec,
            "snippet": snippet,
        }
        attempts.append(attempt_rec)
        _log_alloc_event({
            "event": "gpu_attempt_failed",
            "mode": mode,
            "round": round_num,
            **attempt_rec,
        })
        if cat == "auth_error":
            break

    if _STOP_EPOCH != my_epoch:
        if new_res.get("ok"):
            await run_cmd(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], timeout=35)
        _log_alloc_event({"event": "cancelled_post_alloc", "mode": mode, "round": round_num, "gpu": gpu})
        return {
            "ok": False,
            "cancelled": True,
            "step": "colab_new",
            "gpu": gpu,
            "tried_gpus": tried_gpus,
            "attempts": attempts,
            "error_code": "COLAB_CANCELLED",
            "error": "已取消启动 Colab 实例（已释放资源，0 扣费）。",
            "retryable": False,
            "retryable_gpus": [],
            "blocked_gpus": [],
        }

    if not new_res.get("ok"):
        await run_cmd(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], timeout=35)
        err_code, err_msg, retryable, retryable_gpus, blocked_gpus, breakdown = _summarize_alloc_attempts(
            attempts, new_res, tried_gpus
        )
        _log_alloc_event({
            "event": "round_failed",
            "mode": mode,
            "round": round_num,
            "error_code": err_code,
            "retryable": retryable,
            "retryable_gpus": retryable_gpus,
            "blocked_gpus": blocked_gpus,
            "breakdown": breakdown,
        })
        return {
            "ok": False,
            "step": "colab_new",
            "gpu": gpu,
            "tried_gpus": tried_gpus,
            "attempts": attempts,
            "error_code": err_code,
            "error": err_msg,
            "retryable": retryable,
            "retryable_gpus": retryable_gpus,
            "blocked_gpus": blocked_gpus,
            "breakdown": breakdown,
            "detail": new_res,
        }

    cfg_data = worker_config(mode, ctx_size, idle_minutes)
    cfg_b64 = base64.b64encode(json.dumps(cfg_data).encode("utf-8")).decode("ascii")
    try:
        drive_token_payload = await _mint_short_lived_drive_token_async()
    except Exception as exc:
        print(
            f"[colab-alloc] short-lived Drive token mint failed (will fall back to HF download): {type(exc).__name__}",
            file=sys.stderr,
            flush=True,
        )
        drive_token_payload = {}
    worker_b64 = base64.b64encode(Path(LLM_WORKER_PATH).read_bytes()).decode("ascii")

    launch_code = (
        "import base64, os, subprocess, sys\n"
        f"open('/tmp/llm_config.json', 'wb').write(base64.b64decode('{cfg_b64}'))\n"
        + _build_remote_token_write_snippet(drive_token_payload)
        + f"open('/tmp/colab_llm_worker.py', 'wb').write(base64.b64decode('{worker_b64}'))\n"
        + "subprocess.Popen([sys.executable, '/tmp/colab_llm_worker.py'], "
        + "stdout=open('/tmp/runner_outer.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        + "print('Fast single-shot LLM worker started.')\n"
    )
    exec_res: dict[str, Any] = {}
    exec_ok = False
    for attempt in range(2):
        exec_res = await run_cmd(["colab", "--auth", "adc", "exec", "-s", SESSION_NAME], timeout=90, stdin_text=launch_code)
        if exec_res.get("ok") and "LLM worker started" in str(exec_res.get("stdout") or ""):
            exec_ok = True
            break
        await asyncio.sleep(4)

    if not exec_ok:
        _stop_ssh_forwarder()
        await run_cmd(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], timeout=45)
        return {"ok": False, "step": "colab_exec_inject", "gpu": gpu, "detail": exec_res}

    _start_ssh_forwarder(SESSION_NAME)
    exposed_model = _exposed_model_for_mode(mode)
    return {
        "ok": True,
        "session_name": SESSION_NAME,
        "mode": mode,
        "gpu": gpu,
        "model_file": model_file,
        "idle_timeout_minutes": idle_minutes,
        "exposed_models": [exposed_model],
        "launch_output": exec_res.get("stdout"),
        "compute_usage": usage_pre.get("stdout"),
    }


async def status_colab_llm(run_cmd) -> dict[str, Any]:
    usage_res = await run_cmd(["colab", "--auth", "adc", "usage"], timeout=25)
    usage_out = str(usage_res.get("stdout") or "")
    sess_res = await run_cmd(["colab", "--auth", "adc", "sessions"], timeout=20)
    sess_out = str(sess_res.get("stdout") or "")

    sync_status = None
    if CACHE_SESSION_NAME in sess_out:
        sync_chk = (
            "import os\n"
            "if os.path.exists('/tmp/drive_sync.log'):\n"
            "    print(open('/tmp/drive_sync.log').read()[-1500:])\n"
        )
        s_res = await run_cmd(["colab", "--auth", "adc", "exec", "-s", CACHE_SESSION_NAME], timeout=15, stdin_text=sync_chk)
        sync_status = s_res.get("stdout") or s_res.get("stderr")

    if SESSION_NAME not in sess_out:
        return {
            "ok": True,
            "compute_usage": usage_out,
            "llm_runtime": {"state": "stopped", "active_assignments": 0 if "Active assignments: 0" in usage_out else 1},
            "drive_sync": sync_status,
        }
    check_code = (
        "import json, os, urllib.request\n"
        "out = {}\n"
        "if os.path.exists('/tmp/llm_status.json'):\n"
        "    out['status'] = json.load(open('/tmp/llm_status.json'))\n"
        "if os.path.exists('/tmp/llm_boot.log'):\n"
        "    out['boot_log'] = open('/tmp/llm_boot.log').read()[-1500:]\n"
        "try:\n"
        "    r = urllib.request.urlopen('http://127.0.0.1:8000/colab-status', timeout=2)\n"
        "    out['live_proxy'] = json.loads(r.read().decode())\n"
        "except Exception as e:\n"
        "    out['live_proxy_error'] = str(e)\n"
        "try:\n"
        "    r2 = urllib.request.urlopen('http://127.0.0.1:8005/health', timeout=2)\n"
        "    out['llama_health'] = json.loads(r2.read().decode())\n"
        "except Exception as e:\n"
        "    out['llama_health_error'] = str(e)\n"
        "print(json.dumps(out, ensure_ascii=False))\n"
    )
    exec_res = await run_cmd(["colab", "--auth", "adc", "exec", "-s", SESSION_NAME], timeout=20, stdin_text=check_code)
    parsed = {}
    if exec_res.get("ok") and exec_res.get("stdout"):
        try:
            parsed = json.loads(exec_res["stdout"].splitlines()[-1])
        except Exception:
            parsed = {"raw": exec_res["stdout"]}
    return {
        "ok": True,
        "compute_usage": usage_out,
        "llm_runtime": parsed if parsed else {"state": "starting_or_stopping", "detail": exec_res.get("stderr")},
        "drive_sync": sync_status,
    }


async def stop_colab_llm(run_cmd) -> dict[str, Any]:
    global _STOP_EPOCH
    _STOP_EPOCH += 1
    _stop_ssh_forwarder()
    stop_res = await run_cmd(["colab", "--auth", "adc", "stop", "-s", SESSION_NAME], timeout=45)
    usage_res = await run_cmd(["colab", "--auth", "adc", "usage"], timeout=25)
    return {
        "ok": stop_res.get("ok", False),
        "stop_output": stop_res.get("stdout"),
        "compute_usage": usage_res.get("stdout"),
    }


async def sync_models_to_drive(run_cmd) -> dict[str, Any]:
    _stop_drive_token_renewer()
    try:
        drive_token_payload = await _mint_short_lived_drive_token_async()
    except Exception as exc:
        return {
            "ok": False,
            "step": "mint_drive_token",
            "error": f"Failed to mint short-lived Google Drive access token on host: {type(exc).__name__}",
        }
    await run_cmd(["colab", "--auth", "adc", "stop", "-s", CACHE_SESSION_NAME], timeout=45)
    new_res = await run_cmd(["colab", "--auth", "adc", "new", "-s", CACHE_SESSION_NAME], timeout=240)
    if not new_res.get("ok"):
        return {"ok": False, "error": "Failed to start CPU sync session", "detail": new_res}
    manifest = base64.b64encode(json.dumps({
        "files": drive_files(CATALOG), "quota_project": os.getenv("GOOGLE_CLOUD_PROJECT", "")
    }).encode()).decode("ascii")
    dw_b64 = base64.b64encode(Path(DRIVE_WORKER_PATH).read_bytes()).decode("ascii")
    launch_code = (
        "import base64, os, subprocess, sys\n"
        + _build_remote_token_write_snippet(drive_token_payload)
        + f"os.environ['COLAB_CACHE_MANIFEST'] = base64.b64decode('{manifest}').decode()\n"
        + f"open('/tmp/colab_drive_worker.py', 'wb').write(base64.b64decode('{dw_b64}'))\n"
        + "subprocess.Popen([sys.executable, '/tmp/colab_drive_worker.py'], "
        + "stdout=open('/tmp/drive_sync_outer.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
        + "print('Drive background sync worker started on CPU instance.')\n"
    )
    exec_res = await run_cmd(["colab", "--auth", "adc", "exec", "-s", CACHE_SESSION_NAME], timeout=60, stdin_text=launch_code)
    if not exec_res.get("ok"):
        cleanup = await run_cmd(["colab", "--auth", "adc", "stop", "-s", CACHE_SESSION_NAME], timeout=45)
        return {"ok": False, "step": "drive_worker_launch", "session": CACHE_SESSION_NAME,
                "detail": exec_res, "cleanup": cleanup}
    _start_drive_token_renewer(run_cmd)
    return {"ok": True, "state": "starting", "session": CACHE_SESSION_NAME, "detail": exec_res.get("stdout")}

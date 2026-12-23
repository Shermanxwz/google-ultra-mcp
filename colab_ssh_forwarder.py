#!/usr/bin/env python3
"""Host-side official Google Colab CLI SSH local port forwarder & idle/boot reaper.

Replaces the legacy outbound reverse-SSH tunnel and periodic `colab exec`
keepalive loop with Google's official first-party `colab ssh --proxy-mode`
OpenSSH ProxyCommand bridge (`ssh -L 127.0.0.1:<port>:127.0.0.1:8000`).

Safety invariants:
- Never injects SSH private keys into the Colab VM or opens outbound tunnels.
- Never executes `colab exec` keepalive pings against the remote Jupyter kernel.
- Always checks `colab sessions` (read-only) before connecting/reconnecting so
  `colab ssh --proxy-mode` can never accidentally auto-create a new VM after a
  session has stopped or been released.
- Terminates the SSH forwarder process group and releases the Colab VM via
  `colab stop` on idle timeout, unrecoverable error, or boot/recovery timeout.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

_REAL_SLEEP = time.sleep
_SECRET_RE = re.compile(r"(?i)(colab-runtime-proxy-token=[^\s&\"']+|bearer\s+[A-Za-z0-9._~+/=-]+)")

SESSION_NAME = "gguf-llm"
LOCAL_PORT = int(os.environ.get("COLAB_LOCAL_PORT", "18088"))
REMOTE_PORT = int(os.environ.get("COLAB_REMOTE_PORT", "8000"))
SSH_KEY_PATH = os.environ.get("COLAB_SSH_KEY_PATH", str(Path.home() / ".ssh/id_ed25519_colab_official"))
FORWARDER_STATE_FILE = os.environ.get(
    "COLAB_FORWARDER_STATE_FILE",
    "/var/lib/google-ultra-gateway/colab_ssh_forwarder_state.json",
)
ADC_FILE = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / ".config/gcloud/application_default_credentials.json"))

MAX_BOOT_SECONDS = 2100.0  # 35 min max cold-boot grace
MAX_RECOVERY_SECONDS = 900.0  # 15 min max reload grace
POLL_INTERVAL_SECONDS = 20.0
MAX_RECONNECT_FAILURES = 6

ENV = {
    **os.environ,
    "PATH": os.environ.get("PATH", os.defpath),
    "HOME": str(Path.home()),
    "GOOGLE_APPLICATION_CREDENTIALS": ADC_FILE,
    "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE": ADC_FILE,
    "CLOUDSDK_CORE_DISABLE_PROMPTS": "1",
}


def _session_exists(session_name: str = SESSION_NAME) -> bool:
    """Read-only check via official `colab sessions` before any SSH connect."""
    try:
        res = subprocess.run(
            ["colab", "--auth", "adc", "sessions"],
            env=ENV,
            timeout=25,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return False
        out = str(res.stdout or "")
        for line in out.splitlines():
            if f"[{session_name}]" in line or f" {session_name} " in f" {line} ":
                return True
        return session_name in out and "No active sessions" not in out
    except Exception:
        return False


def _stop_session(session_name: str = SESSION_NAME) -> None:
    try:
        subprocess.run(
            ["colab", "--auth", "adc", "stop", "-s", session_name],
            env=ENV,
            timeout=60,
            capture_output=True,
        )
    except Exception:
        pass


def _build_ssh_command(
    session_name: str,
    local_port: int,
    remote_port: int,
    ssh_key_path: str,
) -> list[str]:
    proxy_cmd = shlex.join([
        "colab", "--auth", "adc", "ssh", "--proxy-mode",
        "-s", session_name, "-i", ssh_key_path,
    ])
    return [
        "ssh",
        "-i", ssh_key_path,
        "-o", f"ProxyCommand={proxy_cmd}",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3",
        "-o", "LogLevel=ERROR",
        "-N",
        "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "colab-runtime",
    ]


def _spawn_ssh_forward(
    session_name: str,
    local_port: int,
    remote_port: int,
    ssh_key_path: str,
) -> subprocess.Popen:
    cmd = _build_ssh_command(session_name, local_port, remote_port, ssh_key_path)
    return subprocess.Popen(
        cmd,
        env=ENV,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _log(msg: str) -> None:
    try:
        clean = _SECRET_RE.sub("[REDACTED]", str(msg))
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] [colab-forwarder] {clean}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _write_forwarder_failure(error_code: str, error: str, detail: str = "") -> None:
    if not FORWARDER_STATE_FILE:
        return
    try:
        target = Path(FORWARDER_STATE_FILE)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ok": False,
            "error_code": error_code,
            "error": _SECRET_RE.sub("[REDACTED]", error)[:360],
            "detail": _SECRET_RE.sub("[REDACTED]", detail)[:480],
            "ts": round(time.time(), 3),
        }
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        pass


def _read_stderr_tail(proc: subprocess.Popen | None, max_bytes: int = 2048) -> str:
    stream = getattr(proc, "stderr", None)
    if stream is None:
        return ""
    raw = b""
    try:
        fd = stream.fileno()
        chunks: list[bytes] = []
        total = 0
        while total < max_bytes:
            readable, _, _ = select.select([fd], [], [], 0.05)
            if not readable:
                break
            chunk = os.read(fd, min(1024, max_bytes - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        raw = b"".join(chunks)
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        try:
            read_fn = getattr(stream, "read", None)
            if callable(read_fn):
                val = read_fn(max_bytes)
                if isinstance(val, bytes):
                    raw = val
                elif isinstance(val, str):
                    raw = val.encode("utf-8", errors="replace")
        except Exception:
            raw = b""
    except Exception:
        raw = b""
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace")
    text = _SECRET_RE.sub("[REDACTED]", text)
    return " ".join(text.strip().split())[:400]


def _terminate_proc_group(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    proc.kill()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
    except Exception:
        pass
    try:
        if proc.stderr:
            proc.stderr.close()
    except Exception:
        pass


def _poll_local_status(local_port: int) -> dict[str, Any] | None:
    """Read worker status locally over the official SSH forward (zero kernel exec)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{local_port}/colab-status", timeout=3) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def run_forwarder(
    session_name: str = SESSION_NAME,
    local_port: int = LOCAL_PORT,
    remote_port: int = REMOTE_PORT,
    ssh_key_path: str = SSH_KEY_PATH,
) -> None:
    stop_event = threading.Event()

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    def _sleep_interruptible(seconds: float) -> bool:
        """Sleep up to `seconds`, waking immediately on SIGTERM/SIGINT. Returns True if stopped."""
        if seconds <= 0:
            return stop_event.is_set()
        if time.sleep is not _REAL_SLEEP:
            # Preserve unit tests that mock `forwarder.time.sleep`.
            time.sleep(seconds)
            return stop_event.is_set()
        return stop_event.wait(seconds)

    started_ts = time.monotonic()
    has_been_ready = False
    recovering_since: float | None = None
    reconnect_failures = 0
    ssh_proc: subprocess.Popen | None = None
    _log(f"Started for session={session_name} forward=127.0.0.1:{local_port}->127.0.0.1:{remote_port}")

    try:
        while not stop_event.is_set():
            if ssh_proc is None or ssh_proc.poll() is not None:
                if ssh_proc is not None:
                    rc = ssh_proc.poll()
                    stderr_tail = _read_stderr_tail(ssh_proc)
                    _terminate_proc_group(ssh_proc)
                    ssh_proc = None
                    reconnect_failures += 1
                    _log(
                        f"SSH tunnel exited (rc={rc}, attempt={reconnect_failures}/{MAX_RECONNECT_FAILURES}): "
                        f"{stderr_tail or '(no stderr)'}"
                    )
                    if reconnect_failures > MAX_RECONNECT_FAILURES:
                        reason = stderr_tail or f"ssh exited with code {rc}"
                        _log(
                            f"Exhausted {MAX_RECONNECT_FAILURES} SSH reconnect attempts; "
                            f"releasing session {session_name} to prevent idle CU burn."
                        )
                        _write_forwarder_failure(
                            "COLAB_SSH_TUNNEL_FAILED",
                            f"Colab SSH 隧道建立失败（已自动释放实例止损）：{reason}",
                            reason,
                        )
                        if _session_exists(session_name):
                            _stop_session(session_name)
                        break
                    backoff = min(10.0, 2.0 * reconnect_failures)
                    if _sleep_interruptible(backoff):
                        break
                # Read-only check: NEVER invoke `colab ssh --proxy-mode` if the
                # session no longer exists (otherwise colab ssh auto-creates one).
                if not _session_exists(session_name):
                    _log(f"Session {session_name} no longer exists; stopping forwarder.")
                    break
                ssh_proc = _spawn_ssh_forward(session_name, local_port, remote_port, ssh_key_path)
                _log(f"Spawned official colab ssh forwarder pid={getattr(ssh_proc, 'pid', '?')}")
                # Give OpenSSH + WebSocket ProxyCommand a moment to bind local_port.
                if _sleep_interruptible(2.0):
                    break
                continue

            if _sleep_interruptible(POLL_INTERVAL_SECONDS):
                break

            if ssh_proc.poll() is not None:
                continue

            data = _poll_local_status(local_port)
            now = time.monotonic()
            if data is None:
                # Tunnel is up (or worker HTTP server is still starting); enforce
                # finite deadlines even if status cannot be read.
                if not _session_exists(session_name):
                    _log(f"Session {session_name} disappeared while polling; exiting.")
                    break
                if has_been_ready:
                    if recovering_since is None:
                        recovering_since = now
                    if now - recovering_since > MAX_RECOVERY_SECONDS:
                        _log(f"Recovery timeout ({MAX_RECOVERY_SECONDS:.0f}s) exceeded; releasing {session_name}.")
                        _terminate_proc_group(ssh_proc)
                        ssh_proc = None
                        _stop_session(session_name)
                        break
                elif now - started_ts > MAX_BOOT_SECONDS:
                    _log(f"Cold-boot timeout ({MAX_BOOT_SECONDS:.0f}s) exceeded; releasing {session_name}.")
                    _terminate_proc_group(ssh_proc)
                    ssh_proc = None
                    _stop_session(session_name)
                    break
                continue

            reconnect_failures = 0
            stage = str(data.get("stage") or "")
            ready = bool(data.get("llama_ready", False))
            rem = float(data.get("auto_stop_in_seconds", 3600.0))

            if stage == "stopping":
                _log(f"Remote worker entered stopping stage; exiting forwarder.")
                break

            if not ready:
                if has_been_ready:
                    if recovering_since is None:
                        recovering_since = now
                    expired = now - recovering_since > MAX_RECOVERY_SECONDS
                else:
                    expired = now - started_ts > MAX_BOOT_SECONDS
                if expired or stage == "error":
                    _log(f"Worker unready/error (stage={stage}, expired={expired}); releasing {session_name}.")
                    _terminate_proc_group(ssh_proc)
                    ssh_proc = None
                    _stop_session(session_name)
                    break
                continue

            if not has_been_ready:
                _log(
                    f"Tunnel READY for {session_name} "
                    f"(gpu={data.get('gpu_name')}, mode={data.get('mode')}, model={data.get('model')})"
                )
            has_been_ready = True
            recovering_since = None
            if rem <= 0:
                _log(f"Idle timeout reached (rem={rem:.1f}s); releasing {session_name}.")
                _terminate_proc_group(ssh_proc)
                ssh_proc = None
                _stop_session(session_name)
                break
    finally:
        _terminate_proc_group(ssh_proc)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Official Colab CLI SSH local port forwarder")
    parser.add_argument("session_name", nargs="?", default=SESSION_NAME)
    parser.add_argument("--port", type=int, default=LOCAL_PORT)
    parser.add_argument("--remote-port", type=int, default=REMOTE_PORT)
    parser.add_argument("--key", default=SSH_KEY_PATH)
    args = parser.parse_args(argv)
    run_forwarder(
        session_name=args.session_name,
        local_port=args.port,
        remote_port=args.remote_port,
        ssh_key_path=args.key,
    )


if __name__ == "__main__":
    main()

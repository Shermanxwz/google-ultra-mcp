"""Colab worker for the configured GGUF catalog."""
import concurrent.futures
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request

DRIVE_TOKEN_FILE = "/tmp/colab_drive_token.json"

MANIFEST = json.loads(os.environ.get("COLAB_CACHE_MANIFEST", "{}"))
QUOTA_PROJECT = MANIFEST.get("quota_project", "")
FILES = [
    ('llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz', 'https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz', 200000000),
    ('cudart-llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz', 'https://github.com/ggml-org/llama.cpp/releases/download/b13638/cudart-llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz', 500000000),
    ('app-b13019-mix-d3b4684-linux-x64-cuda13-newer.tar.gz', 'https://github.com/unslothai/llama.cpp/releases/download/b13019-mix-d3b4684/app-b13019-mix-d3b4684-linux-x64-cuda13-newer.tar.gz', 280000000),
    ('app-b13019-mix-d3b4684-linux-x64-cuda12-portable.tar.gz', 'https://github.com/unslothai/llama.cpp/releases/download/b13019-mix-d3b4684/app-b13019-mix-d3b4684-linux-x64-cuda12-portable.tar.gz', 400000000),
] + MANIFEST.get("files", [])


def log(msg: str) -> None:
    line = "[" + time.strftime("%H:%M:%S") + "] " + msg + "\n"
    with open("/tmp/drive_sync.log", "a", encoding="utf-8") as f:
        f.write(line)


def get_token() -> str:
    with open(DRIVE_TOKEN_FILE, encoding="utf-8") as f:
        data = json.load(f)
    token = str(data.get("access_token") or "").strip()
    expires_at = float(data.get("expires_at") or 0)
    if not token:
        raise RuntimeError(f"Missing access_token in {DRIVE_TOKEN_FILE}")
    if expires_at and time.time() >= expires_at - 30:
        raise RuntimeError(f"Short-lived Drive access_token in {DRIVE_TOKEN_FILE} has expired")
    return token


def clear_token() -> None:
    for p in (DRIVE_TOKEN_FILE, DRIVE_TOKEN_FILE + ".tmp", os.path.expanduser('~/.colab_adc.json')):
        try:
            if os.path.exists(p):
                os.unlink(p)
        except Exception:
            pass


def exists_in_drive(token: str, fname: str, min_bytes: int) -> str | None:
    q = urllib.parse.quote(f"name = '{fname}' and trashed = false")
    req = urllib.request.Request(
        f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name,size)",
        headers={
            "Authorization": f"Bearer {token}",
            **({"x-goog-user-project": QUOTA_PROJECT} if QUOTA_PROJECT else {}),
        },
    )
    data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
    for item in data.get("files", []):
        if int(item.get("size", 0)) >= min_bytes:
            return item["id"]
    return None


def upload_session(fname: str, size: int) -> str:
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        data=json.dumps({"name": fname}).encode(),
        headers={
            "Authorization": f"Bearer {get_token()}",
            **({"x-goog-user-project": QUOTA_PROJECT} if QUOTA_PROJECT else {}),
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(size),
        }, method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.headers["Location"]


def cache_large(fname: str, url: str, minimum: int) -> int:
    # Keep large GGUFs off the CPU VM disk. Bound read-ahead to four chunks.
    import requests
    chunk = 128 * 1024**2
    with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=35) as probe:
        probe.raise_for_status()
        size = int(probe.headers["Content-Range"].split("/")[-1])
    if size < minimum:
        raise ValueError("Upstream file is smaller than expected")
    dest = upload_session(fname, size)

    def fetch(start):
        end = min(start + chunk, size) - 1
        for attempt in range(4):
            try:
                with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=90) as r:
                    r.raise_for_status()
                    if (r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                            or len(r.content) != end - start + 1):
                        raise ValueError("Incomplete upstream range")
                    return r.content
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with concurrent.futures.ThreadPoolExecutor(4) as pool, requests.Session() as drive:
        pending = {}
        for start in range(0, size, chunk):
            for offset in range(start, min(size, start + 4 * chunk), chunk):
                if offset not in pending:
                    pending[offset] = pool.submit(fetch, offset)
            block = pending.pop(start).result()
            end = start + len(block) - 1
            pos = start
            for attempt in range(5):
                try:
                    res = drive.put(dest, data=block[pos - start:], timeout=150, allow_redirects=False,
                                    headers={"Content-Range": f"bytes {pos}-{end}/{size}"})
                    if res.status_code >= 500:
                        res.raise_for_status()
                except requests.RequestException:
                    time.sleep(2 ** attempt)
                    res = drive.put(dest, data=b"", headers={"Content-Range": f"bytes */{size}"},
                                    timeout=35, allow_redirects=False)
                if res.status_code in (200, 201) and end + 1 == size:
                    return size
                if res.status_code != 308:
                    raise RuntimeError(f"Drive returned HTTP {res.status_code}")
                received = res.headers.get("Range", "")
                pos = int(received.removeprefix("bytes=0-")) + 1 if received else 0
                if pos == end + 1:
                    break
                if not start <= pos <= end:
                    raise RuntimeError("Drive range mismatch")
            else:
                raise RuntimeError("Upload retry limit exceeded")
            if start % (32 * chunk) == 0:
                log(f"{fname} {(end + 1) / size:.0%} cached")
    raise RuntimeError("No final upload receipt")


def main() -> None:
    log("Starting Drive cache verification")
    os.makedirs("/content/sync", exist_ok=True)
    failed = []
    try:
        for idx, (fname, url, min_bytes) in enumerate(FILES, 1):
            local_p = f"/content/sync/{fname}"
            try:
                if exists_in_drive(get_token(), fname, min_bytes):
                    log(f"[{idx}/{len(FILES)}] SKIP {fname}")
                    continue
                log(f"[{idx}/{len(FILES)}] Caching {fname}")
                if min_bytes >= 10_000_000_000:
                    sz = cache_large(fname, url, min_bytes)
                else:
                    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", local_p, url], check=True)
                    sz = os.path.getsize(local_p)
                    if sz < min_bytes:
                        raise ValueError("Incomplete download")
                    subprocess.run(["curl", "-fsS", "--retry", "3", "--upload-file", local_p,
                                    upload_session(fname, sz)], check=True, stdout=subprocess.DEVNULL)
                if not exists_in_drive(get_token(), fname, sz):
                    raise RuntimeError("Drive size check failed")
                log(f"Verified {fname} ({sz} bytes)")
            except Exception as exc:
                failed.append(fname)
                status = getattr(getattr(exc, "response", None), "status_code", None)
                log(f"ERROR on {fname} ({type(exc).__name__}, HTTP {status or getattr(exc, 'code', '-')})")
            finally:
                if os.path.isfile(local_p):
                    os.remove(local_p)
    finally:
        clear_token()
    log("Missing files: " + ", ".join(failed) if failed else "All Drive cache files verified.")
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass


if __name__ == "__main__":
    main()

"""Colab worker for the configured GGUF catalog."""
import concurrent.futures
import glob
import hashlib
import tempfile
import json
import os
import shutil
import signal
import select
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
STATUS_FILE = '/tmp/llm_status.json'
LOG_FILE = '/tmp/llm_boot.log'
CFG_FILE = '/tmp/llm_config.json'
cfg = json.load(open(CFG_FILE, encoding='utf-8')) if os.path.exists(CFG_FILE) else {}
MODE = cfg.get('mode', 'daily')
IDLE_SECONDS = int(cfg.get('idle_minutes', 60)) * 60
CTX_SIZE = int(cfg.get('ctx_size', 32768))
ACTIVE_CTX_SIZE = None
ACTIVE_BACKEND = 'llama'
ACTIVE_VISION_CPU = False
ACTIVE_MTP_MODE = 'disabled'
ACTIVE_KV_CACHE = 'k=f16,v=f16' if MODE in ('flash', 'muse') else 'k=q8_0,v=q8_0'
CURRENT_STAGE = 'starting'
CURRENT_MESSAGE = 'Initializing Colab GPU runtime...'
LLAMA_READY = False
BACKEND_URL = 'http://127.0.0.1:8005'
GPU_NAME = 'G4' if MODE in ('flash', 'muse') else 'A100' if MODE == 'max' else 'L4'
GPU_VRAM_MB = 98304 if MODE in ('flash', 'muse') else 40960 if MODE == 'max' else 23034
DRIVER_MAJOR = 580
COMPUTE_CAP = '12.0' if MODE in ('flash', 'muse') else '8.0'

def detect_gpu_info() -> tuple[str, int, int, str]:
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap', '--format=csv,noheader,nounits'], text=True, timeout=5).strip()
        if out:
            first = out.splitlines()[0]
            parts = [p.strip() for p in first.split(',')]
            raw_name = parts[0] if parts else GPU_NAME
            vram = int(float(parts[1])) if len(parts) > 1 else GPU_VRAM_MB
            drv_str = parts[2] if len(parts) > 2 else '580.0'
            drv_major = int(drv_str.split('.')[0]) if drv_str and drv_str.split('.')[0].isdigit() else 580
            cc_str = parts[3] if len(parts) > 3 else '12.0' if '6000' in raw_name or 'Blackwell' in raw_name else '8.0'
            vram_gb = round(vram / 1024)
            short = 'A100' if 'A100' in raw_name else 'G4' if '6000' in raw_name or 'Blackwell' in raw_name or 'G4' in raw_name else 'L4' if 'L4' in raw_name else 'H100' if 'H100' in raw_name else raw_name.replace('NVIDIA ', '')
            return (f'{short} {vram_gb}GB', vram, drv_major, cc_str)
    except Exception:
        pass
    if MODE in ('flash', 'muse'):
        return ('G4 96GB', 98304, 580, '12.0')
    return ('A100 40GB' if MODE == 'max' else 'L4 24GB', 40960 if MODE == 'max' else 23034, 580, '8.0')

def get_avail_ram_gib() -> float:
    try:
        for line in open('/proc/meminfo', encoding='utf-8'):
            if line.startswith('MemAvailable:'):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 160.0
MTP_FILE = cfg.get('mtp_file', '')
LORA_FILE = cfg.get('lora_file', '')
LORA_SCALE = float(cfg.get('lora_scale', 1.0))
LLAMA_CUDA13_ARCHIVE = 'app-b13019-mix-d3b4684-linux-x64-cuda13-newer.tar.gz'
LLAMA_CUDA13_URL = 'https://github.com/unslothai/llama.cpp/releases/download/b13019-mix-d3b4684/app-b13019-mix-d3b4684-linux-x64-cuda13-newer.tar.gz'
LLAMA_CUDA12_ARCHIVE = 'app-b13019-mix-d3b4684-linux-x64-cuda12-portable.tar.gz'
LLAMA_CUDA12_URL = 'https://github.com/unslothai/llama.cpp/releases/download/b13019-mix-d3b4684/app-b13019-mix-d3b4684-linux-x64-cuda12-portable.tar.gz'
LLAMA_MUSE_BIN_ARCHIVE = 'llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz'
LLAMA_MUSE_BIN_URL = 'https://github.com/ggml-org/llama.cpp/releases/download/b13638/llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz'
LLAMA_MUSE_CUDART_ARCHIVE = 'cudart-llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz'
LLAMA_MUSE_CUDART_URL = 'https://github.com/ggml-org/llama.cpp/releases/download/b13638/cudart-llama-b13638-bin-ubuntu-cuda-12.8-x64.tar.gz'
LLAMA_PORTABLE_ARCHIVE = 'app-b13019-mix-d3b4684-linux-x64-cuda12-portable.tar.gz'
FASTMTP_ARCHIVE_NAME = 'llama-fastmtp-cuda.tar.gz'
MODEL_FILE = cfg.get('model_file', '')
MMPROJ_FILE = cfg.get('mmproj_file', '')
HF_REPO = cfg.get('hf_repo', '')
MODEL_ALIAS = cfg.get('model_alias', 'colab-' + MODE)
QUOTA_PROJECT = cfg.get('quota_project', '')
LLAMA_URL = LLAMA_CUDA12_URL
USE_NO_MMAP = True
USE_SHM_SHARD3 = False
last_active = time.time()
_LOG_LOCK = threading.Lock()

BOOT_STARTED_AT = time.time()
RECOVERY_STARTED_AT = 0.0
RECOVERY_ATTEMPTS = []
RECOVERY_EXHAUSTED = False

def log(msg: str, stage: str='starting') -> None:
    global CURRENT_STAGE, CURRENT_MESSAGE, last_active
    with _LOG_LOCK:
        if RECOVERY_STARTED_AT and stage == 'loading_vram':
            stage = 'recovering'
        CURRENT_STAGE = stage
        CURRENT_MESSAGE = msg
        if not LLAMA_READY:
            last_active = time.time()
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        line = '[' + ts + '] [' + stage + '] ' + msg + '\n'
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line)
        with open(STATUS_FILE, 'w', encoding='utf-8') as f:
            json.dump({'stage': stage, 'message': msg, 'llama_ready': LLAMA_READY, 'backend': ACTIVE_BACKEND, 'gpu_name': GPU_NAME, 'vram_mb': GPU_VRAM_MB, 'mode': MODE, 'ctx_size': ACTIVE_CTX_SIZE if LLAMA_READY else None, 'requested_ctx_size': CTX_SIZE, 'vision_cpu': ACTIVE_VISION_CPU, 'mtp': ACTIVE_MTP_MODE, 'kv_cache': ACTIVE_KV_CACHE, 'model_file': MODEL_FILE, 'updated_at': time.time(), 'last_active': last_active, 'boot_started_at': BOOT_STARTED_AT, 'recovery_started_at': RECOVERY_STARTED_AT, 'idle_timeout_seconds': IDLE_SECONDS}, f)

def stop_runtime_cleanly() -> None:
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass
    os._exit(0)

DRIVE_TOKEN_FILE = '/tmp/colab_drive_token.json'

def get_drive_token() -> str | None:
    try:
        if not os.path.exists(DRIVE_TOKEN_FILE):
            return None
        data = json.load(open(DRIVE_TOKEN_FILE, encoding='utf-8'))
        token = str(data.get('access_token') or '').strip()
        expires_at = float(data.get('expires_at') or 0)
        if not token:
            return None
        if expires_at and time.time() >= expires_at - 30:
            return None
        return token
    except Exception as exc:
        log(f'Drive token note: {exc}', 'init')
        return None

def clear_drive_token() -> None:
    for p in (DRIVE_TOKEN_FILE, DRIVE_TOKEN_FILE + '.tmp', os.path.expanduser('~/.colab_adc.json')):
        try:
            if os.path.exists(p):
                os.unlink(p)
        except Exception:
            pass

def find_in_drive_meta(token: str | None, filename: str, min_size: int=5000000) -> tuple[str | None, int, str | None]:
    if not token:
        return (None, 0, None)
    try:
        q = urllib.parse.quote(f"name = '{filename}' and trashed = false")
        req = urllib.request.Request(f'https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name,size,sha256Checksum)', headers={'Authorization': f'Bearer {token}', **({"x-goog-user-project": QUOTA_PROJECT} if QUOTA_PROJECT else {})})
        data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
        for item in data.get('files', []):
            sz = int(item.get('size', 0))
            if sz >= min_size:
                sha = item.get('sha256Checksum')
                return (item['id'], sz, sha.strip().lower() if isinstance(sha, str) and sha.strip() else None)
    except Exception as exc:
        log(f'Drive lookup note ({filename}): {exc}', 'download')
    return (None, 0, None)

def find_in_drive(token: str | None, filename: str, min_size: int=5000000) -> tuple[str | None, int]:
    fid, sz, _ = find_in_drive_meta(token, filename, min_size=min_size)
    return (fid, sz)

def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    written_total = 0
    while written_total < len(view):
        n = os.pwrite(fd, view[written_total:], offset + written_total)
        if n <= 0:
            raise OSError('Short pwrite while staging download')
        written_total += n

def _verify_chunk_bounds_and_digests(path: str, actual_size: int, chunks: list) -> bool:
    pos = 0
    parsed: list[tuple[int, int, str]] = []
    for entry in chunks:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return False
        start, end, digest = entry
        if (type(start) is not int or type(end) is not int or not isinstance(digest, str)
                or len(digest) != 64 or start != pos or end < start or end >= actual_size):
            return False
        parsed.append((start, end, digest.lower()))
        pos = end + 1
    if pos != actual_size:
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        def _check_one(item: tuple[int, int, str]) -> bool:
            start, end, expected_hex = item
            h = hashlib.sha256()
            rem = end - start + 1
            off = start
            while rem > 0:
                buf = os.pread(fd, min(4 * 1024 * 1024, rem), off)
                if not buf:
                    return False
                h.update(buf)
                off += len(buf)
                rem -= len(buf)
            return h.hexdigest() == expected_hex

        if len(parsed) == 1:
            return _check_one(parsed[0])
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(parsed))) as pool:
            return all(pool.map(_check_one, parsed))
    finally:
        os.close(fd)

def _verified_cache_file(path: str, min_size: int) -> bool:
    try:
        with open(path + '.complete.json', encoding='utf-8') as stream:
            receipt = json.load(stream)
        actual_size = os.path.getsize(path)
        if actual_size < min_size or actual_size != receipt['size']:
            return False
        chunks = receipt.get('chunks')
        if isinstance(chunks, list) and chunks:
            return _verify_chunk_bounds_and_digests(path, actual_size, chunks)
        return _file_sha256(path) == receipt['sha256']
    except (OSError, ValueError, KeyError, TypeError):
        return False

def parallel_range_download(url: str, dest: str, headers: dict[str, str], total_size: int=0, workers: int=24, expected_sha256: str | None=None) -> None:
    # Never publish a preallocated or partial file as a usable model/archive.
    # Hash every byte in-flight in CPU cache so multi-GiB shards never suffer redundant full-disk re-reads.
    if total_size <= 0:
        req = urllib.request.Request(url, headers=headers, method='HEAD')
        with urllib.request.urlopen(req, timeout=20) as response:
            total_size = int(response.headers.get('Content-Length', 0))
    fd, partial = tempfile.mkstemp(prefix=os.path.basename(dest) + '.', suffix='.part', dir=os.path.dirname(dest) or '.')
    os.close(fd)
    receipt_path = partial + '.complete.json'
    norm_expected = expected_sha256.strip().lower() if isinstance(expected_sha256, str) and expected_sha256.strip() else None
    try:
        receipt_obj: dict[str, object]
        if total_size <= 0:
            req = urllib.request.Request(url, headers=headers)
            digest = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=600) as response, open(partial, 'wb') as stream:
                while True:
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            size = os.path.getsize(partial)
            if not size:
                raise ValueError('Downloaded size does not match expected size')
            hex_digest = digest.hexdigest()
            if norm_expected and hex_digest != norm_expected:
                raise ValueError('Downloaded stream SHA-256 mismatch against upstream metadata')
            receipt_obj = {'size': size, 'sha256': hex_digest}
        else:
            out_fd = os.open(partial, os.O_RDWR)
            try:
                os.ftruncate(out_fd, total_size)
                chunk_size = max(16 * 1024 * 1024, (total_size + workers - 1) // workers)
                ranges = [(start, min(start + chunk_size - 1, total_size - 1)) for start in range(0, total_size, chunk_size)]

                def fetch_part(bounds: tuple[int, int]) -> list[ object ]:
                    start, end = bounds
                    request_headers = dict(headers, Range=f'bytes={start}-{end}')
                    expected = end - start + 1
                    for attempt in range(4):
                        try:
                            request = urllib.request.Request(url, headers=request_headers)
                            with urllib.request.urlopen(request, timeout=180) as response:
                                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{total_size}':
                                    raise ValueError('Server did not honor the requested byte range')
                                part_hash = hashlib.sha256()
                                offset = start
                                remaining = expected
                                while remaining:
                                    chunk = response.read(min(4 * 1024 * 1024, remaining))
                                    if not chunk:
                                        raise ValueError('Incomplete byte range')
                                    part_hash.update(chunk)
                                    _pwrite_all(out_fd, chunk, offset)
                                    offset += len(chunk)
                                    remaining -= len(chunk)
                                if response.read(1):
                                    raise ValueError('Byte range longer than requested')
                            return [start, end, part_hash.hexdigest()]
                        except Exception:
                            if attempt == 3:
                                raise
                            time.sleep(1.5)
                    raise RuntimeError('Unreachable retry state')

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as executor:
                    chunk_receipts = list(executor.map(fetch_part, ranges))
                os.fsync(out_fd)
            finally:
                os.close(out_fd)
            size = os.path.getsize(partial)
            if not size or size != total_size:
                raise ValueError('Downloaded size does not match expected size')
            if len(chunk_receipts) == 1 and norm_expected and chunk_receipts[0][2] != norm_expected:
                raise ValueError('Downloaded range SHA-256 mismatch against upstream metadata')
            receipt_obj = {'size': size, 'chunks': chunk_receipts}
            if len(chunk_receipts) == 1:
                receipt_obj['sha256'] = chunk_receipts[0][2]
            if norm_expected:
                receipt_obj['drive_sha256'] = norm_expected
        with open(receipt_path, 'w', encoding='utf-8') as stream:
            json.dump(receipt_obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(partial, dest)
        os.replace(receipt_path, dest + '.complete.json')
    finally:
        for temporary in (partial, receipt_path):
            if os.path.exists(temporary):
                os.remove(temporary)

def _has_fresh_receipt(path: str, min_size: int) -> bool:
    try:
        return (os.path.getsize(path) >= min_size
                and os.path.exists(path + '.complete.json'))
    except OSError:
        return False

def ensure_file(filename: str, token: str | None, dest_dir: str='/content/models', *, hf_subpath: str='', explicit_url: str='', min_size: int=5000000, workers_drive: int=24) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    target = os.path.join(dest_dir, filename)
    if _verified_cache_file(target, min_size):
        return target
    tok = get_drive_token() or token
    file_id, sz, drive_sha = find_in_drive_meta(tok, filename, min_size=min_size)
    if file_id and tok:
        log(f'Streaming {filename} ({sz / 1024 ** 3:.2f} GiB) from Google Drive...', 'downloading_from_drive')
        url = f'https://www.googleapis.com/drive/v3/files/{file_id}?alt=media'
        headers = {'Authorization': f'Bearer {tok}', **({"x-goog-user-project": QUOTA_PROJECT} if QUOTA_PROJECT else {})}
        try:
            parallel_range_download(url, target, headers, total_size=sz, workers=workers_drive, expected_sha256=drive_sha)
            if _has_fresh_receipt(target, min_size):
                log(f'Loaded {filename} from Google Drive!', 'download')
                return target
        except Exception as exc:
            log(f'Drive parallel download fallback ({exc})', 'download')
    rel_path = f'{hf_subpath}/{filename}' if hf_subpath else filename
    hf_url = explicit_url or f'https://huggingface.co/{HF_REPO}/resolve/main/{rel_path}'
    log(f'Fetching {filename} from upstream...', 'downloading_model')
    parallel_range_download(hf_url, target, {}, total_size=0, workers=16)
    if not _has_fresh_receipt(target, min_size):
        raise ValueError(f'Downloaded file is incomplete or below the expected minimum size: {filename}')
    return target

def ensure_llama(token: str | None=None) -> tuple[str, list[str], bool]:
    if MODE in ('muse', 'max'):
        base_dir = '/content/llama-ggml-b13638'
        os.makedirs(base_dir, exist_ok=True)
        server_bin = None
        for root, _, files in os.walk(base_dir):
            if 'llama-server' in files:
                cand = os.path.join(root, 'llama-server')
                if os.access(cand, os.X_OK):
                    server_bin = cand
                    break
        if not server_bin:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as dl_pool:
                fut_bin = dl_pool.submit(
                    ensure_file, LLAMA_MUSE_BIN_ARCHIVE, token,
                    dest_dir=base_dir, explicit_url=LLAMA_MUSE_BIN_URL,
                    min_size=150_000_000, workers_drive=16,
                )
                fut_rt = dl_pool.submit(
                    ensure_file, LLAMA_MUSE_CUDART_ARCHIVE, token,
                    dest_dir=base_dir, explicit_url=LLAMA_MUSE_CUDART_URL,
                    min_size=400_000_000, workers_drive=16,
                )
                bin_tar = fut_bin.result()
                rt_tar = fut_rt.result()
            for tar_path in (bin_tar, rt_tar):
                subprocess.run(['tar', '-xzf', tar_path, '-C', base_dir], check=True)
                for suffix in ('', '.complete.json'):
                    if os.path.exists(tar_path + suffix):
                        os.remove(tar_path + suffix)
            for root, _, files in os.walk(base_dir):
                if 'llama-server' in files:
                    server_bin = os.path.join(root, 'llama-server')
                    os.chmod(server_bin, 0o755)
                    break
        lib_dirs = []
        for root, _, files in os.walk(base_dir):
            if any(('.so' in fn for fn in files)):
                lib_dirs.append(root)
        lib_dirs.extend(sorted(glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib')))
        if not server_bin:
            raise RuntimeError('llama-server binary not found in ggml-org b13638 archive')
        return (server_bin, lib_dirs, False)
    if MODE in ('flash', 'daily'):
        base_dir = '/content/llama-unsloth'
        os.makedirs(base_dir, exist_ok=True)
        use_cuda13 = DRIVER_MAJOR >= 580 and COMPUTE_CAP not in ('8.0', '8.6', '7.5', '7.0')
        arch_name = LLAMA_CUDA13_ARCHIVE if use_cuda13 else LLAMA_CUDA12_ARCHIVE
        arch_url = LLAMA_CUDA13_URL if use_cuda13 else LLAMA_CUDA12_URL
        server_bin = None
        for root, _, files in os.walk(base_dir):
            if 'llama-server' in files:
                cand = os.path.join(root, 'llama-server')
                if os.access(cand, os.X_OK):
                    server_bin = cand
                    break
        if not server_bin:
            tar_path = ensure_file(arch_name, token, dest_dir=base_dir, explicit_url=arch_url, min_size=50000000, workers_drive=16)
            subprocess.run(['tar', '-xzf', tar_path, '-C', base_dir], check=True)
            for suffix in ('', '.complete.json'):
                if os.path.exists(tar_path + suffix):
                    os.remove(tar_path + suffix)
            for root, _, files in os.walk(base_dir):
                if 'llama-server' in files:
                    server_bin = os.path.join(root, 'llama-server')
                    os.chmod(server_bin, 493)
                    break
        lib_dirs = []
        for root, _, files in os.walk(base_dir):
            if any(('.so' in fn for fn in files)):
                lib_dirs.append(root)
        lib_dirs.extend(sorted(glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib')))
        if not server_bin:
            raise RuntimeError('llama-server binary not found in unsloth archive')
        return (server_bin, lib_dirs, MODE == 'flash')
    os.makedirs('/content/llama', exist_ok=True)
    marker = '/content/llama/.fastmtp_patched'
    if os.path.exists('/content/llama/llama-server'):
        return ('/content/llama/llama-server', ['/content/llama'], os.path.exists(marker))
    tar_path = '/content/llama/llama.tar.gz'
    is_fastmtp = False
    fast_id, _ = find_in_drive(token, FASTMTP_ARCHIVE_NAME, min_size=10000000)
    if fast_id and token:
        try:
            ensure_file(FASTMTP_ARCHIVE_NAME, token, dest_dir='/content/llama')
            shutil.move(f'/content/llama/{FASTMTP_ARCHIVE_NAME}', tar_path)
            is_fastmtp = True
        except Exception:
            is_fastmtp = False
    if not is_fastmtp:
        stock_id, _ = find_in_drive(token, LLAMA_PORTABLE_ARCHIVE, min_size=50000000)
        loaded_drive = False
        if stock_id and token:
            try:
                ensure_file(LLAMA_PORTABLE_ARCHIVE, token, dest_dir='/content/llama', explicit_url=LLAMA_URL)
                shutil.move(f'/content/llama/{LLAMA_PORTABLE_ARCHIVE}', tar_path)
                loaded_drive = True
            except Exception:
                loaded_drive = False
        if not loaded_drive:
            parallel_range_download(LLAMA_URL, tar_path, {}, total_size=0, workers=8)
    subprocess.run(['tar', '-xzf', tar_path, '-C', '/content/llama'], check=True)
    if os.path.exists(tar_path):
        os.remove(tar_path)
    for root, _, files in os.walk('/content/llama'):
        if 'llama-server' in files and root != '/content/llama':
            for fname in files:
                shutil.move(os.path.join(root, fname), os.path.join('/content/llama', fname))
    if is_fastmtp:
        open(marker, 'w').write('1')
    return ('/content/llama/llama-server', ['/content/llama'], is_fastmtp)

def backend_health() -> dict | None:
    """Probe the native inference server without extending the GPU idle lifetime."""
    try:
        with urllib.request.urlopen(f'{BACKEND_URL}/health', timeout=0.5) as response:
            if response.status != 200:
                return None
            value = json.loads(response.read(65537))
            return value if isinstance(value, dict) else None
    except Exception:
        return None

def context_candidates(requested: int, *lower: int) -> list[int]:
    return [requested, *sorted({v for v in lower if 0 < v < requested}, reverse=True)]


def backend_context_size() -> int | None:
    # llama-server exposes the allocated per-slot context, unlike n_ctx_train.
    for endpoint in ('props', 'slots'):
        try:
            with urllib.request.urlopen(f'{BACKEND_URL}/{endpoint}', timeout=0.3) as resp:
                payload = json.loads(resp.read(2_000_000))
            if endpoint == 'props':
                size = payload.get('default_generation_settings', {}).get('n_ctx') or payload.get('n_ctx')
            else:
                size = payload[0].get('n_ctx')
            if type(size) is int and size > 0:
                return size
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError):
            continue
    return None


def live_context_size(ready: bool) -> int | None:
    global ACTIVE_CTX_SIZE
    if not ready:
        return None
    if ACTIVE_CTX_SIZE is None:
        ACTIVE_CTX_SIZE = backend_context_size()
    return ACTIVE_CTX_SIZE


def backend_is_ready(health: dict | None) -> bool:
    if not health:
        return False
    return health.get('status') == 'ok'

class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format, *args):
        pass

    def _handle(self, method: str) -> None:
        global last_active
        if self.path in ('/colab-status', '/health'):
            health = backend_health() if LLAMA_READY else None
            ready = LLAMA_READY and backend_is_ready(health)
            stage = CURRENT_STAGE if not LLAMA_READY else ('ready' if ready else 'recovering')
            message = CURRENT_MESSAGE if not LLAMA_READY or ready else 'Inference engine is unavailable or reloading.'
            if self.path == '/health':
                payload = {**(health or {}), 'status': 'ok' if ready else 'loading', 'stage': stage, 'message': message}
            else:
                payload = {'ok': True, 'llama_ready': ready, 'backend': ACTIVE_BACKEND, 'stage': stage, 'message': message, 'gpu_name': GPU_NAME, 'vram_mb': GPU_VRAM_MB, 'mode': MODE, 'ctx_size': live_context_size(ready), 'requested_ctx_size': CTX_SIZE, 'vision_cpu': ACTIVE_VISION_CPU, 'mtp': ACTIVE_MTP_MODE, 'kv_cache': ACTIVE_KV_CACHE, 'model': MODEL_FILE, 'idle_seconds': round(time.time() - last_active, 1) if LLAMA_READY else 0.0, 'auto_stop_in_seconds': max(0, round(IDLE_SECONDS - (time.time() - last_active), 1)) if LLAMA_READY else IDLE_SECONDS}
                payload.update(boot_started_at=BOOT_STARTED_AT, recovery_started_at=RECOVERY_STARTED_AT)
            body = json.dumps(payload).encode('utf-8')
            self.send_response(200 if self.path == '/colab-status' or ready else 503)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == '/colab-stop':
            body = b'{"ok":true,"stopping":true}'
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            threading.Thread(target=stop_runtime_cleanly, daemon=True).start()
            return
        if not LLAMA_READY or not backend_is_ready(backend_health()):
            # Cover a reload racing the gateway's readiness probe. Never hold a
            # request past its caller's timeout waiting for a GPU to initialize.
            body = json.dumps({'error': {'code': 'colab_not_ready',
                'type': 'colab_not_ready', 'message': 'Model is loading or recovering; retry when ready.'}}).encode()
            self.send_response(503)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Retry-After', '15')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return
        if method == "POST":
            last_active = time.time()
        length = int(self.headers.get('Content-Length', 0))
        req_body = self.rfile.read(length) if length > 0 else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in ('host', 'connection', 'content-length')}
        if req_body is not None:
            headers['Content-Length'] = str(len(req_body))
        url = f'{BACKEND_URL}{self.path}'
        req = urllib.request.Request(url, data=req_body, headers=headers, method=method)
        headers_sent = False
        forwarding_done = threading.Event()
        try:
            with urllib.request.urlopen(req, timeout=600) as up:
                # urllib's blocking read cannot notice that the downstream SSE
                # client has gone away until the model emits its next bytes.
                # Abort the native request during prefill as well as generation.
                upstream_socket = getattr(getattr(getattr(up, 'fp', None), 'raw', None), '_sock', None)

                def cancel_disconnected_stream():
                    while not forwarding_done.wait(0.1):
                        try:
                            readable, _, _ = select.select([self.connection], [], [], 0)
                            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                                if upstream_socket is not None:
                                    upstream_socket.shutdown(socket.SHUT_RDWR)
                                return
                        except (OSError, ValueError):
                            if upstream_socket is not None:
                                try:
                                    upstream_socket.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                            return

                threading.Thread(target=cancel_disconnected_stream, daemon=True).start()
                self.send_response(up.status)
                for k, v in up.headers.items():
                    if k.lower() in ('transfer-encoding', 'connection'):
                        continue
                    self.send_header(k, v)
                self.send_header('Connection', 'close')
                self.end_headers()
                headers_sent = True
                while True:
                    # read(n) waits to fill n bytes on an unchunked SSE stream.
                    # read1 forwards available bytes, including tiny deltas.
                    chunk = up.read1(4096)
                    if not chunk:
                        break
                    if method == "POST":
                        last_active = time.time()
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except urllib.error.HTTPError as exc:
            err_b = exc.read()
            self.send_response(exc.code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(err_b)))
            self.end_headers()
            self.wfile.write(err_b)
        except Exception as exc:
            if headers_sent:
                # A second HTTP status line inside an already-started SSE body
                # is corrupt protocol data. Close the incomplete stream instead.
                self.close_connection = True
                return
            err_b = json.dumps({'error': str(exc)}).encode('utf-8')
            self.send_response(502)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(err_b)))
            self.end_headers()
            self.wfile.write(err_b)
        finally:
            forwarding_done.set()

    def do_GET(self):
        self._handle('GET')

    def do_POST(self):
        self._handle('POST')

LLAMA_PROC = None
LAST_LAUNCH_SPEC = None

def stop_backend_process() -> None:
    """Release this worker's previous engine before a replacement claims its GPU/port."""
    global LLAMA_PROC
    proc = LLAMA_PROC
    if proc is None:
        return
    owns_group = getattr(proc, '_colab_process_group', False) is True
    try:
        if owns_group:
            os.killpg(proc.pid, signal.SIGTERM)
        elif proc.poll() is None:
            proc.terminate()
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if not owns_group:
            proc.kill()
    finally:
        # A controller can exit before its GPU child; terminate that child too.
        if owns_group:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    proc.wait(timeout=5)
    LLAMA_PROC = None

def recover_backend_if_needed() -> None:
    global ACTIVE_CTX_SIZE
    global LLAMA_READY, RECOVERY_STARTED_AT, RECOVERY_EXHAUSTED, last_active
    if LLAMA_PROC is None or LAST_LAUNCH_SPEC is None or RECOVERY_EXHAUSTED:
        return
    now = time.monotonic()
    if LLAMA_PROC.poll() is None:
        health = backend_health()
        if backend_is_ready(health):
            RECOVERY_STARTED_AT = 0.0
            if not LLAMA_READY:
                LLAMA_READY = True
                last_active = time.time()
                log(f'READY on {GPU_NAME}! Backend recovered.', 'ready')
            return
        # A slow/missed health probe during prefill must not replace a live
        # model process. Only a confirmed process exit triggers a restart.
        return
    LLAMA_READY = False
    if not RECOVERY_STARTED_AT:
        RECOVERY_STARTED_AT = time.time()
    RECOVERY_ATTEMPTS[:] = [at for at in RECOVERY_ATTEMPTS if now - at < 3600]
    if len(RECOVERY_ATTEMPTS) >= 2:
        RECOVERY_EXHAUSTED = True
        log('Engine failed repeatedly (two recoveries/hour). Releasing GPU VM.', 'error')
        stop_runtime_cleanly()
        return
    RECOVERY_ATTEMPTS.append(now)
    kind = LAST_LAUNCH_SPEC[0]
    log(f'{kind} engine unavailable; reloading on the existing GPU VM...', 'recovering')
    try:
        if len(LAST_LAUNCH_SPEC) >= 11:
            _, s_bin, m_p, mm_p, env_p, ctx_p, mtp_m, mtp_p, exps_re, lora_p, lora_s = LAST_LAUNCH_SPEC
        else:
            _, s_bin, m_p, mm_p, env_p, ctx_p, mtp_m, mtp_p, exps_re = LAST_LAUNCH_SPEC
            lora_p, lora_s = (None, 0.0)
        extra_kwargs = {'lora_path': lora_p, 'lora_scale': lora_s} if lora_p else {}
        ready = launch_llama_server(
            s_bin, m_p, mm_p, env_p, ctx_p,
            mtp_mode=mtp_m, mtp_path=mtp_p, offload_regex=exps_re,
            **extra_kwargs,
        )
    except Exception as exc:
        log(f'Engine recovery failed: {type(exc).__name__}', 'error')
        ready = False
    ACTIVE_CTX_SIZE = live_context_size(bool(ready))
    LLAMA_READY = bool(ready)
    if LLAMA_READY:
        RECOVERY_STARTED_AT = 0.0
        last_active = time.time()
        log(f'READY on {GPU_NAME}! Auto-recovered {kind} (ctx={ACTIVE_CTX_SIZE}).', 'ready')
    else:
        RECOVERY_EXHAUSTED = True
        log('Engine recovery failed. Releasing GPU VM instead of retrying indefinitely.', 'error')
        stop_runtime_cleanly()

def watchdog_loop() -> None:
    while True:
        time.sleep(15)
        now = time.time()
        idle = now - last_active
        if idle >= IDLE_SECONDS:
            log(f'Idle timeout ({idle:.0f}s >= {IDLE_SECONDS}s) reached. Releasing GPU VM...', 'stopping')
            stop_runtime_cleanly()
            break
        recover_backend_if_needed()

def launch_llama_server(server_bin: str, m_path: str, mm_path: str, env: dict[str, str], target_ctx: int, *, mtp_mode: str='embedded', mtp_path: str | None=None, offload_regex: str | None=None, lora_path: str | None=None, lora_scale: float=0.0) -> bool:
    global ACTIVE_BACKEND, ACTIVE_MTP_MODE, ACTIVE_KV_CACHE, LLAMA_PROC, LAST_LAUNCH_SPEC, ACTIVE_CTX_SIZE, ACTIVE_VISION_CPU
    ACTIVE_CTX_SIZE = None
    stop_backend_process()
    if not mm_path:
        cmd = [server_bin, '-m', m_path, '-ngl', '999', '-c', str(target_ctx),
               '-np', '1', '--jinja', '--alias', MODEL_ALIAS, '--host', '127.0.0.1', '--port', '8005']
        ACTIVE_KV_CACHE = 'default'
        ACTIVE_MTP_MODE = 'disabled'
        if mtp_mode != 'none' and mtp_path:
            cmd.extend(['-md', mtp_path, '--spec-type', 'draft-dflash2' if mtp_mode == 'dflash2' else 'draft-mtp'])
            ACTIVE_MTP_MODE = mtp_mode
    elif MODE in ('muse', 'max'):
        ctk_type = 'f16' if GPU_VRAM_MB >= 70000 else 'q8_0'
        ctv_type = ctk_type
        ACTIVE_KV_CACHE = f'k={ctk_type},v={ctv_type}'
        cpu_threads = str(min(24, max(8, (os.cpu_count() or 16) // 2)))
        batch_b = '4096' if GPU_VRAM_MB >= 70000 else '2048'
        batch_ub = '1024' if GPU_VRAM_MB >= 70000 else '512'
        cache_ram = '16384'
        cmd = [server_bin, '-m', m_path, '--mmproj', mm_path, '-ngl', '999', '--load-mode', 'none', '-np', '1', '-t', cpu_threads, '-fa', 'on', '-ctk', ctk_type, '-ctv', ctv_type, '-b', batch_b, '-ub', batch_ub, '--cache-ram', cache_ram, '--cache-reuse', '256', '--image-max-tokens', '4096', '-c', str(target_ctx), '--jinja', '--reasoning', 'on', '--reasoning-effort', 'xhigh', '--reasoning-preserve', '--reasoning-format', 'deepseek', '--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.0', '--presence-penalty', '0.0', '--repeat-penalty', '1.0', '--alias', MODEL_ALIAS, '--host', '127.0.0.1', '--port', '8005']
        if mtp_mode == 'dflash2' and mtp_path and os.path.exists(mtp_path):
            cmd.extend(['-md', mtp_path, '-ngld', '999', '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '15'])
            ACTIVE_MTP_MODE = 'dflash2-q8_0 (n=15)'
        else:
            ACTIVE_MTP_MODE = 'disabled'
    elif MODE == 'flash':
        # offload_regex == 'FULL_VRAM' keeps 100% weights including N-gram table in VRAM (G4 96GB);
        # otherwise offloads N-gram per_layer_token_embd to CPU RAM with zero practical slowdown.
        # Both G4 96GB (FULL_VRAM, ~38 GiB free) and 80GB A100/H100 (NGRAM_CPU, ~45 GiB free)
        # comfortably run lossless f16 KV cache; 40GB A100 stays on q8_0 KV cache.
        ctk_type = 'f16' if (GPU_VRAM_MB >= 90000 or (GPU_VRAM_MB >= 70000 and offload_regex != 'FULL_VRAM')) else 'q8_0'
        ctv_type = ctk_type
        ACTIVE_KV_CACHE = f'k={ctk_type},v={ctv_type}'
        cpu_threads = str(min(24, max(8, (os.cpu_count() or 16) // 2)))
        cmd = [server_bin, '-m', m_path, '--mmproj', mm_path, '-ngl', '999']
        if offload_regex == 'FULL_VRAM':
            cmd.extend(['--load-mode', 'none'])
        else:
            tensor_overrides = ['per_layer_token_embd\\.weight=CPU']
            if offload_regex and offload_regex != 'NGRAM_CPU':
                tensor_overrides.append(f'{offload_regex}=CPU')
            cmd.extend(['-ot', ','.join(tensor_overrides), '--load-mode', 'mmap', '--lazy-mode', 'on'])
        batch_b = '4096' if GPU_VRAM_MB >= 70000 else '2048'
        batch_ub = '1024' if GPU_VRAM_MB >= 70000 else '512'
        cache_ram = '16384' if GPU_VRAM_MB >= 36000 else '8192'
        cmd.extend(['-np', '1', '-t', cpu_threads, '-fa', 'on', '-ctk', ctk_type, '-ctv', ctv_type, '-b', batch_b, '-ub', batch_ub, '--cache-ram', cache_ram, '--cache-reuse', '256', '--image-min-tokens', '1024'])
        if GPU_VRAM_MB >= 70000:
            cmd.extend(['--image-max-tokens', '4096'])
        cmd.extend(['-c', str(target_ctx), '--jinja', '--reasoning', 'on', '--reasoning-effort', 'xhigh', '--reasoning-preserve', '--reasoning-format', 'deepseek', '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.0', '--presence-penalty', '0.0', '--repeat-penalty', '1.0', '--alias', MODEL_ALIAS, '--host', '127.0.0.1', '--port', '8005'])
        if mtp_mode == 'shared_mtp' and mtp_path and os.path.exists(mtp_path):
            cmd.extend(['-md', mtp_path, '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3'])
            ACTIVE_MTP_MODE = f'{os.path.basename(mtp_path).removeprefix("mtp-").replace(".gguf", "")}-mtp (depth=3)'
        else:
            ACTIVE_MTP_MODE = 'disabled'
    else:
        if MODE == 'max' and GPU_VRAM_MB >= 70000:
            ctk_type, ctv_type, batch_b, batch_ub, cache_ram = ('f16', 'f16', '4096', '1024', '16384')
        elif MODE == 'max':
            ctk_type, ctv_type, batch_b, batch_ub, cache_ram = ('q8_0', 'q8_0', '2048', '512', '16384')
        else:
            ctk_type, ctv_type, batch_b, batch_ub, cache_ram = ('q8_0', 'q8_0', '2048', '512', '8192')
        ACTIVE_KV_CACHE = f'k={ctk_type},v={ctv_type}'
        cmd = [server_bin, '-m', m_path, '--mmproj', mm_path, '-ngl', '999', '--load-mode', 'none', '-np', '1', '-fa', 'on', '-ctk', ctk_type, '-ctv', ctv_type, '-b', batch_b, '-ub', batch_ub, '--cache-ram', cache_ram, '--cache-reuse', '256', '--image-min-tokens', '1024', '-c', str(target_ctx), '--jinja', '--reasoning', 'on', '--reasoning-effort', 'xhigh', '--reasoning-preserve', '--reasoning-format', 'deepseek', '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.0', '--presence-penalty', '0.0', '--repeat-penalty', '1.0', '--alias', MODEL_ALIAS, '--host', '127.0.0.1', '--port', '8005']
        if mtp_mode == 'fastmtp' and mtp_path and os.path.exists(mtp_path):
            cmd.extend(['--spec-draft-model', mtp_path, '--spec-draft-ngl', '999', '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0', '--spec-draft-type-k', ctk_type, '--spec-draft-type-v', ctv_type])
            ACTIVE_MTP_MODE = 'fastmtp-32k (depth=3)'
        elif mtp_mode == 'embedded':
            cmd.extend(['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0', '--spec-draft-type-k', ctk_type, '--spec-draft-type-v', ctv_type])
            ACTIVE_MTP_MODE = 'embedded-mtp (depth=3)'
        else:
            ACTIVE_MTP_MODE = 'disabled'
    if lora_path and os.path.exists(lora_path):
        if abs(lora_scale - 1.0) > 1e-6:
            cmd.extend(['--lora-scaled', f'{lora_path}:{lora_scale:g}'])
        else:
            cmd.extend(['--lora', lora_path])
    ACTIVE_VISION_CPU = bool(mm_path) and MODE == 'daily' and GPU_VRAM_MB < 24000 and mtp_mode != 'none'
    if ACTIVE_VISION_CPU:
        cmd.append('--no-mmproj-offload')
    ACTIVE_BACKEND = 'llama'
    LAST_LAUNCH_SPEC = ('llama', server_bin, m_path, mm_path, env, target_ctx, mtp_mode, mtp_path, offload_regex, lora_path, lora_scale)
    with open('/tmp/llama_server.log', 'a') as output:
        print(f'Launching ctx={target_ctx} draft={mtp_mode} cpu_vision={ACTIVE_VISION_CPU}', file=output, flush=True)
        proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=output, stderr=subprocess.STDOUT)
    proc._colab_process_group = True
    LLAMA_PROC = proc
    max_polls = 1800 if MODE in ('flash', 'muse') else (600 if MODE == 'max' else 180)
    deadline = time.monotonic() + (900 if MODE in ('flash', 'muse') else (300 if MODE == 'max' else 90))
    for _ in range(max_polls):
        if time.monotonic() >= deadline:
            break
        if proc.poll() is not None:
            stop_backend_process()
            return False
        try:
            r = urllib.request.urlopen('http://127.0.0.1:8005/health', timeout=2)
            if r.status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    stop_backend_process()
    return False

def main() -> None:
    global ACTIVE_CTX_SIZE, CTX_SIZE, GPU_NAME, GPU_VRAM_MB, DRIVER_MAJOR, COMPUTE_CAP, LLAMA_READY, USE_NO_MMAP, USE_SHM_SHARD3, last_active
    GPU_NAME, GPU_VRAM_MB, DRIVER_MAJOR, COMPUTE_CAP = detect_gpu_info()
    if MODE == 'max' and GPU_VRAM_MB < 55000 and (CTX_SIZE > 262144):
        CTX_SIZE = 262144
    elif MODE == 'daily' and GPU_VRAM_MB < 30000 and (CTX_SIZE > 65536):
        CTX_SIZE = 65536
    server = ThreadingHTTPServer(('127.0.0.1', 8000), ProxyHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f'Allocated {GPU_NAME} ({GPU_VRAM_MB} MiB, driver={DRIVER_MAJOR}, cc={COMPUTE_CAP}). Streaming weights from Google Drive...', 'downloading_from_drive')
    token = get_drive_token()
    try:
        if not MODEL_FILE or not HF_REPO:
            raise ValueError("Missing model profile")
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            runtime = pool.submit(ensure_llama, token)
            model = pool.submit(ensure_file, MODEL_FILE, token, min_size=int(cfg["min_bytes"]))
            extras = {f: pool.submit(ensure_file, f, token, min_size=1)
                      for f in (MMPROJ_FILE, MTP_FILE, LORA_FILE) if f}
            server_bin, lib_dirs, _ = runtime.result()
            m_path = model.result()
            mm_path = extras[MMPROJ_FILE].result() if MMPROJ_FILE else ''
            mtp_path = extras[MTP_FILE].result() if MTP_FILE else None
            lora_path = extras[LORA_FILE].result() if LORA_FILE else None
    except Exception as exc:
        log(f'Model preparation failed ({type(exc).__name__}). Releasing GPU VM.', 'error')
        stop_runtime_cleanly()
        return
    finally:
        clear_drive_token()
        token = None
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [*lib_dirs, env.get('LD_LIBRARY_PATH')]))
    draft = {'daily': 'fastmtp', 'flash': 'shared_mtp'}.get(MODE, 'dflash2')
    attempts = [draft, 'none'] if mtp_path else ['none']
    for size in context_candidates(CTX_SIZE, 262144, 131072, 65536, 32768, 16384, 8192, 4096):
        log(f'Loading {MODEL_FILE} on {GPU_NAME} (ctx={size})', 'loading_vram')
        if any(launch_llama_server(server_bin, m_path, mm_path, env, size, mtp_mode=option,
                                   mtp_path=mtp_path, lora_path=lora_path, lora_scale=LORA_SCALE)
               for option in attempts):
            break
    else:
        log('Backend failed to start. Releasing GPU VM.', 'error')
        stop_runtime_cleanly()
        return
    last_active = time.time()
    ACTIVE_CTX_SIZE = backend_context_size()
    LLAMA_READY = True
    log(f'READY on {GPU_NAME} via {ACTIVE_BACKEND}! Serving {MODEL_ALIAS} (ctx={ACTIVE_CTX_SIZE}, drafter={ACTIVE_MTP_MODE}).', 'ready')
    threading.Thread(target=watchdog_loop, daemon=True).start()
    while True:
        time.sleep(60)
if __name__ == '__main__':
    main()

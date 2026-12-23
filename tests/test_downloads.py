import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import colab_llm_worker as worker


class Response(io.BytesIO):
    def __init__(self, body, status=206, content_range='bytes 0-4/5'):
        super().__init__(body)
        self.status = status
        self.headers = {'Content-Range': content_range}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_dir = Path(tmp.name)
        self.dest = str(self.tmp_dir / 'model.bin')

    def test_success_is_atomic_and_has_verified_receipt(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: Response(b'hello')):
            worker.parallel_range_download('https://example.com/model', self.dest, {}, total_size=5)
        self.assertTrue(worker._verified_cache_file(self.dest, 5))
        Path(self.dest).write_bytes(b'jello')
        self.assertFalse(worker._verified_cache_file(self.dest, 5))

    def test_multi_range_in_flight_receipt_avoids_disk_reread_and_detects_corruption(self):
        # 36 MiB splits into two 18 MiB ranges when workers=2 (chunk floor 16 MiB).
        size = 36 * 1024 * 1024
        payload = (b'ABCD1234' * (size // 8))

        def range_responder(req, timeout=180):
            rng = req.headers.get('Range') or req.headers.get('range')
            assert rng.startswith('bytes=')
            s_str, e_str = rng[6:].split('-')
            s, e = int(s_str), int(e_str)
            return Response(payload[s:e + 1], status=206, content_range=f'bytes {s}-{e}/{size}')

        with patch.object(worker.urllib.request, 'urlopen', side_effect=range_responder), \
             patch.object(worker, '_file_sha256', side_effect=AssertionError('Must not re-read full file off disk')):
            worker.parallel_range_download('https://example.com/shard', self.dest, {}, total_size=size, workers=2)

        receipt = json.loads(Path(self.dest + '.complete.json').read_text(encoding='utf-8'))
        self.assertEqual(len(receipt['chunks']), 2)
        self.assertTrue(worker._verified_cache_file(self.dest, size))

        # Flip 1 byte inside the second range and confirm verification fails closed.
        with open(self.dest, 'r+b') as fh:
            fh.seek(20 * 1024 * 1024 + 7)
            fh.write(b'Z')
        self.assertFalse(worker._verified_cache_file(self.dest, size))

    def test_legacy_linear_sha256_receipt_remains_supported(self):
        data = b'legacy-receipt-payload'
        Path(self.dest).write_bytes(data)
        Path(self.dest + '.complete.json').write_text(
            json.dumps({'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}),
            encoding='utf-8',
        )
        self.assertTrue(worker._verified_cache_file(self.dest, len(data)))

    def test_expected_sha256_mismatch_is_rejected_before_publish(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: Response(b'hello')), \
             patch.object(worker.time, 'sleep'):
            with self.assertRaises(ValueError):
                worker.parallel_range_download(
                    'https://example.com/model',
                    self.dest,
                    {},
                    total_size=5,
                    expected_sha256='0' * 64,
                )
        self.assertFalse(Path(self.dest).exists())

    def test_incomplete_range_never_publishes_preallocated_file(self):
        with patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: Response(b'he')), patch.object(worker.time, 'sleep'):
            with self.assertRaises(ValueError):
                worker.parallel_range_download('https://example.com/model', self.dest, {}, total_size=5)
        self.assertFalse(Path(self.dest).exists())
        self.assertEqual(list(Path(self.dest).parent.iterdir()), [])

    def test_server_ignoring_range_cannot_replace_existing_file(self):
        Path(self.dest).write_bytes(b'original')
        with patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: Response(b'hello', status=200)), patch.object(worker.time, 'sleep'):
            with self.assertRaises(ValueError):
                worker.parallel_range_download('https://example.com/model', self.dest, {}, total_size=5)
        self.assertEqual(Path(self.dest).read_bytes(), b'original')

    def test_oversized_and_wrong_ranges_are_rejected(self):
        for body, range_header in [(b'hello!', 'bytes 0-4/5'), (b'hello', 'bytes 1-5/6')]:
            with self.subTest(body=body, header=range_header), patch.object(worker.urllib.request, 'urlopen', side_effect=lambda *a, **k: Response(body, content_range=range_header)), patch.object(worker.time, 'sleep'):
                with self.assertRaises(ValueError):
                    worker.parallel_range_download('https://example.com/model', self.dest, {}, total_size=5)
                self.assertFalse(Path(self.dest).exists())

    def test_legacy_size_only_cache_is_not_verified(self):
        Path(self.dest).write_bytes(b'\0' * 10)
        self.assertFalse(worker._verified_cache_file(self.dest, 5))

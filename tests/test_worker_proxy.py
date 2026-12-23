import http.client
import json
import select
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_llm_worker as worker


class WorkerProxyTests(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.wait_for_disconnect = False
        self.upstream_disconnected = threading.Event()
        self.health = {'status': 'ok'}
        owner = self

        class Backend(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_GET(self):
                data = json.dumps(owner.health).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', 0)))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                if owner.wait_for_disconnect:
                    while not owner.release.wait(0.05):
                        readable, _, _ = select.select([self.connection], [], [], 0)
                        if readable and not self.connection.recv(1, socket.MSG_PEEK):
                            owner.upstream_disconnected.set()
                            return
                    return
                self.wfile.write(b'data: {"delta":"first"}\n\n')
                self.wfile.flush()
                owner.release.wait(3)
                try:
                    self.wfile.write(b'data: [DONE]\n\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.backend = ThreadingHTTPServer(('127.0.0.1', 0), Backend)
        self.proxy = ThreadingHTTPServer(('127.0.0.1', 0), worker.ProxyHandler)
        for server in (self.backend, self.proxy):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(self.cleanup_servers)
        for name, value in {
            'BACKEND_URL': f'http://127.0.0.1:{self.backend.server_port}',
            'LLAMA_READY': True, 'ACTIVE_BACKEND': 'llama',
            'CURRENT_STAGE': 'ready', 'CURRENT_MESSAGE': 'Fixture ready',
            'RECOVERY_STARTED_AT': 0.0,
            'RECOVERY_ATTEMPTS': [], 'RECOVERY_EXHAUSTED': False,
        }.items():
            patcher = patch.object(worker, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def cleanup_servers(self):
        self.release.set()
        for server in (self.proxy, self.backend):
            server.shutdown()
            server.server_close()

    def request(self, path):
        client = http.client.HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=2)
        try:
            client.request('GET', path)
            response = client.getresponse()
            return response.status, json.loads(response.read())
        finally:
            client.close()

    def test_short_sse_delta_arrives_before_upstream_finishes_or_fills_4096_bytes(self):
        client = http.client.HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=1)
        try:
            client.request('POST', '/v1/chat/completions', b'{}')
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.readline(), b'data: {"delta":"first"}\n')
            self.assertFalse(self.release.is_set(), 'first delta must not wait for stream completion')
            self.release.set()
            self.assertIn(b'[DONE]', response.read())
        finally:
            self.release.set()
            client.close()

    def test_cancel_during_prefill_disconnects_native_engine_before_any_token(self):
        self.wait_for_disconnect = True
        client = http.client.HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=2)
        try:
            client.request('POST', '/v1/chat/completions', b'{}')
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            response.close()
            client.close()
            self.assertTrue(self.upstream_disconnected.wait(1.5),
                            'cancel must reach the engine even before its first token')
        finally:
            client.close()

    def test_live_status_and_health_follow_native_readiness(self):
        last_active = worker.last_active
        self.assertTrue(self.request('/colab-status')[1]['llama_ready'])
        self.assertEqual(self.request('/health')[0], 200)
        self.health['status'] = 'loading model'  # Native health payload is not ready.
        status, body = self.request('/colab-status')
        self.assertEqual(status, 200)
        self.assertFalse(body['llama_ready'])
        self.assertEqual(body['stage'], 'recovering')
        self.assertEqual(self.request('/health')[0], 503)
        self.health['status'] = 'ok'
        self.assertTrue(self.request('/colab-status')[1]['llama_ready'])
        self.assertEqual(worker.last_active, last_active, 'monitoring must not extend paid GPU idle lifetime')

    def test_native_health_and_starting_status(self):
        with patch.object(worker, 'ACTIVE_BACKEND', 'llama'):
            self.health = {'status': 'ok'}
            self.assertEqual(self.request('/health')[0], 200)
            self.health = {'status': 'loading model'}
            self.assertEqual(self.request('/health')[0], 503)
        with patch.object(worker, 'LLAMA_READY', False), patch.object(worker, 'backend_health') as probe:
            self.assertFalse(self.request('/colab-status')[1]['llama_ready'])
            self.assertEqual(self.request('/health')[0], 503)
            probe.assert_not_called()

    def test_upstream_failure_after_headers_never_injects_an_http_error_in_sse(self):
        response = Mock(status=200, headers={'Content-Type': 'text/event-stream'})
        response.read1.side_effect = [b'data: first\n\n', TimeoutError('upstream stalled')]
        context = Mock()
        context.__enter__ = Mock(return_value=response)
        context.__exit__ = Mock(return_value=False)
        client = http.client.HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=2)
        try:
            with patch.object(worker.urllib.request, 'urlopen', return_value=context), \
                    patch.object(worker, 'backend_health', return_value=self.health):
                client.request('POST', '/v1/chat/completions', b'{}')
                reply = client.getresponse()
                self.assertEqual(reply.status, 200)
                self.assertEqual(reply.read(), b'data: first\n\n')
        finally:
            client.close()

    def test_unready_inference_fails_immediately_without_extending_idle_lifetime(self):
        last_active = worker.last_active
        for launched, loaded in [(False, False), (True, False)]:
            self.health['status'] = 'ok' if loaded else 'loading model'
            client = http.client.HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=1)
            try:
                with patch.object(worker, 'LLAMA_READY', launched):
                    client.request('POST', '/v1/chat/completions', b'{}')
                    response = client.getresponse()
                    self.assertEqual(response.status, 503)
                    self.assertEqual(json.loads(response.read())['error']['code'], 'colab_not_ready')
                    self.assertEqual(response.getheader('Retry-After'), '15')
                    self.assertEqual(worker.last_active, last_active)
            finally:
                client.close()

    def test_failed_process_restart_releases_gpu_instead_of_looping(self):
        proc = Mock()
        proc.poll.return_value = 1
        observed = []

        def launch(*args, **kwargs):
            observed.append(worker.LLAMA_READY)
            return False

        with patch.object(worker, 'LLAMA_PROC', proc), \
                patch.object(worker, 'LAST_LAUNCH_SPEC', ('llama', 'server', 'model', 'mmproj', {}, 100, 'none', None, None)), \
                patch.object(worker, 'launch_llama_server', side_effect=launch), patch.object(worker, 'log'), \
                patch.object(worker, 'stop_runtime_cleanly') as stop:
            worker.recover_backend_if_needed()
            self.assertFalse(worker.LLAMA_READY)
            worker.recover_backend_if_needed()
            self.assertFalse(worker.LLAMA_READY)
            self.assertEqual(observed, [False])
            stop.assert_called_once()

    def test_exited_engine_recovers_without_an_inference_request(self):
        proc = Mock()
        proc.poll.return_value = 1
        self.health['status'] = 'loading model'

        def reload(*args, **kwargs):
            self.assertFalse(worker.LLAMA_READY)
            self.assertGreater(worker.RECOVERY_STARTED_AT, 0)
            self.assertFalse(self.request('/colab-status')[1]['llama_ready'])
            self.health['status'] = 'ok'
            return True

        with patch.object(worker, 'LLAMA_PROC', proc), \
                patch.object(worker, 'LAST_LAUNCH_SPEC', ('llama', 'server', 'model', 'mmproj', {}, 100, 'none', None, None)), \
                patch.object(worker, 'launch_llama_server', side_effect=reload) as launch, \
                patch.object(worker, 'log'), patch.object(worker, 'stop_runtime_cleanly') as stop:
            worker.recover_backend_if_needed()
            launch.assert_called_once_with('server', 'model', 'mmproj', {}, 100,
                                           mtp_mode='none', mtp_path=None, offload_regex=None)
            self.assertTrue(self.request('/colab-status')[1]['llama_ready'])
            self.assertEqual(worker.RECOVERY_STARTED_AT, 0)
            stop.assert_not_called()

    def test_loading_or_missing_health_does_not_restart_live_engine(self):
        proc = Mock()
        proc.poll.return_value = None
        clock = [100.0]
        with patch.object(worker, 'LLAMA_PROC', proc), \
                patch.object(worker, 'LAST_LAUNCH_SPEC', ('llama',)), \
                patch.object(worker.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(worker, 'launch_llama_server') as launch:
            self.health['status'] = 'loading model'
            worker.recover_backend_if_needed()
            clock[0] += 15
            self.health['status'] = 'ok'
            worker.recover_backend_if_needed()
            self.health['status'] = 'loading model'
            clock[0] += 25
            worker.recover_backend_if_needed()
            with patch.object(worker, 'backend_health', return_value=None):
                clock[0] += 120
                worker.recover_backend_if_needed()
            worker.recover_backend_if_needed()
            launch.assert_not_called()

    def test_repeated_crashes_have_a_rolling_hour_recovery_limit(self):
        proc = Mock()
        proc.poll.return_value = 1
        with patch.object(worker, 'LLAMA_PROC', proc), \
                patch.object(worker, 'LAST_LAUNCH_SPEC', ('llama', 'server', 'model', 'mmproj', {}, 100, 'none', None, None)), \
                patch.object(worker, 'RECOVERY_ATTEMPTS', [-3600, 100, 200]), \
                patch.object(worker.time, 'monotonic', return_value=300), \
                patch.object(worker, 'launch_llama_server') as launch, patch.object(worker, 'log'), \
                patch.object(worker, 'stop_runtime_cleanly') as stop:
            worker.recover_backend_if_needed()
            launch.assert_not_called()
            stop.assert_called_once()
            self.assertEqual(worker.RECOVERY_ATTEMPTS, [100, 200])
            self.assertTrue(worker.RECOVERY_EXHAUSTED)

    def test_slow_restarted_process_can_become_ready_later_without_another_launch(self):
        proc = Mock()
        proc.poll.return_value = None
        with patch.object(worker, 'LLAMA_PROC', proc), patch.object(worker, 'LLAMA_READY', False), \
                patch.object(worker, 'LAST_LAUNCH_SPEC', ('llama',)), patch.object(worker, 'log'), \
                patch.object(worker, 'launch_llama_server') as launch:
            worker.recover_backend_if_needed()
            self.assertTrue(worker.LLAMA_READY)
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()

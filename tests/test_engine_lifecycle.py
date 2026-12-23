import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_ssh_forwarder as forwarder
import colab_llm_worker as worker
import llm_manager


class ForwarderRecoveryTests(unittest.TestCase):
    def exercise(self, observations, *, session_exists_seq=None):
        now = [0]
        samples = iter(observations)
        fake_proc = Mock()
        fake_proc.pid = 424242
        fake_proc.poll.return_value = None
        fake_proc.stderr = None

        def poll_status(_port):
            try:
                timestamp, ready = next(samples)
            except StopIteration:
                raise KeyboardInterrupt
            now[0] = timestamp
            return {
                'stage': 'ready' if ready else 'recovering',
                'llama_ready': ready,
                'auto_stop_in_seconds': 600,
            }

        exists_mock = Mock(side_effect=session_exists_seq) if session_exists_seq is not None else Mock(return_value=True)
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / 'fwd_state.json'
            with patch.object(forwarder, 'FORWARDER_STATE_FILE', str(state_path)), \
                    patch.object(forwarder, '_session_exists', exists_mock), \
                    patch.object(forwarder, '_spawn_ssh_forward', return_value=fake_proc) as spawn, \
                    patch.object(forwarder, '_terminate_proc_group') as term, \
                    patch.object(forwarder, '_poll_local_status', side_effect=poll_status), \
                    patch.object(forwarder.time, 'sleep'), \
                    patch.object(forwarder.time, 'monotonic', side_effect=lambda: now[0]), \
                    patch.object(forwarder, '_stop_session') as stop:
                try:
                    forwarder.run_forwarder('gguf-llm', local_port=18088, remote_port=8000, ssh_key_path='/tmp/key')
                except KeyboardInterrupt:
                    pass
                return stop.call_count, spawn.call_count, term.call_count

    def test_old_runtime_reloading_is_not_mistaken_for_a_cold_boot_timeout(self):
        stop_cnt, spawn_cnt, _ = self.exercise([(3600, True), (3750, False), (4200, True)])
        self.assertEqual(stop_cnt, 0)
        self.assertEqual(spawn_cnt, 1)

    def test_recovery_still_has_a_finite_deadline(self):
        stop_cnt, _, _ = self.exercise([(3600, True), (3750, False), (4700, False)])
        self.assertEqual(stop_cnt, 1)

    def test_successful_recovery_resets_the_next_reload_deadline(self):
        stop_cnt, _, _ = self.exercise([(3600, True), (3750, False), (4200, True),
                                        (5000, False), (5500, True)])
        self.assertEqual(stop_cnt, 0)

    def test_initial_boot_timeout_is_still_enforced(self):
        stop_cnt, _, _ = self.exercise([(2200, False)])
        self.assertEqual(stop_cnt, 1)

    def test_missing_session_never_spawns_colab_ssh_proxy(self):
        # Prevents `colab ssh --proxy-mode -s NAME` from ever auto-creating a VM.
        stop_cnt, spawn_cnt, _ = self.exercise([], session_exists_seq=[False])
        self.assertEqual(stop_cnt, 0)
        self.assertEqual(spawn_cnt, 0)

    def test_ssh_command_uses_official_colab_proxy_mode_local_forward_only(self):
        cmd = forwarder._build_ssh_command('gguf-llm', 18088, 8000, '/home/example/.ssh/id_ed25519_colab_official')
        self.assertIn('-L', cmd)
        self.assertIn('127.0.0.1:18088:127.0.0.1:8000', cmd)
        self.assertNotIn('-R', cmd)
        proxy_arg = next((a for a in cmd if a.startswith('ProxyCommand=')), '')
        self.assertIn('colab --auth adc ssh --proxy-mode -s gguf-llm', proxy_arg)
        self.assertFalse(hasattr(worker, 'tunnel_loop'))
        self.assertFalse(hasattr(worker, '_touch_local_jupyter_activity'))
        self.assertFalse(hasattr(llm_manager, 'BRIDGE_KEY_PATH'))
        self.assertFalse(hasattr(llm_manager, 'STATIC_REMOTE_HOST'))

    def test_exhausted_ssh_reconnects_release_session_and_record_failure_state(self):
        import io
        def make_dead_proc(*_args, **_kwargs):
            p = Mock()
            p.pid = 515151
            p.poll.return_value = 255
            p.stderr = io.BytesIO(b'[colab] Forbidden (HTTP 403): runtime proxy refused request\n')
            return p

        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / 'fwd_state.json'
            with patch.object(forwarder, 'FORWARDER_STATE_FILE', str(state_path)), \
                    patch.object(forwarder, '_session_exists', return_value=True), \
                    patch.object(forwarder, '_spawn_ssh_forward', side_effect=make_dead_proc) as spawn, \
                    patch.object(forwarder, '_terminate_proc_group'), \
                    patch.object(forwarder, '_poll_local_status', return_value=None), \
                    patch.object(forwarder.time, 'sleep'), \
                    patch.object(forwarder, '_stop_session') as stop:
                forwarder.run_forwarder('gguf-llm', local_port=18088, remote_port=8000, ssh_key_path='/tmp/key')
            self.assertEqual(spawn.call_count, forwarder.MAX_RECONNECT_FAILURES + 1)
            stop.assert_called_once_with('gguf-llm')
            data = json.loads(state_path.read_text(encoding='utf-8'))
            self.assertFalse(data['ok'])
            self.assertEqual(data['error_code'], 'COLAB_SSH_TUNNEL_FAILED')
            self.assertIn('403', data['detail'])


class BackendProcessTests(unittest.TestCase):
    def test_flash_cold_load_can_finish_after_five_minutes_but_has_finite_deadline(self):
        for ready, ticks in ((True, [0, 301]), (False, [0, 901])):
            with self.subTest(ready=ready), \
                    patch.object(worker, 'MODE', 'flash'), \
                    patch.object(worker, 'LLAMA_PROC', None), \
                    patch.object(worker, 'stop_backend_process') as stop, \
                    patch.object(worker.subprocess, 'Popen') as spawn, \
                    patch.object(worker.time, 'monotonic', side_effect=ticks), \
                    patch.object(worker.urllib.request, 'urlopen') as health:
                spawn.return_value.poll.return_value = None
                health.return_value.status = 200
                self.assertEqual(worker.launch_llama_server(
                    'fixture-server', 'model', 'mmproj', {}, 262144, mtp_mode='none'), ready)
                if ready:
                    health.assert_called_once()
                else:
                    health.assert_not_called()
                    self.assertEqual(stop.call_count, 2)

    def test_flash_fallback_uses_pinned_llama_flags_without_losing_cpu_overrides(self):
        # b12233 removed --no-mmap and only honors the final -ot occurrence.
        # Losing the PLE override attempts to allocate another ~50 GiB in VRAM.
        for no_mmap in (True, False):
            with self.subTest(no_mmap=no_mmap), \
                    patch.object(worker, 'MODE', 'flash'), \
                    patch.object(worker, 'USE_NO_MMAP', no_mmap), \
                    patch.object(worker, 'LLAMA_PROC', None), \
                    patch.object(worker, 'stop_backend_process'), \
                    patch.object(worker.subprocess, 'Popen') as spawn, \
                    patch.object(worker.urllib.request, 'urlopen') as health:
                spawn.return_value.poll.return_value = None
                health.return_value.status = 200
                self.assertTrue(worker.launch_llama_server(
                    'fixture-server', 'model', 'mmproj', {}, 262144,
                    mtp_mode='none', offload_regex=r'blk\.33\.ffn_.*_exps\.weight'))
                cmd = spawn.call_args.args[0]
                self.assertNotIn('--no-mmap', cmd)
                self.assertEqual(cmd.count('-ot'), 1)
                self.assertEqual(cmd[cmd.index('-ot') + 1].split(','), [
                    r'per_layer_token_embd\.weight=CPU', r'blk\.33\.ffn_.*_exps\.weight=CPU'])
                self.assertEqual(cmd[cmd.index('--load-mode') + 1], 'mmap')
                self.assertEqual(cmd[cmd.index('--lazy-mode') + 1], 'on')

    def test_reload_logs_and_persisted_status_keep_recovery_stage_and_clock(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(worker, 'LOG_FILE', str(Path(directory) / 'boot.log')), \
                patch.object(worker, 'STATUS_FILE', str(Path(directory) / 'status.json')), \
                patch.object(worker, 'LLAMA_READY', False), \
                patch.object(worker, 'CURRENT_STAGE', 'ready'), \
                patch.object(worker, 'CURRENT_MESSAGE', ''), \
                patch.object(worker, 'last_active', 0), \
                patch.object(worker, 'RECOVERY_STARTED_AT', 12345):
            worker.log('Loading existing weights', 'loading_vram')
            data = json.loads(Path(worker.STATUS_FILE).read_text())
            self.assertEqual(data['stage'], 'recovering')
            self.assertEqual(data['recovery_started_at'], 12345)
            self.assertFalse(data['llama_ready'])

    def test_reload_exception_releases_runtime_instead_of_losing_watchdog(self):
        proc = Mock()
        proc.poll.return_value = 1
        with patch.object(worker, 'LLAMA_PROC', proc), \
                patch.object(worker, 'LLAMA_READY', True), \
                patch.object(worker, 'RECOVERY_STARTED_AT', 0), \
                patch.object(worker, 'RECOVERY_ATTEMPTS', []), \
                patch.object(worker, 'RECOVERY_EXHAUSTED', False), \
                patch.object(worker, 'LAST_LAUNCH_SPEC', ('llama', 'server', 'model', 'mmproj', {}, 100, 'none', None, None)), \
                patch.object(worker, 'launch_llama_server', side_effect=OSError('fixture')), \
                patch.object(worker, 'log'), patch.object(worker, 'stop_runtime_cleanly') as stop:
            worker.recover_backend_if_needed()
            self.assertFalse(worker.LLAMA_READY)
            self.assertTrue(worker.RECOVERY_EXHAUSTED)
            stop.assert_called_once()

    def test_cleanup_releases_port_even_when_controller_exited_before_gpu_child(self):
        # Model a controller exiting while a child ignores TERM and owns the port.
        script = """import os,signal,socket,time
s=socket.socket();s.bind(('127.0.0.1',0));s.listen()
if os.fork()==0:
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 print(s.getsockname()[1],flush=True)
 while True:time.sleep(1)
else:os._exit(0)
"""
        proc = subprocess.Popen([sys.executable, '-c', script], start_new_session=True,
                                stdout=subprocess.PIPE, text=True)
        proc._colab_process_group = True
        try:
            port = int(proc.stdout.readline())
            proc.wait(timeout=5)
            with patch.object(worker, 'LLAMA_PROC', proc):
                worker.stop_backend_process()
                self.assertIsNone(worker.LLAMA_PROC)
            deadline = time.monotonic() + 2
            while True:
                try:
                    with socket.socket() as listener:
                        listener.bind(('127.0.0.1', port))
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        self.fail('old child still holds the inference port')
                    time.sleep(0.01)
        finally:
            with patch.object(worker, 'LLAMA_PROC', proc):
                worker.stop_backend_process()
            proc.stdout.close()

    def test_failed_llama_boot_reaps_process_before_next_attempt(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.return_value = -15
        proc.pid = 99999999
        with patch.object(worker, 'LLAMA_PROC', None), \
                patch.object(worker.subprocess, 'Popen', return_value=proc) as spawn, \
                patch.object(worker.os, 'killpg') as killgroup, \
                patch.object(worker.urllib.request, 'urlopen', side_effect=OSError('loading')), \
                patch.object(worker.time, 'sleep'):
            self.assertFalse(worker.launch_llama_server('fixture-server', 'model', 'mmproj', {}, 65536))
            self.assertIsNone(worker.LLAMA_PROC)
            self.assertTrue(spawn.call_args.kwargs['start_new_session'])
            self.assertGreaterEqual(killgroup.call_count, 1)
            proc.wait.assert_called()

    def test_flash_full_vram_and_80gb_use_f16_kv_cache_image_tokens_and_mtp_depth_3(self):
        with tempfile.NamedTemporaryFile() as mtp_tmp:
            cases = [
                (98304, 'FULL_VRAM', 'f16'),
                (81920, 'NGRAM_CPU', 'f16'),
                (40960, 'NGRAM_CPU', 'q8_0'),
            ]
            for vram_mb, placement, expected_kv in cases:
                with self.subTest(vram_mb=vram_mb, placement=placement), \
                        patch.object(worker, 'MODE', 'flash'), \
                        patch.object(worker, 'GPU_VRAM_MB', vram_mb), \
                        patch.object(worker, 'LLAMA_PROC', None), \
                        patch.object(worker, 'stop_backend_process'), \
                        patch.object(worker.subprocess, 'Popen') as spawn, \
                        patch.object(worker.urllib.request, 'urlopen') as health:
                    spawn.return_value.poll.return_value = None
                    health.return_value.status = 200
                    self.assertTrue(worker.launch_llama_server(
                        'fixture-server', 'model', 'mmproj', {}, 262144,
                        mtp_mode='shared_mtp', mtp_path=mtp_tmp.name, offload_regex=placement))
                    cmd = spawn.call_args.args[0]
                    self.assertEqual(cmd[cmd.index('-ctk') + 1], expected_kv)
                    self.assertEqual(cmd[cmd.index('-ctv') + 1], expected_kv)
                    self.assertEqual(cmd[cmd.index('--image-min-tokens') + 1], '1024')
                    if vram_mb >= 70000:
                        self.assertEqual(cmd[cmd.index('--image-max-tokens') + 1], '4096')
                    else:
                        self.assertNotIn('--image-max-tokens', cmd)
                    self.assertEqual(cmd[cmd.index('--spec-draft-n-max') + 1], '3')

    def test_daily_embedded_mtp_depth_3_flags(self):
        with patch.object(worker, 'MODE', 'daily'), \
                patch.object(worker, 'GPU_VRAM_MB', 23034), \
                patch.object(worker, 'LLAMA_PROC', None), \
                patch.object(worker, 'stop_backend_process'), \
                patch.object(worker.subprocess, 'Popen') as spawn, \
                patch.object(worker.urllib.request, 'urlopen') as health:
            spawn.return_value.poll.return_value = None
            health.return_value.status = 200
            self.assertTrue(worker.launch_llama_server(
                'fixture-server', 'model', 'mmproj', {}, 65536, mtp_mode='embedded'))
            cmd = spawn.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--spec-type') + 1], 'draft-mtp')
            self.assertEqual(cmd[cmd.index('--spec-draft-n-max') + 1], '3')
            self.assertEqual(cmd[cmd.index('-ctk') + 1], 'q8_0')
            self.assertEqual(worker.ACTIVE_MTP_MODE, 'embedded-mtp (depth=3)')
            self.assertIn('--no-mmproj-offload', cmd)

    def test_muse_bf16_and_max_q8_dflash2_flags(self):
        with patch.object(worker, 'MODE', 'muse'), \
                patch.object(worker, 'GPU_VRAM_MB', 98304), \
                patch.object(worker, 'LLAMA_PROC', None), \
                patch.object(worker, 'stop_backend_process'), \
                patch.object(worker.os.path, 'exists', return_value=True), \
                patch.object(worker.subprocess, 'Popen') as spawn, \
                patch.object(worker.urllib.request, 'urlopen') as health:
            spawn.return_value.poll.return_value = None
            health.return_value.status = 200
            self.assertTrue(worker.launch_llama_server(
                'fixture-server', 'muse-bf16.gguf', 'mmproj.gguf', {}, 1048576,
                mtp_mode='dflash2', mtp_path='dflash.gguf',
                lora_path='example-lora.gguf', lora_scale=1.1))
            cmd = spawn.call_args.args[0]
            self.assertEqual(cmd[cmd.index('-c') + 1], '1048576')
            self.assertEqual(cmd[cmd.index('-ctk') + 1], 'f16')
            self.assertEqual(cmd[cmd.index('--top-k') + 1], '64')
            self.assertEqual(cmd[cmd.index('--spec-type') + 1], 'draft-dflash2')
            self.assertEqual(cmd[cmd.index('--spec-draft-n-max') + 1], '15')
            self.assertEqual(cmd[cmd.index('--lora-scaled') + 1], 'example-lora.gguf:1.1')
            self.assertEqual(worker.ACTIVE_MTP_MODE, 'dflash2-q8_0 (n=15)')

        with patch.object(worker, 'MODE', 'max'), \
                patch.object(worker, 'GPU_VRAM_MB', 40960), \
                patch.object(worker, 'LLAMA_PROC', None), \
                patch.object(worker, 'stop_backend_process'), \
                patch.object(worker.os.path, 'exists', return_value=True), \
                patch.object(worker.subprocess, 'Popen') as spawn, \
                patch.object(worker.urllib.request, 'urlopen') as health:
            spawn.return_value.poll.return_value = None
            health.return_value.status = 200
            self.assertTrue(worker.launch_llama_server(
                'fixture-server', 'muse-q8.gguf', 'mmproj.gguf', {}, 262144,
                mtp_mode='dflash2', mtp_path='dflash.gguf'))
            cmd = spawn.call_args.args[0]
            self.assertEqual(cmd[cmd.index('-c') + 1], '262144')
            self.assertEqual(cmd[cmd.index('-ctk') + 1], 'q8_0')
            self.assertEqual(cmd[cmd.index('--spec-type') + 1], 'draft-dflash2')
            self.assertNotIn('--lora-scaled', cmd)


    def test_context_fallback_only_shrinks_and_never_publishes_a_launch_guess(self):
        self.assertEqual(worker.context_candidates(196608, 262144, 131072, 131072, 65536),
                         [196608, 131072, 65536])
        with patch.object(worker, 'ACTIVE_CTX_SIZE', None), patch.object(worker.urllib.request, 'urlopen') as get:
            get.return_value.__enter__.return_value.read.return_value = b'{"default_generation_settings":{"n_ctx":524288}}'
            self.assertIsNone(worker.live_context_size(False))
            get.assert_not_called()
            self.assertEqual(worker.live_context_size(True), 524288)
            self.assertIsNone(worker.live_context_size(False))
            self.assertEqual(worker.live_context_size(True), 524288)
            get.assert_called_once()
        with patch.object(worker.urllib.request, 'urlopen') as get:
            get.return_value.__enter__.return_value.read.side_effect = [b'{"n_ctx_train":1048576}', b'[{"n_ctx":98304}]']
            self.assertEqual(worker.backend_context_size(), 98304)
        with patch.object(worker.urllib.request, 'urlopen', side_effect=OSError()):
            self.assertIsNone(worker.backend_context_size())


if __name__ == '__main__':
    unittest.main()

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

import gateway
import llm_manager


class ColabPollingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.clock = 10000.0
        self.calls = 0
        self.mode = 'success'
        self.cancelled = False
        self.worker_status = None
        self.custom_usage_sc = None
        self.config = {
            'public_url': 'https://api.example/google-ultra/mcp',
            'metadata_url': 'https://api.example/metadata',
            'issuer': 'https://issuer.example', 'introspection_endpoint': 'https://issuer.example/introspect',
            'introspection_client_id': 'fixture', 'introspection_client_secret': 'fixture',
            'allowed_subjects': ['owner'], 'required_scope': 'google_ultra',
            'upstream_url': 'https://backend.example/mcp', 'relay_secret': 'fixture',
            'state_dir': str(self.directory), 'adc_path': str(self.directory / 'absent-adc'),
        }
        (self.directory / 'colab_gateway_usage_cache_v2.json').write_text(json.dumps({'bal': 7, 'ts': 9000}))
        # Hermetically isolate llm_manager from live host forwarder PID/state/alloc logs.
        self.mock_stop_forwarder = Mock()
        self.mock_start_forwarder = Mock()
        for p in (
            patch.object(llm_manager, 'ALLOC_LOG_PATH', self.directory / 'colab_alloc.jsonl'),
            patch.object(llm_manager, '_ALLOC_LOG_FALLBACK', self.directory / 'colab_alloc_fallback.jsonl'),
            patch.object(llm_manager, 'FORWARDER_PID_FILE', str(self.directory / 'colab_ssh_forwarder.pid')),
            patch.object(llm_manager, 'FORWARDER_LOG_FILE', str(self.directory / 'colab_ssh_forwarder.log')),
            patch.object(llm_manager, 'FORWARDER_STATE_FILE', str(self.directory / 'colab_ssh_forwarder_state.json')),
            patch.object(llm_manager, '_stop_ssh_forwarder', self.mock_stop_forwarder),
            patch.object(llm_manager, '_start_ssh_forwarder', self.mock_start_forwarder),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def backend(self, request):
        if str(request.url) == 'http://127.0.0.1:18088/colab-status' and self.worker_status is not None:
            return httpx.Response(200, json=self.worker_status)
        if str(request.url) == self.config['introspection_endpoint']:
            return httpx.Response(200, json={'active': True, 'iss': self.config['issuer'],
                'sub': 'owner', 'aud': self.config['public_url'], 'scope': 'google_ultra', 'exp': 100000})
        if str(request.url) == self.config['upstream_url']:
            self.assertEqual(json.loads(request.content)['params']['name'], 'colab_usage')
            self.calls += 1
            try:
                await asyncio.sleep(1 if self.mode == 'timeout' else 0.01)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            if self.custom_usage_sc is not None:
                return httpx.Response(200, json={'result': {'structuredContent': self.custom_usage_sc}})
            output = 'temporarily unavailable' if self.mode == 'failure' else f'Current balance: {self.calls} compute units'
            return httpx.Response(200, json={'result': {'structuredContent': {'stdout': output}}})
        return httpx.Response(404)

    async def run_client(self, callback):
        with patch.object(gateway.time, 'time', side_effect=lambda: self.clock):
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.backend)) as upstream:
                app = gateway.create_app(self.config, client=upstream)
                async with app.router.lifespan_context(app):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                        base_url='https://api.example', headers={'Authorization': 'Bearer fixture'}) as client:
                        await callback(client)

    async def test_five_minute_polls_get_refreshed_observation_without_extra_probe(self):
        async def check(client):
            first = (await client.get('/colab-monitor/status')).json()
            self.assertTrue(first['success'])
            self.assertFalse(first['stale'])
            self.assertEqual(first['lastSuccessAt'], 10000)
            self.clock += 300
            second = (await client.get('/colab-monitor/status')).json()
            self.assertTrue(second['success'])
            self.assertFalse(second['stale'])
            self.assertEqual(second['lastSuccessAt'], 10300)
            self.assertEqual(second['balance'], 2)
        await self.run_client(check)
        self.assertEqual(self.calls, 2)

    async def test_concurrent_stale_polls_share_one_refresh(self):
        async def check(client):
            replies = await asyncio.gather(*(client.get('/colab-monitor/status') for _ in range(8)))
            self.assertTrue(all(reply.json()['success'] for reply in replies))
            self.assertTrue(all(reply.json()['balance'] == 1 for reply in replies))
        await self.run_client(check)
        self.assertEqual(self.calls, 1)

    async def test_readiness_read_does_not_wait_for_stale_billing_refresh(self):
        self.mode = 'timeout'
        original = self.backend

        async def backend(request):
            if request.url.path == '/colab-status':
                return httpx.Response(200, json={'mode': 'flash', 'llama_ready': True})
            return await original(request)

        self.backend = backend
        async def check(client):
            body = (await asyncio.wait_for(client.get('/colab-monitor/status?readiness=1'), 0.5)).json()
            self.assertTrue(body['ready'])
            self.assertEqual(body['mode'], 'flash')
            self.assertEqual(body['state'], 'running')
        await self.run_client(check)
        self.assertEqual(self.calls, 0)

    async def test_failed_refresh_keeps_original_timestamp_and_stale_state(self):
        self.mode = 'failure'
        async def check(client):
            body = (await client.get('/colab-monitor/status')).json()
            self.assertFalse(body['success'])
            self.assertTrue(body['stale'])
            self.assertEqual(body['lastSuccessAt'], 9000)
            self.assertEqual(body['balance'], 7)
        await self.run_client(check)

    async def test_timeout_is_bounded_and_next_poll_can_recover(self):
        self.mode = 'timeout'
        async def check(client):
            with patch.object(gateway, 'COLAB_USAGE_REFRESH_TIMEOUT_SECONDS', 0.02):
                body = (await asyncio.wait_for(client.get('/colab-monitor/status'), 0.5)).json()
            self.assertTrue(body['stale'])
            self.assertEqual(body['lastSuccessAt'], 9000)
            self.assertTrue(self.cancelled)
            self.mode = 'success'
            recovered = (await client.get('/colab-monitor/status')).json()
            self.assertTrue(recovered['success'])
            self.assertEqual(recovered['lastSuccessAt'], 10000)
        await self.run_client(check)

    async def test_booting_anchors_monotonic_boot_started_at_across_polls(self):
        async def check(client):
            pwr = (await client.post('/colab-monitor/power', json={'action': 'flash'})).json()
            self.assertTrue(pwr['ok'])
            self.assertEqual(pwr['state'], 'booting')
            self.assertEqual(pwr['mode'], 'flash')
            self.assertEqual(pwr['bootStartedAt'], 10000.0)
            self.clock += 17.4
            st1 = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st1['state'], 'booting')
            self.assertEqual(st1['mode'], 'flash')
            self.assertEqual(st1['bootStartedAt'], 10000.0)
            self.assertEqual(st1['serverNow'], 10017.4)
            self.assertEqual(st1['bootElapsedSeconds'], 17)
            self.clock += 25.2
            st2 = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st2['bootStartedAt'], 10000.0)
            self.assertEqual(st2['bootElapsedSeconds'], 42)
        # grant monitor read + power scopes for this test
        orig_scope = self.config['required_scope']
        self.config['monitor_oauth'] = {
            'public_url': 'https://api.example/google-ultra/monitor',
            'client_id': 'fixture',
            'allowed_subjects': ['owner'],
        }
        orig_backend = self.backend
        async def monitor_backend(request):
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json={
                    'active': True, 'iss': self.config['issuer'], 'sub': 'owner',
                    'client_id': 'fixture',
                    'aud': 'https://api.example/google-ultra/monitor',
                    'scope': 'google_ultra_monitor_read google_ultra_monitor_power',
                    'exp': 100000,
                })
            if str(request.url) == self.config['upstream_url']:
                payload = json.loads(request.content)
                if payload['params']['name'] == 'colab_llm_start':
                    return httpx.Response(200, json={'result': {'structuredContent': {'ok': True}}})
            return await orig_backend(request)
        self.backend = monitor_backend
        try:
            await self.run_client(check)
        finally:
            self.backend = orig_backend
            self.config['required_scope'] = orig_scope

    async def test_recovery_uses_reload_clock_and_never_allocates_another_gpu(self):
        self.worker_status = {'llama_ready': True, 'mode': 'flash', 'gpu_name': 'G4 96GB', 'boot_started_at': 5000}
        async def check(client):
            self.assertEqual((await client.get('/colab-monitor/status')).json()['state'], 'running')
            self.worker_status.update(llama_ready=False, stage='recovering', recovery_started_at=9985)
            first = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(first['bootStage'], 'recovering')
            self.assertEqual(first['bootElapsedSeconds'], 15)
            self.clock += 10
            second = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(second['bootStartedAt'], 9985)
            self.assertEqual(second['bootElapsedSeconds'], 25)
            self.worker_status.update(llama_ready=True, stage='ready', recovery_started_at=0)
            self.assertEqual((await client.get('/colab-monitor/status')).json()['state'], 'running')
            self.worker_status.update(llama_ready=False, stage='recovering', recovery_started_at=10010)
            third = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(third['bootElapsedSeconds'], 0)
            self.assertEqual(third['bootStartedAt'], 10010)
        # The fixture only permits colab_usage upstream, never colab_llm_start.
        await self.run_client(check)

    async def test_legacy_recovery_without_timestamp_does_not_count_from_cold_boot(self):
        self.worker_status = {'llama_ready': False, 'mode': 'flash', 'stage': 'recovering', 'boot_started_at': 5000}
        async def check(client):
            first = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(first['bootStartedAt'], 10000)
            self.clock += 15
            second = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(second['bootElapsedSeconds'], 15)
        await self.run_client(check)

    async def test_colab_cycle_and_rollover_total_units(self):
        self.config['colab_total_units'] = 1000
        self.config['colab_cycle_anchor_iso'] = '2026-11-04T04:22:03Z'
        self.config['colab_grant_expiry_days'] = 90
        # Keep clock < mock introspection exp (100000) or test _compute_colab_cycle directly too
        cycle = gateway._compute_colab_cycle('2026-11-04T04:22:03Z', 90, 1794441600.0)
        self.assertEqual(cycle['cycleStartAt'], 1793766123)
        self.assertEqual(cycle['nextRefillAt'], 1796358123)
        self.assertEqual(cycle['expiresAt'], 1793766123 + 90 * 86400)
        self.config['colab_cycle_anchor_iso'] = '1970-01-01T01:00:00Z'
        self.clock = 10000.0
        self.calls = 1249  # next call returns balance=1250 (>1000 stacked rollover)
        async def check(client):
            st = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st['balance'], 1250.0)
            self.assertEqual(st['totalUnits'], 2000)
            self.assertEqual(st['usedUnits'], 750.0)
            self.assertEqual(st['cycleStartAt'], 3600)
            self.assertEqual(st['nextRefillAt'], 2682000)
            self.assertEqual(st['expiresAt'], 3600 + 90 * 86400)
            self.assertEqual(st['grantExpiryDays'], 90)
        await self.run_client(check)

    async def test_h100_burn_rate_and_capacity_503_error_propagation(self):
        # 1) Verify H100 80GB reports accurate H100 burn rate
        self.worker_status = {'llama_ready': True, 'mode': 'flash', 'gpu_name': 'H100 80GB'}
        async def check_h100(client):
            st = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st['state'], 'running')
            self.assertEqual(st['gpuName'], 'H100 80GB')
            self.assertEqual(st['burnRate'], 18.0)
            self.assertIsNone(st['lastError'])
        await self.run_client(check_h100)

        # 2) Verify failed background boot surfaces 503 error instead of silently resetting to stopped
        self.worker_status = None
        self.custom_usage_sc = None
        orig_backend = self.backend
        self.config['monitor_oauth'] = {
            'public_url': 'https://api.example/google-ultra/monitor',
            'client_id': 'fixture',
            'allowed_subjects': ['owner'],
        }
        async def fail503_backend(request):
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json={
                    'active': True, 'iss': self.config['issuer'], 'sub': 'owner',
                    'client_id': 'fixture',
                    'aud': 'https://api.example/google-ultra/monitor',
                    'scope': 'google_ultra_monitor_read google_ultra_monitor_power',
                    'exp': 100000,
                })
            if str(request.url) == self.config['upstream_url']:
                payload = json.loads(request.content)
                if payload['params']['name'] == 'colab_llm_start':
                    return httpx.Response(200, json={'result': {'structuredContent': {
                        'ok': False,
                        'step': 'colab_new',
                        'tried_gpus': ['G4', 'A100', 'H100'],
                        'error_code': 'COLAB_CAPACITY_503',
                        'error': 'Google Colab 当前缺卡 (503)，已依次尝试 G4 / A100 / H100 均满载，本次 0 扣费，请稍后重试。',
                    }}})
            return await orig_backend(request)
        self.backend = fail503_backend
        try:
            async def check_503(client):
                pwr = (await client.post('/colab-monitor/power', json={'action': 'flash'})).json()
                self.assertTrue(pwr['ok'])
                await asyncio.sleep(0.05)
                st = (await client.get('/colab-monitor/status')).json()
                self.assertEqual(st['state'], 'stopped')
                self.assertEqual(st['lastErrorCode'], 'COLAB_CAPACITY_503')
                self.assertIn('503', st['lastError'])
                self.assertEqual(st['lastErrorMode'], 'flash')
                rd = (await client.get('/colab-monitor/status?readiness=1')).json()
                self.assertEqual(rd['lastErrorCode'], 'COLAB_CAPACITY_503')
                await client.post('/colab-monitor/power', json={'action': 'stop'})
                st_cleared = (await client.get('/colab-monitor/status')).json()
                self.assertIsNone(st_cleared['lastError'])
            await self.run_client(check_503)
        finally:
            self.backend = orig_backend

    async def test_llm_manager_flash_fallback_order_g4_a100_h100_and_503_classification(self):
        import llm_manager
        seen_gpus = []
        async def fake_run_cmd(cmd, timeout=30, stdin_text=None):
            if 'usage' in cmd:
                return {'ok': True, 'stdout': 'Current balance: 769.23 compute units\nActive assignments: 0\n'}
            if 'sessions' in cmd:
                return {'ok': True, 'stdout': ''}
            if 'new' in cmd:
                g = cmd[cmd.index('--gpu') + 1]
                seen_gpus.append((g, '--high-mem' in cmd))
                return {'ok': False, 'stderr': 'HTTP 503 Service Unavailable'}
            return {'ok': True, 'stdout': ''}

        res = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'flash'})
        self.assertFalse(res['ok'])
        self.assertEqual(seen_gpus, [('G4', False), ('A100', True), ('H100', False)])
        self.assertEqual(res['tried_gpus'], ['G4', 'A100', 'H100'])
        self.assertEqual(res['error_code'], 'COLAB_CAPACITY_503')
        self.assertTrue(res['retryable'])
        self.assertEqual(res['retryable_gpus'], ['G4', 'A100', 'H100'])
        self.assertEqual(res['blocked_gpus'], [])
        self.assertEqual(len(res['attempts']), 3)
        self.assertIn('503', res['error'])

        # Pinning A100 in flash mode must strictly target A100 80GB (--high-mem), never A100_STD 40GB.
        seen_gpus.clear()
        res_pin = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'flash', 'gpu': 'A100'})
        self.assertFalse(res_pin['ok'])
        self.assertEqual(seen_gpus, [('A100', True)])
        self.assertEqual(res_pin['tried_gpus'], ['A100'])

        # Daily eco mode must strictly target L4 only (1.68 CU/h), never A100_STD (5.4 CU/h).
        seen_gpus.clear()
        res_daily = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'daily'})
        self.assertFalse(res_daily['ok'])
        self.assertEqual(seen_gpus, [('L4', False)])
        self.assertEqual(res_daily['tried_gpus'], ['L4'])

        # Max (27B Q8) strictly targets A100_STD 40GB (5.40 CU/h, 192K Q8_K_P).
        seen_gpus.clear()
        res_max = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'max'})
        self.assertFalse(res_max['ok'])
        self.assertEqual(seen_gpus, [('A100', False)])
        self.assertEqual(res_max['tried_gpus'], ['A100_STD'])

    async def test_llm_manager_distinguishes_412_usage_limit_from_503_and_respects_skip_gpus_and_stop(self):
        import llm_manager
        log_path = self.directory / 'alloc.jsonl'
        with patch.object(llm_manager, 'ALLOC_LOG_PATH', log_path):
            # 1) Colab 412 message contains "capacity" — must classify as 412 usage limit, NOT 503.
            async def run_412(cmd, timeout=30, stdin_text=None):
                if 'usage' in cmd:
                    return {'ok': True, 'stdout': 'Current balance: 769.23 compute units\nActive assignments: 0\n'}
                if 'sessions' in cmd:
                    return {'ok': True, 'stdout': ''}
                if 'new' in cmd:
                    return {
                        'ok': False,
                        'exit_code': 1,
                        'stderr': '[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit for the requested runtime.',
                    }
                return {'ok': True, 'stdout': ''}

            res412 = await llm_manager.start_colab_llm(run_412, {'mode': 'flash'})
            self.assertFalse(res412['ok'])
            self.assertEqual(res412['error_code'], 'COLAB_USAGE_LIMIT_412')
            self.assertFalse(res412['retryable'])
            self.assertEqual(res412['blocked_gpus'], ['G4', 'A100', 'H100'])
            self.assertIn('412', res412['error'])
            self.assertTrue(log_path.exists())
            logged = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            self.assertTrue(any(ev.get('category') == 'usage_limit_412' and ev.get('http_status') == 412 for ev in logged))

            # 2) Mixed round: G4=503, A100=timeout, H100=412 -> retryable on G4 & A100, H100 blocked.
            async def run_mixed(cmd, timeout=30, stdin_text=None):
                if 'usage' in cmd:
                    return {'ok': True, 'stdout': 'Active assignments: 0\n'}
                if 'sessions' in cmd:
                    return {'ok': True, 'stdout': ''}
                if 'new' in cmd:
                    g = cmd[cmd.index('--gpu') + 1]
                    if g == 'G4':
                        return {'ok': False, 'stderr': 'HTTP 503 Service Unavailable'}
                    if g == 'A100':
                        return {'ok': False, 'error': 'Command timed out after 95s'}
                    return {'ok': False, 'stderr': '[colab] Allocation refused (precondition failed). temporary usage or capacity limit'}
                return {'ok': True, 'stdout': ''}

            res_mix = await llm_manager.start_colab_llm(run_mixed, {'mode': 'flash'})
            self.assertFalse(res_mix['ok'])
            self.assertEqual(res_mix['error_code'], 'COLAB_CAPACITY_503')
            self.assertTrue(res_mix['retryable'])
            self.assertEqual(res_mix['retryable_gpus'], ['G4', 'A100'])
            self.assertEqual(res_mix['blocked_gpus'], ['H100'])
            self.assertEqual(res_mix['breakdown'], 'G4:503 / A100:超时 / H100:412')

            # 3) skip_gpus excludes H100 cleanly.
            seen_after_skip = []
            async def run_skip(cmd, timeout=30, stdin_text=None):
                if 'usage' in cmd:
                    return {'ok': True, 'stdout': 'Active assignments: 0\n'}
                if 'sessions' in cmd:
                    return {'ok': True, 'stdout': ''}
                if 'new' in cmd:
                    seen_after_skip.append(cmd[cmd.index('--gpu') + 1])
                    return {'ok': False, 'stderr': 'HTTP 503 Service Unavailable'}
                return {'ok': True, 'stdout': ''}

            res_skip = await llm_manager.start_colab_llm(run_skip, {'mode': 'flash', 'skip_gpus': ['H100'], 'round': 2})
            self.assertEqual(seen_after_skip, ['G4', 'A100'])
            self.assertEqual(res_skip['tried_gpus'], ['G4', 'A100'])

            # 4) stop_colab_llm during start aborts further GPU probes and stops any late-allocated session.
            stopped_sessions = []
            async def run_cancel_midflight(cmd, timeout=30, stdin_text=None):
                if 'usage' in cmd:
                    return {'ok': True, 'stdout': 'Active assignments: 0\n'}
                if 'sessions' in cmd:
                    return {'ok': True, 'stdout': ''}
                if 'stop' in cmd:
                    stopped_sessions.append(cmd)
                    return {'ok': True, 'stdout': 'stopped'}
                if 'new' in cmd:
                    await llm_manager.stop_colab_llm(run_skip)
                    return {'ok': True, 'stdout': 'allocated late'}
                return {'ok': True, 'stdout': ''}

            res_cancel = await llm_manager.start_colab_llm(run_cancel_midflight, {'mode': 'flash'})
            self.assertFalse(res_cancel['ok'])
            self.assertTrue(res_cancel.get('cancelled'))
            self.assertTrue(len(stopped_sessions) >= 1)

            # 5) Rich-boxed typer traceback (>1000 chars before exception tail) must still classify
            #    ColabRequestError(...: Service Unavailable) as 503 and ReadTimeout as timeout,
            #    and ignore traceback line numbers like :401 / :412 inside the box.
            rich_503 = (
                "╭───────────────────── Traceback (most recent call last) ──────────────────────╮\n"
                + ("│ /home/example/.local/lib/python3.12/site-packages/colab_cli/session.py:401 in new   │\n" * 12)
                + "╰──────────────────────────────────────────────────────────────────────────────╯\n"
                + "ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?accelerator=G4: Service Unavailable\n"
            )
            cat, code, retryable, snip = llm_manager._classify_single_attempt({'ok': False, 'stderr': rich_503})
            self.assertEqual((cat, code, retryable), ('capacity_503', 503, True))
            self.assertIn('Service Unavailable', snip)
            self.assertNotIn('Traceback (most recent call last)', snip)

            rich_timeout = (
                "╭───────────────────── Traceback (most recent call last) ──────────────────────╮\n"
                + ("│ /home/example/.local/lib/python3.12/site-packages/requests/adapters.py:412 in send  │\n" * 10)
                + "╰──────────────────────────────────────────────────────────────────────────────╯\n"
                + "requests.exceptions.ReadTimeout: HTTPSConnectionPool(host='colab.research.google.com', port=443): Read timed out. (read timeout=32.0)\n"
            )
            cat_t, code_t, retryable_t, snip_t = llm_manager._classify_single_attempt({'ok': False, 'stderr': rich_timeout})
            self.assertEqual((cat_t, code_t, retryable_t), ('timeout', None, True))
            self.assertIn('Read timed out', snip_t)

    async def test_gateway_gentle_queue_retries_503_skips_412_and_stops_on_pure_412_or_cancel(self):
        self.config['monitor_oauth'] = {
            'public_url': 'https://api.example/google-ultra/monitor',
            'client_id': 'fixture',
            'allowed_subjects': ['owner'],
        }
        start_calls = []
        stop_calls = 0
        scenario = {'name': 'succeed_round_3'}
        orig_backend = self.backend

        async def queue_backend(request):
            nonlocal stop_calls
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json={
                    'active': True, 'iss': self.config['issuer'], 'sub': 'owner',
                    'client_id': 'fixture',
                    'aud': 'https://api.example/google-ultra/monitor',
                    'scope': 'google_ultra_monitor_read google_ultra_monitor_power',
                    'exp': 100000,
                })
            if str(request.url) == self.config['upstream_url']:
                payload = json.loads(request.content)
                tname = payload['params']['name']
                targs = payload['params'].get('arguments') or {}
                if tname == 'colab_llm_stop':
                    stop_calls += 1
                    return httpx.Response(200, json={'result': {'structuredContent': {'ok': True}}})
                if tname == 'colab_llm_start':
                    start_calls.append(dict(targs))
                    n = len(start_calls)
                    if scenario['name'] == 'succeed_round_3':
                        if n == 1:
                            return httpx.Response(200, json={'result': {'structuredContent': {
                                'ok': False, 'error_code': 'COLAB_CAPACITY_503',
                                'error': '503 full', 'retryable': True,
                                'retryable_gpus': ['G4', 'A100'], 'blocked_gpus': ['H100'],
                                'breakdown': 'G4:503 / A100:503 / H100:412',
                                'attempts': [
                                    {'gpu': 'G4', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.2, 'snippet': '503'},
                                    {'gpu': 'A100', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.1, 'snippet': '503'},
                                    {'gpu': 'H100', 'category': 'usage_limit_412', 'http_status': 412, 'elapsed_sec': 0.5, 'snippet': '412'},
                                ],
                            }}})
                        if n == 2:
                            return httpx.Response(200, json={'result': {'structuredContent': {
                                'ok': False, 'error_code': 'COLAB_CAPACITY_503',
                                'error': '503 full', 'retryable': True,
                                'retryable_gpus': ['G4', 'A100'], 'blocked_gpus': [],
                                'breakdown': 'G4:503 / A100:503',
                                'attempts': [
                                    {'gpu': 'G4', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.0, 'snippet': '503'},
                                    {'gpu': 'A100', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.0, 'snippet': '503'},
                                ],
                            }}})
                        return httpx.Response(200, json={'result': {'structuredContent': {'ok': True, 'gpu': 'A100'}}})
                    if scenario['name'] == 'pure_412':
                        return httpx.Response(200, json={'result': {'structuredContent': {
                            'ok': False, 'error_code': 'COLAB_USAGE_LIMIT_412',
                            'error': 'Google Colab 触发动态限流冷却 (412)', 'retryable': False,
                            'retryable_gpus': [], 'blocked_gpus': ['G4', 'A100', 'H100'],
                            'breakdown': 'G4:412 / A100:412 / H100:412',
                            'attempts': [
                                {'gpu': 'G4', 'category': 'usage_limit_412', 'http_status': 412, 'elapsed_sec': 0.4, 'snippet': 'precondition failed'},
                            ],
                        }}})
                    if scenario['name'] == 'exhaust_503':
                        return httpx.Response(200, json={'result': {'structuredContent': {
                            'ok': False, 'error_code': 'COLAB_CAPACITY_503',
                            'error': '503 full', 'retryable': True,
                            'retryable_gpus': ['G4', 'A100', 'H100'], 'blocked_gpus': [],
                            'breakdown': 'G4:503 / A100:503 / H100:503',
                            'attempts': [
                                {'gpu': 'G4', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.0, 'snippet': '503'},
                                {'gpu': 'A100', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.0, 'snippet': '503'},
                                {'gpu': 'H100', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.0, 'snippet': '503'},
                            ],
                        }}})
                    if scenario['name'] == 'cancel_during_queue':
                        return httpx.Response(200, json={'result': {'structuredContent': {
                            'ok': False, 'error_code': 'COLAB_CAPACITY_503',
                            'error': '503 full', 'retryable': True,
                            'retryable_gpus': ['G4'], 'blocked_gpus': [],
                            'breakdown': 'G4:503',
                            'attempts': [{'gpu': 'G4', 'category': 'capacity_503', 'http_status': 503, 'elapsed_sec': 1.0, 'snippet': '503'}],
                        }}})
            return await orig_backend(request)

        self.backend = queue_backend
        try:
            with patch.object(gateway, 'COLAB_ALLOC_MAX_ROUNDS', 3), \
                 patch.object(gateway, 'COLAB_ALLOC_MAX_WAIT_SECONDS', 300.0), \
                 patch.object(gateway, 'COLAB_ALLOC_RETRY_INTERVAL_SECONDS', 0.02):
                # Case 1: Round 1 hits G4:503/A100:503/H100:412 -> Round 2 skips H100 -> Round 3 allocates A100.
                async def check_succeed(client):
                    pwr = (await client.post('/colab-monitor/power', json={'action': 'flash'})).json()
                    self.assertTrue(pwr['ok'])
                    await asyncio.sleep(0.12)
                    st = (await client.get('/colab-monitor/status')).json()
                    self.assertEqual(st['state'], 'booting')
                    self.assertEqual(st['gpuName'], 'A100 80GB')
                    self.assertIsNone(st['lastError'])
                await self.run_client(check_succeed)
                self.assertEqual(len(start_calls), 3)
                self.assertNotIn('skip_gpus', start_calls[0])
                self.assertEqual(start_calls[1].get('skip_gpus'), ['H100'])
                self.assertEqual(start_calls[2].get('skip_gpus'), ['H100'])

                # Case 2: Pure 412 stops immediately on Round 1 without hammering.
                start_calls.clear()
                scenario['name'] = 'pure_412'
                async def check_412(client):
                    await client.post('/colab-monitor/power', json={'action': 'flash'})
                    await asyncio.sleep(0.08)
                    st = (await client.get('/colab-monitor/status')).json()
                    self.assertEqual(st['state'], 'stopped')
                    self.assertEqual(st['lastErrorCode'], 'COLAB_USAGE_LIMIT_412')
                    self.assertIn('412', st['lastError'])
                    self.assertTrue(st['lastAttempts'])
                await self.run_client(check_412)
                self.assertEqual(len(start_calls), 1)

                # Case 3: Exhausting all 3 rounds on 503 reports round count & breakdown.
                start_calls.clear()
                scenario['name'] = 'exhaust_503'
                async def check_exhaust(client):
                    await client.post('/colab-monitor/power', json={'action': 'flash'})
                    await asyncio.sleep(0.15)
                    st = (await client.get('/colab-monitor/status')).json()
                    self.assertEqual(st['state'], 'stopped')
                    self.assertEqual(st['lastErrorCode'], 'COLAB_CAPACITY_503')
                    self.assertIn('3 轮', st['lastError'])
                    self.assertIn('G4:503 / A100:503 / H100:503', st['lastError'])
                await self.run_client(check_exhaust)
                self.assertEqual(len(start_calls), 3)

            # Case 4: User clicks stop during 20s queue sleep -> immediate cancel, zero extra rounds, no error.
            start_calls.clear()
            stop_calls = 0
            scenario['name'] = 'cancel_during_queue'
            with patch.object(gateway, 'COLAB_ALLOC_MAX_ROUNDS', 6), \
                 patch.object(gateway, 'COLAB_ALLOC_RETRY_INTERVAL_SECONDS', 5.0):
                async def check_cancel(client):
                    await client.post('/colab-monitor/power', json={'action': 'flash'})
                    await asyncio.sleep(0.05)
                    mid = (await client.get('/colab-monitor/status')).json()
                    self.assertEqual(mid['state'], 'booting')
                    self.assertEqual(mid['bootStage'], 'queuing')
                    self.assertEqual(mid['queueRound'], 1)
                    self.assertEqual(mid['queueMaxRounds'], 6)
                    await client.post('/colab-monitor/power', json={'action': 'stop'})
                    await asyncio.sleep(0.05)
                    after = (await client.get('/colab-monitor/status')).json()
                    self.assertEqual(after['state'], 'stopped')
                    self.assertIsNone(after['lastError'])
                await self.run_client(check_cancel)
                self.assertEqual(len(start_calls), 1)
                self.assertGreaterEqual(stop_calls, 1)
        finally:
            self.backend = orig_backend

    async def test_daily_on_a100_40gb_reports_actual_gpu_burn_rate_and_model_file(self):
        self.worker_status = {
            'llama_ready': True,
            'mode': 'daily',
            'gpu_name': 'A100 40GB',
            'model': 'Qwen3-8B-Q4_K_M.gguf',
            'kv_cache': 'k=q8_0,v=q8_0',
            'mtp': 'embedded-mtp (depth=3)',
        }
        async def check(client):
            st = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st['state'], 'running')
            self.assertEqual(st['burnRate'], 5.4)
            self.assertEqual(st['burnRateSource'], 'estimate')
            self.assertEqual(st['modelFile'], 'Qwen3-8B-Q4_K_M.gguf')
            self.assertEqual(st['mtp'], 'embedded-mtp (depth=3)')
            self.assertEqual(st['maxHoursLeft'], round(st['balance'] / 5.4, 1))
            self.assertEqual(st['a100HoursLeft'], round(st['balance'] / 13.1, 1))
            self.assertEqual(st['gpuRates']['A100'], 13.1)
        await self.run_client(check)

    async def test_live_colab_usage_rate_calibrates_gpu_burn_rate_and_hours(self):
        self.custom_usage_sc = {
            'stdout': 'Current balance: 1690.44 compute units\nUsage rate: 13.45/hr\nActive assignments: 1',
            'official_active_runtimes': [
                {'runtimeSpec': {'accelerator': 'A100', 'shape': 'SHAPE_HIGHMEM', 'variant': 'VARIANT_GPU'}}
            ],
        }
        self.worker_status = {
            'llama_ready': True,
            'mode': 'flash',
            'gpu_name': 'A100 80GB',
            'model': 'Qwen3-4B-Q5_K_M.gguf',
        }
        async def check(client):
            st = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st['state'], 'running')
            self.assertEqual(st['gpuName'], 'A100 80GB')
            self.assertEqual(st['burnRate'], 13.45)
            self.assertEqual(st['burnRateSource'], 'live')
            self.assertEqual(st['a100HoursLeft'], round(1690.44 / 13.45, 1))
            self.assertEqual(st['gpuRates']['A100'], 13.45)
        await self.run_client(check)
        saved = json.loads((self.directory / 'colab_gateway_usage_cache_v2.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['observed_rates']['A100'], 13.45)
        self.assertEqual(saved['live_burn_rate'], 13.45)

    async def test_gateway_surfaces_forwarder_tunnel_failure_instead_of_hanging_in_booting(self):
        (self.directory / 'colab_gateway_boot_state.json').write_text(json.dumps({
            'mode': 'flash',
            'started_at': 9900.0,
            'until': 11000.0,
            'manual_stopped': False,
            'stage': 'allocating',
            'allocated_gpu': 'G4',
            'message': '已分配 G4 96GB 实例，正在启动模型服务…',
        }))
        (self.directory / 'colab_ssh_forwarder_state.json').write_text(json.dumps({
            'ok': False,
            'error_code': 'COLAB_SSH_TUNNEL_FAILED',
            'error': 'Colab SSH 隧道建立失败（已自动释放实例止损）：HTTP 403 Forbidden',
            'detail': 'HTTP 403 Forbidden',
            'ts': 9950.0,
        }))
        async def check(client):
            st = (await client.get('/colab-monitor/status')).json()
            self.assertEqual(st['state'], 'stopped')
            self.assertEqual(st['lastErrorCode'], 'COLAB_SSH_TUNNEL_FAILED')
            self.assertIn('403', st['lastError'])
        await self.run_client(check)

    async def test_start_colab_llm_reattaches_tunnel_for_live_same_mode_runtime_without_stopping(self):
        cmds = []
        async def fake_run_cmd(cmd, timeout=30, stdin_text=None):
            cmds.append(cmd)
            if 'usage' in cmd:
                return {'ok': True, 'stdout': 'Current balance: 1688.23 compute units\nUsage rate: 13.10/hr\nActive assignments: 1\n'}
            if 'sessions' in cmd:
                return {'ok': True, 'stdout': '[gguf-llm] A100 running\n'}
            if 'exec' in cmd:
                return {
                    'ok': True,
                    'stdout': json.dumps({
                        'ok': True,
                        'llama_ready': True,
                        'stage': 'ready',
                        'mode': 'flash',
                        'gpu_name': 'NVIDIA A100-SXM4-80GB',
                        'model': 'Qwen3-4B-Q5_K_M.gguf',
                    }) + '\n',
                }
            raise AssertionError(f'Unexpected command during live reattach: {cmd}')

        changed = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'flash', 'ctx_size': 131072})
        self.assertFalse(changed['ok'])
        self.assertEqual(changed['step'], 'ctx_size')
        res = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'flash'})
        self.assertTrue(res['ok'])
        self.assertTrue(res.get('reattached'))
        self.assertEqual(res['gpu'], 'A100')
        self.assertEqual(res['mode'], 'flash')
        self.mock_start_forwarder.assert_called_once_with(llm_manager.SESSION_NAME)
        self.mock_stop_forwarder.assert_not_called()
        self.assertFalse(any('stop' in c or 'new' in c for c in cmds))

    async def test_start_colab_llm_stops_and_recreates_when_mode_or_pinned_gpu_differs(self):
        cmds = []
        session_alive = {'value': True}
        async def fake_run_cmd(cmd, timeout=30, stdin_text=None):
            cmds.append(cmd)
            if 'usage' in cmd:
                return {'ok': True, 'stdout': 'Current balance: 1688.23 compute units\nActive assignments: 1\n'}
            if 'sessions' in cmd:
                return {'ok': True, 'stdout': '[gguf-llm] A100 running\n' if session_alive['value'] else ''}
            if 'exec' in cmd:
                return {
                    'ok': True,
                    'stdout': json.dumps({
                        'ok': True,
                        'llama_ready': True,
                        'stage': 'ready',
                        'mode': 'flash',
                        'gpu_name': 'NVIDIA A100-SXM4-80GB',
                    }) + '\n',
                }
            if 'stop' in cmd:
                session_alive['value'] = False
                return {'ok': True, 'stdout': 'stopped'}
            if 'new' in cmd:
                return {'ok': False, 'stderr': 'HTTP 503 Service Unavailable'}
            return {'ok': True, 'stdout': ''}

        # Case 1: switching mode (flash -> daily) must stop existing runtime before allocating.
        res_mode = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'daily'})
        self.assertFalse(res_mode['ok'])
        self.assertEqual(res_mode['error_code'], 'COLAB_CAPACITY_503')
        self.assertTrue(any('stop' in c for c in cmds))
        self.assertTrue(any('new' in c and 'L4' in c for c in cmds))
        self.mock_start_forwarder.assert_not_called()

        # Case 2: same mode (flash) but explicitly pinned to G4 while live is A100 -> must stop and try G4.
        cmds.clear()
        session_alive['value'] = True
        res_gpu = await llm_manager.start_colab_llm(fake_run_cmd, {'mode': 'flash', 'gpu': 'G4'})
        self.assertFalse(res_gpu['ok'])
        self.assertEqual(res_gpu['error_code'], 'COLAB_CAPACITY_503')
        self.assertTrue(any('stop' in c for c in cmds))
        self.assertTrue(any('new' in c and 'G4' in c for c in cmds))
        self.mock_start_forwarder.assert_not_called()

    async def test_gateway_queue_runs_until_allocated_without_round_or_time_cap(self):
        self.assertEqual(gateway.COLAB_ALLOC_MAX_ROUNDS, 0)
        self.assertEqual(gateway.COLAB_ALLOC_MAX_WAIT_SECONDS, 0.0)
        self.config['monitor_oauth'] = {
            'public_url': 'https://api.example/google-ultra/monitor',
            'client_id': 'fixture',
            'allowed_subjects': ['owner'],
        }
        orig_backend = self.backend
        rounds_seen = []

        async def unlimited_backend(request):
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json={
                    'active': True, 'iss': self.config['issuer'], 'sub': 'owner',
                    'client_id': 'fixture',
                    'aud': 'https://api.example/google-ultra/monitor',
                    'scope': 'google_ultra_monitor_read google_ultra_monitor_power',
                    'exp': 100000,
                })
            if str(request.url) == self.config['upstream_url']:
                payload = json.loads(request.content)
                if payload['params']['name'] == 'colab_llm_start':
                    args = payload['params'].get('arguments') or {}
                    rnum = int(args.get('round') or 1)
                    rounds_seen.append(rnum)
                    # Advance simulated clock by 125s per round (15 rounds = 1875s > old 12 rounds & 900s caps).
                    self.clock += 125.0
                    if rnum < 15:
                        return httpx.Response(200, json={'result': {'structuredContent': {
                            'ok': False,
                            'step': 'colab_new',
                            'tried_gpus': ['G4', 'A100', 'H100'],
                            'error_code': 'COLAB_CAPACITY_503',
                            'error': '503',
                            'retryable': True,
                            'retryable_gpus': ['G4', 'A100', 'H100'],
                            'blocked_gpus': [],
                            'breakdown': 'G4:503 / A100:503 / H100:503',
                        }}})
                    return httpx.Response(200, json={'result': {'structuredContent': {
                        'ok': True,
                        'gpu': 'A100',
                        'mode': 'flash',
                    }}})
            return await orig_backend(request)

        self.backend = unlimited_backend
        try:
            with patch.object(gateway, 'COLAB_ALLOC_RETRY_INTERVAL_SECONDS', 0.0):
                async def check(client):
                    pwr = (await client.post('/colab-monitor/power', json={'action': 'flash'})).json()
                    self.assertTrue(pwr['ok'])
                    for _ in range(100):
                        rd = (await client.get('/colab-monitor/status?readiness=1')).json()
                        if rd.get('gpuName') == 'A100 80GB':
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual(rounds_seen, list(range(1, 16)))
                    rd = (await client.get('/colab-monitor/status?readiness=1')).json()
                    self.assertEqual(rd['state'], 'booting')
                    self.assertEqual(rd['gpuName'], 'A100 80GB')
                    self.assertIsNone(rd['queueMaxRounds'])
                    self.assertIsNotNone(rd['bootStartedAt'])
                await self.run_client(check)
        finally:
            self.backend = orig_backend

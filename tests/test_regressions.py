import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gateway
import llm_manager
import server


class RegressionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        adc = self.directory / 'adc.json'
        adc.write_text(json.dumps({'client_id': 'fixture', 'client_secret': 'fixture', 'refresh_token': 'fixture'}))
        self.cfg = {'public_url': 'https://api.example.com/google-ultra/mcp',
            'metadata_url': 'https://api.example.com/.well-known/oauth-protected-resource/google-ultra/mcp',
            'issuer': 'https://issuer.example.com', 'introspection_endpoint': 'https://issuer.example.com/introspect',
            'introspection_client_id': 'fixture', 'introspection_client_secret': 'fixture',
            'allowed_subjects': ['owner'], 'required_scope': 'google_ultra',
            'upstream_url': 'https://backend.example.com/mcp', 'relay_secret': 'fixture',
            'state_dir': str(self.directory), 'adc_path': str(adc)}
        self.valid = {'active': True, 'iss': self.cfg['issuer'], 'sub': 'owner',
            'aud': self.cfg['public_url'], 'scope': 'google_ultra', 'exp': time.time() + 300}
        self.calls = []

    def handler(self, request):
        self.calls.append(request)
        if str(request.url) == self.cfg['introspection_endpoint']:
            return httpx.Response(200, json=self.valid)
        if 'oauth2.googleapis.com/token' in str(request.url):
            return httpx.Response(200, json={'access_token': 'fixture-access'})
        return httpx.Response(404)

    async def test_all_non_mcp_paths_require_auth_before_side_effects(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as backend:
            app = gateway.create_app(self.cfg, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                for method, path in [('GET', '/colab-v1/models'), ('POST', '/colab-v1/chat/completions'),
                    ('GET', '/colab-monitor/status'), ('POST', '/colab-monitor/power'), ('GET', '/gcloud-monitor/status')]:
                    with self.subTest(path=path):
                        response = await client.request(method, path, json={'action': 'max'})
                        self.assertEqual(response.status_code, 401)
            self.assertEqual(self.calls, [])

    async def test_unknown_gcloud_status_never_invokes_windows_subprocess_and_reports_stale(self):
        subproc_mock = AsyncMock(side_effect=AssertionError('Must not invoke external Windows scraper'))
        with patch.object(gateway.asyncio, 'create_subprocess_exec', new=subproc_mock):
            async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as backend:
                app = gateway.create_app(self.cfg, client=backend)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                    response = await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})
                    await asyncio.sleep(0.02)
                    second = await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})
        subproc_mock.assert_not_called()
        for body in (response.json(), second.json()):
            self.assertFalse(body['success'])
            self.assertTrue(body['stale'])
            self.assertEqual(body['source'], 'official_gcp_api_bigquery')
            self.assertIsNone(body['remainingCredit'])
            self.assertIsNone(body['_lastUpdated'])
            self.assertIsNone(body['activeVms'])

    async def test_cached_zero_vm_count_and_bigquery_metrics_are_preserved(self):
        timestamp = time.time() - 30
        (self.directory / 'gcloud_gateway_official_v4.json').write_text(json.dumps({
            'gross_cost': 12.5, 'credits_applied': 12.5, 'net_cost': 0.0,
            'today_gross_cost': 1.25, 'today_credits_applied': 1.25, 'today_net_cost': 0.0,
            'total_gross_cost': 40.0, 'total_credits_applied': 38.5, 'total_net_cost': 1.5,
            'bq_dataset': 'billing_export', 'bq_table': 'proj.billing_export.gcp_billing_export_v1_01AA21',
            'bq_ready': True, 'bq_has_data': True, 'bq_row_count': 42, 'bq_month_row_count': 18,
            'bq_services': [{'service': 'Vertex AI', 'gross': 10.0, 'credits': 10.0, 'net': 0.0}],
            'bq_credits': [{'name': 'Free Trial', 'amount': 12.5}],
            'invoice_month': '2026-12', 'active_vms': 0,
            'official_ts': timestamp, 'compute_ts': timestamp, 'attempt_ts': time.time(),
            'official_error': None, 'compute_error': None}))
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as backend:
            app = gateway.create_app(self.cfg, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                body = (await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})).json()
        self.assertEqual(body['activeVms'], 0)
        self.assertEqual(body['grossCost'], 12.5)
        self.assertEqual(body['creditsApplied'], 12.5)
        self.assertEqual(body['netCost'], 0.0)
        self.assertEqual(body['todayGrossCost'], 1.25)
        self.assertEqual(body['totalCreditsApplied'], 38.5)
        self.assertTrue(body['bqReady'])
        self.assertTrue(body['bqHasData'])
        self.assertEqual(body['bqRowCount'], 42)
        self.assertEqual(body['bqServices'][0]['service'], 'Vertex AI')
        self.assertEqual(body['lastSuccessAt'], timestamp)
        self.assertTrue(body['success'])

    async def test_bigquery_empty_table_reports_awaiting_rows_without_fake_zero(self):
        timestamp = time.time() - 30
        (self.directory / 'gcloud_gateway_official_v4.json').write_text(json.dumps({
            'gross_cost': None, 'credits_applied': None, 'net_cost': None,
            'bq_dataset': 'billing_export', 'bq_table': 'proj.billing_export.gcp_billing_export_v1_01AA21',
            'bq_ready': True, 'bq_has_data': False, 'bq_row_count': 0, 'bq_month_row_count': 0,
            'invoice_month': '2026-12', 'active_vms': 2,
            'official_ts': timestamp, 'compute_ts': timestamp, 'attempt_ts': time.time(),
            'official_error': None, 'compute_error': None}))
        async with httpx.AsyncClient(transport=httpx.MockTransport(self.handler)) as backend:
            app = gateway.create_app(self.cfg, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                body = (await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})).json()
        self.assertTrue(body['success'])
        self.assertTrue(body['bqReady'])
        self.assertFalse(body['bqHasData'])
        self.assertEqual(body['bqRowCount'], 0)
        self.assertIsNone(body['grossCost'])
        self.assertIsNone(body['creditsApplied'])
        self.assertIsNone(body['netCost'])
        self.assertEqual(body['bqServices'], [])

    async def test_failed_drive_auth_stops_before_allocation_and_hides_details(self):
        run = AsyncMock()
        failed = AsyncMock(side_effect=RuntimeError("sensitive-detail"))
        with patch.object(llm_manager, "_mint_short_lived_drive_token_async", failed):
            result = await llm_manager.sync_models_to_drive(run)
        self.assertFalse(result["ok"])
        self.assertEqual(result["step"], "mint_drive_token")
        self.assertIn("RuntimeError", result["error"])
        self.assertNotIn("sensitive-detail", json.dumps(result))
        run.assert_not_awaited()

    async def test_failed_drive_worker_launch_is_not_success_and_releases_session(self):
        run = AsyncMock(side_effect=[{'ok': True}, {'ok': True}, {'ok': False, 'stderr': 'failed'}, {'ok': True}])
        fake_tok = {'access_token': 'short-lived-access', 'expires_at': time.time() + 3600}
        with patch.object(llm_manager, '_mint_short_lived_drive_token_async', AsyncMock(return_value=fake_tok)), \
                patch.object(llm_manager.Path, 'read_bytes', return_value=b'fixture'):
            result = await llm_manager.sync_models_to_drive(run)
        self.assertFalse(result['ok'])
        self.assertTrue(result['cleanup']['ok'])
        self.assertEqual(run.await_args_list[-1].args[0], ['colab', '--auth', 'adc', 'stop', '-s', 'gguf-drive-sync'])
        exec_stdin = run.await_args_list[2].kwargs['stdin_text']
        compile(exec_stdin, '<drive-launch>', 'exec')
        self.assertIn('/tmp/colab_drive_token.json', exec_stdin)
        self.assertNotIn("open(os.path.expanduser('~/.colab_adc.json')", exec_stdin)
        self.assertNotIn('refresh_token', exec_stdin)

    async def test_drive_sync_token_renewer_renews_then_stops_when_session_ends(self):
        run = AsyncMock(side_effect=[
            {'ok': True, 'stdout': 'gguf-drive-sync  running'},
            {'ok': True, 'stdout': 'Drive token renewed.'},
            {'ok': True, 'stdout': 'No active sessions'},
        ])
        fake_tok = {'access_token': 'renewed-short-lived', 'expires_at': time.time() + 3600}
        with patch.object(llm_manager, '_mint_short_lived_drive_token_async', AsyncMock(return_value=fake_tok)):
            task = llm_manager._start_drive_token_renewer(run, interval_sec=0.005, max_rounds=4)
            await asyncio.wait_for(task, timeout=2.0)
        self.assertEqual(run.await_count, 3)
        self.assertEqual(run.await_args_list[1].args[0], ['colab', '--auth', 'adc', 'exec', '-s', 'gguf-drive-sync'])
        self.assertIn('/tmp/colab_drive_token.json', run.await_args_list[1].kwargs['stdin_text'])

    async def test_gateway_direct_loopback_without_relay_secret(self):
        cfg = dict(self.cfg, upstream_url='http://127.0.0.1:18930/mcp', relay_secret='')
        seen_headers = {}
        def direct_handler(request):
            if str(request.url) == cfg['upstream_url']:
                seen_headers.update(dict(request.headers))
                return httpx.Response(200, json={'jsonrpc': '2.0', 'id': 1, 'result': {'ok': True}})
            return self.handler(request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(direct_handler)) as backend:
            app = gateway.create_app(cfg, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                resp = await client.post('/google-ultra/mcp', headers={'Authorization': 'Bearer fixture'}, json={'jsonrpc': '2.0', 'id': 1, 'method': 'ping'})
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn('x-playwright-relay-secret', {k.lower() for k in seen_headers})

    async def test_transport_rejects_non_sse_get_invalid_version_and_origin(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://localhost') as client:
            self.assertEqual((await client.get('/mcp')).status_code, 405)
            self.assertEqual((await client.delete('/mcp')).status_code, 405)
            self.assertEqual((await client.post('/mcp', headers={'MCP-Protocol-Version': '9999'}, json={})).status_code, 400)
            self.assertEqual((await client.post('/mcp', headers={'Origin': 'https://evil.example'}, json={})).status_code, 403)

    async def test_stateless_initialization_does_not_issue_fake_session(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://localhost') as client:
            result = await client.post('/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-11-25'}})
            self.assertEqual(result.status_code, 200)
            self.assertNotIn('mcp-session-id', result.headers)
            batch = await client.post('/mcp', json=[{'jsonrpc': '2.0', 'id': 2, 'method': 'ping'}])
            self.assertEqual(batch.status_code, 400)

    async def test_inflight_gcloud_refresh_does_not_poison_cached_observation(self):
        timestamp = time.time() - 200
        (self.directory / 'gcloud_gateway_official_v4.json').write_text(json.dumps({
            'gross_cost': 24.5, 'credits_applied': 24.5, 'net_cost': 0.0,
            'bq_dataset': 'billing_export', 'bq_ready': True, 'bq_has_data': True, 'bq_row_count': 10, 'active_vms': 2,
            'official_ts': timestamp, 'compute_ts': timestamp, 'attempt_ts': timestamp,
            'official_error': None, 'compute_error': None}))
        gate = asyncio.Event()
        async def slow_handler(request):
            if 'oauth2.googleapis.com/token' in str(request.url):
                await gate.wait()
                return httpx.Response(200, json={'access_token': 'fixture-access'})
            return self.handler(request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as backend:
            app = gateway.create_app(self.cfg, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                first = (await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})).json()
                await asyncio.sleep(0.02)
                during = (await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})).json()
                gate.set()
                await asyncio.sleep(0.02)
        self.assertTrue(first['success'])
        self.assertFalse(first['stale'])
        self.assertTrue(during['success'])
        self.assertFalse(during['stale'])
        self.assertEqual(during['grossCost'], 24.5)
        self.assertEqual(during['creditsApplied'], 24.5)
        self.assertEqual(during['netCost'], 0.0)

    async def test_bigquery_live_parse_populated_and_empty_tables(self):
        for empty in (True, False):
            with self.subTest(empty=empty):
                temp = tempfile.TemporaryDirectory()
                self.addCleanup(temp.cleanup)
                cfg = {**self.cfg, 'state_dir': temp.name, 'billing_account': '01AA21-TEST'}
                bq_queries = []
                def mock_gcp(request):
                    url = str(request.url)
                    if url == cfg['introspection_endpoint']:
                        return httpx.Response(200, json=self.valid)
                    if 'oauth2.googleapis.com/token' in url:
                        return httpx.Response(200, json={'access_token': 'fixture-access'})
                    if 'cloudbilling.googleapis.com/v1/billingAccounts/' in url:
                        return httpx.Response(200, json={'name': 'billingAccounts/01AA21-TEST', 'displayName': 'My Billing', 'open': True})
                    if 'compute.googleapis.com/' in url:
                        return httpx.Response(200, json={'items': {'zones/us-west1-a': {'instances': [
                            {'name': 'vm-1', 'status': 'RUNNING', 'zone': 'zones/us-west1-a', 'machineType': 'machineTypes/e2-micro'}
                        ]}}})
                    if url.endswith('/datasets'):
                        return httpx.Response(200, json={'datasets': [{'datasetReference': {'datasetId': 'billing_export'}}]})
                    if url.endswith('/datasets/billing_export/tables'):
                        return httpx.Response(200, json={'tables': [{'tableReference': {'tableId': 'gcp_billing_export_v1_01AA21_TEST'}}]})
                    if url.endswith('/queries'):
                        sql = json.loads(request.content)['query']
                        bq_queries.append(sql)
                        if 'COUNT(*) AS total_rows' in sql:
                            if empty:
                                return httpx.Response(200, json={'rows': [{'f': [
                                    {'v': '0'}, {'v': '0'}, {'v': '0.0'}, {'v': '0.0'},
                                    {'v': '0.0'}, {'v': '0.0'}, {'v': '0.0'}, {'v': '0.0'},
                                    {'v': 'USD'}, {'v': '2026-12'}, {'v': None}, {'v': None},
                                ]}]})
                            return httpx.Response(200, json={'rows': [{'f': [
                                {'v': '55'}, {'v': '20'}, {'v': '18.40'}, {'v': '-17.10'},
                                {'v': '2.35'}, {'v': '-2.35'}, {'v': '42.80'}, {'v': '-40.20'},
                                {'v': 'USD'}, {'v': '2026-12'}, {'v': '2026-12-03T03:30:00Z'}, {'v': '2026-12-01T00:00:00Z'},
                            ]}]})
                        if 'AS service_name' in sql:
                            return httpx.Response(200, json={'rows': [
                                {'f': [{'v': 'Vertex AI'}, {'v': '14.20'}, {'v': '14.20'}, {'v': '0.00'}]},
                                {'f': [{'v': 'Compute Engine'}, {'v': '4.20'}, {'v': '2.90'}, {'v': '1.30'}]},
                            ]})
                        if 'UNNEST(credits) AS c' in sql:
                            return httpx.Response(200, json={'rows': [
                                {'f': [{'v': 'Free Trial'}, {'v': '17.10'}]},
                            ]})
                    return httpx.Response(404)

                async with httpx.AsyncClient(transport=httpx.MockTransport(mock_gcp)) as backend:
                    app = gateway.create_app(cfg, client=backend)
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                        await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})
                        await asyncio.sleep(0.05)
                        body = (await client.get('/gcloud-monitor/status', headers={'Authorization': 'Bearer fixture'})).json()

                self.assertTrue(body['success'])
                self.assertTrue(body['bqReady'])
                self.assertEqual(body['activeVms'], 1)
                if empty:
                    self.assertFalse(body['bqHasData'])
                    self.assertEqual(body['bqRowCount'], 0)
                    self.assertIsNone(body['grossCost'])
                    self.assertIsNone(body['netCost'])
                    self.assertEqual(len(bq_queries), 1, 'empty table must skip breakdown queries')
                else:
                    self.assertTrue(body['bqHasData'])
                    self.assertEqual(body['bqRowCount'], 55)
                    self.assertEqual(body['bqMonthRowCount'], 20)
                    self.assertEqual(body['grossCost'], 18.4)
                    self.assertEqual(body['creditsApplied'], 17.1)
                    self.assertEqual(body['netCost'], 1.3)
                    self.assertEqual(body['todayGrossCost'], 2.35)
                    self.assertEqual(body['todayCreditsApplied'], 2.35)
                    self.assertEqual(body['todayNetCost'], 0.0)
                    self.assertEqual(body['totalGrossCost'], 42.8)
                    self.assertEqual(body['totalCreditsApplied'], 40.2)
                    self.assertEqual(body['totalNetCost'], 2.6)
                    self.assertEqual(len(body['bqServices']), 2)
                    self.assertEqual(body['bqServices'][0]['service'], 'Vertex AI')
                    self.assertEqual(body['bqCredits'][0]['name'], 'Free Trial')
                    self.assertEqual(len(bq_queries), 3)

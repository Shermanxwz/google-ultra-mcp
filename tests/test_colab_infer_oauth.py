import importlib.util
import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

import httpx
from starlette.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import colab_infer_bridge as bridge
import gateway

SPEC = importlib.util.spec_from_file_location(
    'colab_infer_provision',
    Path(__file__).resolve().parents[1] / 'deploy' / 'provision-colab-infer-oauth.py',
)
provision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(provision)


class ColabInferOAuthGatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state_dir = Path(tmp.name)
        self.config = {
            'state_dir': str(self.state_dir),
            'public_url': 'https://api.example.com/google-ultra/mcp',
            'metadata_url': 'https://api.example.com/.well-known/oauth-protected-resource/google-ultra/mcp',
            'issuer': 'https://issuer.example.com',
            'introspection_endpoint': 'https://issuer.example.com/introspect',
            'introspection_client_id': 'fixture-verifier',
            'introspection_client_secret': 'fixture',
            'allowed_subjects': ['owner'],
            'required_scope': 'google_ultra',
            'upstream_url': 'https://backend.example.com/mcp',
            'relay_secret': 'fixture',
            'monitor_oauth': {
                'public_url': 'https://api.example.com/google-ultra/monitor',
                'allowed_subjects': ['monitor-service-subject'],
                'client_id': 'api-monitor-google-status-power',
            },
            'colab_infer_oauth': {
                'public_url': 'https://api.example.com/google-ultra/colab',
                'allowed_subjects': ['colab-infer-subject'],
                'client_id': 'agent-web-colab-inference',
            },
        }
        self.claims = {
            'active': True,
            'iss': self.config['issuer'],
            'sub': 'colab-infer-subject',
            'aud': self.config['colab_infer_oauth']['public_url'],
            'client_id': 'agent-web-colab-inference',
            'scope': 'google_ultra_colab_infer',
            'exp': time.time() + 300,
        }
        self.actions = []

    async def exchange(self, method='POST', path='/colab-v1/chat/completions', *, claims=None, config=None):
        async def endpoint(request):
            self.actions.append(request.url.path)
            return JSONResponse({'ok': True})

        def backend(request):
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims if claims is None else claims)
            self.fail('Colab inference grant must never reach MCP upstream directly')

        with patch.object(gateway, '_make_colab_handler', return_value=(endpoint,) * 4):
            async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
                app = gateway.create_app(config or self.config, client=upstream)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                    return await client.request(method, path, headers={'Authorization': 'Bearer fixture'}, json={})

    async def test_colab_infer_grant_allows_only_colab_v1(self):
        for method, path in [('GET', '/colab-v1/models'), ('POST', '/colab-v1/chat/completions')]:
            self.assertEqual((await self.exchange(method, path)).status_code, 200)
        self.assertEqual(len(self.actions), 2)

        self.actions.clear()
        for method, path in [
            ('GET', '/colab-monitor/status'),
            ('POST', '/colab-monitor/power'),
            ('GET', '/gcloud-monitor/status'),
            ('POST', '/google-ultra/mcp'),
            ('POST', '/mcp'),
        ]:
            self.assertEqual((await self.exchange(method, path)).status_code, 401)
        self.assertEqual(self.actions, [])

    async def test_distinct_high_and_xhigh_efforts_and_daily_64k_window(self):
        seen_payloads = []
        runtime = {"mode":"max", "llama_ready":True, "ctx_size":196608}

        def backend(request):
            u = str(request.url)
            if u == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims)
            if u.endswith('/v1/models'):
                return httpx.Response(503)
            if u.endswith('/colab-status'):
                return httpx.Response(200, json=runtime)
            if u.endswith('/health'):
                return httpx.Response(200, json={'status': 'ok'})
            if u.endswith('/v1/chat/completions'):
                seen_payloads.append(json.loads(request.content.decode('utf-8')))
                return httpx.Response(200, json={'id': '1', 'choices': [{'message': {'role': 'assistant', 'content': 'ok'}}]})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = gateway.create_app(self.config, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as cl:
                models = (await cl.get('/colab-v1/models', headers={'Authorization': 'Bearer f'})).json()['data']
                daily = next(m for m in models if m['id'] == 'colab-daily')
                max_m = next(m for m in models if m['id'] == 'colab-max')
                flash = next(m for m in models if m['id'] == 'colab-flash')
                muse = next(m for m in models if m['id'] == 'colab-muse')
                self.assertEqual(daily['context_window'], 32768)
                self.assertEqual(max_m['context_window'], 196608)
                self.assertEqual(max_m['configured_context_window'], 32768)
                self.assertIsNone(muse['runtime_context_window'])
                runtime.update(mode='muse', ctx_size=524288)
                switched = (await cl.get('/colab-v1/models', headers={'Authorization': 'Bearer f'})).json()['data']
                self.assertEqual([m['runtime_context_window'] for m in switched], [524288, None, None, None])
                runtime.update(llama_ready=False)
                starting = (await cl.get('/colab-v1/models', headers={'Authorization': 'Bearer f'})).json()['data']
                self.assertTrue(all(m['runtime_context_window'] is None for m in starting))
                runtime.update(llama_ready=True, mode='max', ctx_size=196608)
                self.assertEqual(flash['context_window'], 32768)
                self.assertEqual(muse['context_window'], 32768)

                await cl.post('/colab-v1/chat/completions', headers={'Authorization': 'Bearer f'},
                              json={'model': 'colab-max', 'reasoning_effort': 'high', 'messages': []})
                await cl.post('/colab-v1/chat/completions', headers={'Authorization': 'Bearer f'},
                              json={'model': 'max', 'reasoning_effort': 'xhigh', 'messages': []})

        self.assertEqual(seen_payloads[0]['reasoning_effort'], 'xhigh')
        self.assertEqual(seen_payloads[0]['top_k'], 64)
        self.assertEqual(seen_payloads[1]['reasoning_effort'], 'xhigh')
        self.assertEqual(seen_payloads[1]['model'], 'colab-max')

    async def test_booting_runtime_rejects_prompt_immediately_without_queueing_inference(self):
        def backend(request):
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims)
            if request.url.path == '/colab-status':
                return httpx.Response(200, json={'mode': 'flash', 'llama_ready': False, 'stage': 'loading_vram'})
            self.fail(f'Booting runtime must not receive inference: {request.url.path}')

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = gateway.create_app(self.config, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                response = await asyncio.wait_for(client.post('/colab-v1/chat/completions',
                    headers={'Authorization': 'Bearer fixture'}, json={
                        'model': 'flash', 'stream': True,
                        'messages': [{'role': 'user', 'content': 'hello'}],
                    }), 0.5)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['error']['code'], 'colab_not_ready')
        self.assertEqual(response.headers['Retry-After'], '15')

    async def test_mismatched_mode_inference_never_stops_or_swaps_running_gpu(self):
        called_paths = []
        called_tools = []

        def backend(request):
            u = str(request.url)
            if u == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims)
            if request.url.path == '/colab-status':
                return httpx.Response(200, json={'mode': 'flash', 'llama_ready': True, 'gpu_name': 'A100 80GB'})
            if request.url.path == '/health':
                return httpx.Response(200, json={'status': 'ok'})
            if u == self.config['upstream_url']:
                body = json.loads(request.content.decode('utf-8'))
                called_tools.append((body.get('params') or {}).get('name'))
                return httpx.Response(200, json={'result': {'structuredContent': {'ok': True}}})
            called_paths.append(request.url.path)
            return httpx.Response(200, json={'ok': True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = gateway.create_app(self.config, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                for bad_model, expected_req in [
                    ('max', 'max'),
                    ('colab-daily', 'daily'),
                ]:
                    resp = await client.post(
                        '/colab-v1/chat/completions',
                        headers={'Authorization': 'Bearer fixture'},
                        json={'model': bad_model, 'messages': [{'role': 'user', 'content': 'probe'}]},
                    )
                    self.assertEqual(resp.status_code, 409)
                    err = resp.json()['error']
                    self.assertEqual(err['code'], 'colab_mode_mismatch')
                    self.assertEqual(err['active_mode'], 'flash')
                    self.assertEqual(err['requested_mode'], expected_req)
            await asyncio.sleep(0.05)

        self.assertEqual(called_tools, [])
        self.assertEqual(called_paths, [])

    async def test_mismatched_mode_inference_never_cancels_active_queuing_boot_state(self):
        now = time.time()
        boot_path = self.state_dir / 'colab_gateway_boot_state.json'
        initial_boot = {
            'mode': 'flash',
            'started_at': now - 30.0,
            'until': now + 600.0,
            'manual_stopped': False,
            'stopped_until': 0.0,
            'preferred_gpu': 'A100',
            'stage': 'queuing',
            'queue_round': 5,
        }
        boot_path.write_text(json.dumps(initial_boot), encoding='utf-8')
        called_tools = []

        def backend(request):
            u = str(request.url)
            if u == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims)
            if request.url.path == '/colab-status':
                return httpx.Response(503)
            if u == self.config['upstream_url']:
                body = json.loads(request.content.decode('utf-8'))
                called_tools.append((body.get('params') or {}).get('name'))
                return httpx.Response(200, json={'result': {'structuredContent': {'ok': True}}})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = gateway.create_app(self.config, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                resp = await client.post(
                    '/colab-v1/chat/completions',
                    headers={'Authorization': 'Bearer fixture'},
                    json={'model': 'max', 'messages': [{'role': 'user', 'content': 'probe'}]},
                )
            await asyncio.sleep(0.05)

        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.json()['error']['code'], 'colab_mode_mismatch')
        self.assertEqual(called_tools, [])
        saved = json.loads(boot_path.read_text(encoding='utf-8'))
        self.assertEqual(saved['mode'], 'flash')
        self.assertEqual(saved['preferred_gpu'], 'A100')
        self.assertEqual(saved['queue_round'], 5)

    async def test_stopped_colab_inference_returns_503_without_auto_booting(self):
        called_tools = []

        def backend(request):
            u = str(request.url)
            if u == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims)
            if request.url.path == '/colab-status':
                return httpx.Response(503)
            if u == self.config['upstream_url']:
                body = json.loads(request.content.decode('utf-8'))
                called_tools.append((body.get('params') or {}).get('name'))
                return httpx.Response(200, json={'result': {'structuredContent': {'ok': True}}})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = gateway.create_app(self.config, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                for model in ('max', 'colab-flash', 'unknown-model'):
                    resp = await client.post(
                        '/colab-v1/chat/completions',
                        headers={'Authorization': 'Bearer fixture'},
                        json={'model': model, 'messages': [{'role': 'user', 'content': 'probe'}]},
                    )
                    self.assertEqual(resp.status_code, 503)
                    self.assertEqual(resp.json()['error']['code'], 'colab_not_ready')
            await asyncio.sleep(0.05)

        self.assertEqual(called_tools, [])

    async def test_panel_mode_switch_does_not_fire_competing_async_remote_stop(self):
        monitor_claims = {
            'active': True,
            'iss': self.config['issuer'],
            'sub': 'monitor-service-subject',
            'aud': self.config['monitor_oauth']['public_url'],
            'client_id': 'api-monitor-google-status-power',
            'scope': 'google_ultra_monitor_read google_ultra_monitor_power',
            'exp': time.time() + 300,
        }
        called_tools = []
        local_stops = 0

        def backend(request):
            nonlocal local_stops
            u = str(request.url)
            if u == self.config['introspection_endpoint']:
                return httpx.Response(200, json=monitor_claims)
            if request.url.path == '/colab-status':
                return httpx.Response(200, json={'mode': 'flash', 'llama_ready': True, 'gpu_name': 'A100 80GB'})
            if request.url.path == '/colab-stop':
                local_stops += 1
                return httpx.Response(200, json={'ok': True})
            if u == self.config['upstream_url']:
                body = json.loads(request.content.decode('utf-8'))
                params = body.get('params') or {}
                called_tools.append((params.get('name'), params.get('arguments')))
                return httpx.Response(200, json={'result': {'structuredContent': {'ok': True, 'gpu': 'A100_STD'}}})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = gateway.create_app(self.config, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                resp = await client.post(
                    '/colab-monitor/power',
                    headers={'Authorization': 'Bearer fixture'},
                    json={'action': 'max'},
                )
            await asyncio.sleep(0.1)

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(local_stops, 1)
        tool_names = [name for name, _ in called_tools]
        self.assertIn('colab_llm_start', tool_names)
        self.assertNotIn('colab_llm_stop', tool_names)

    async def test_resume_pending_queue_continues_from_next_round_after_restart(self):
        now = time.time()
        boot_path = self.state_dir / 'colab_gateway_boot_state.json'
        boot_path.write_text(json.dumps({
            'mode': 'flash',
            'started_at': now - 120.0,
            'until': now + 600.0,
            'manual_stopped': False,
            'stopped_until': 0.0,
            'preferred_gpu': 'A100',
            'stage': 'queuing',
            'queue_round': 16,
        }), encoding='utf-8')
        called_args = []

        def backend(request):
            u = str(request.url)
            if request.url.path == '/colab-status':
                return httpx.Response(503)
            if u == self.config['upstream_url']:
                body = json.loads(request.content.decode('utf-8'))
                params = body.get('params') or {}
                if params.get('name') == 'colab_llm_start':
                    called_args.append(params.get('arguments') or {})
                    return httpx.Response(200, json={'result': {'structuredContent': {'ok': True, 'gpu': 'A100'}}})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            proxy_colab, _, _, _ = gateway._make_colab_handler(self.config, upstream)
            resumed = await proxy_colab._resume_pending_queue(upstream)
            self.assertTrue(resumed)
            await asyncio.sleep(0.1)
            await proxy_colab._close_launch_task()

        self.assertEqual(len(called_args), 1)
        self.assertEqual(called_args[0]['mode'], 'flash')
        self.assertEqual(called_args[0]['gpu'], 'A100')
        self.assertEqual(called_args[0]['round'], 17)


class ColabInferBridgeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.client_secret = self.dir / 'client.secret'
        self.channel_secret = self.dir / 'channel.secret'
        self.client_secret.write_text('kc-secret-123\n', encoding='utf-8')
        self.channel_secret.write_text('sk-colab-oauth-valid\n', encoding='utf-8')
        os.chmod(self.client_secret, 0o600)
        os.chmod(self.channel_secret, 0o600)
        self.env = {
            'COLAB_INFER_BRIDGE_HOST': '127.0.0.1',
            'COLAB_INFER_BRIDGE_PORT': '18771',
            'COLAB_INFER_GATEWAY_BASE_URL': 'http://127.0.0.1:18770',
            'COLAB_INFER_TOKEN_URL': 'http://127.0.0.1:18080/realms/test/protocol/openid-connect/token',
            'COLAB_INFER_CLIENT_ID': 'agent-web-colab-inference',
            'COLAB_INFER_CLIENT_SECRET_FILE': str(self.client_secret),
            'COLAB_INFER_CHANNEL_SECRET_FILE': str(self.channel_secret),
            'COLAB_INFER_RESOURCE': 'https://api.example.com/google-ultra/colab',
            'COLAB_INFER_SCOPE': 'google_ultra_colab_infer',
        }

    async def test_bridge_enforces_secret_caches_token_and_retries_upstream_401(self):
        cfg = bridge.load_bridge_env(self.env)
        counts = {'token': 0, 'gateway': 0}

        def handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if u == cfg['token_url']:
                counts['token'] += 1
                return httpx.Response(200, json={'access_token': f"oauth-{counts['token']}", 'expires_in': 300})
            counts['gateway'] += 1
            auth = req.headers.get('Authorization')
            self.assertNotEqual(auth, 'Bearer sk-colab-oauth-valid')
            if counts['gateway'] == 2:
                return httpx.Response(401, json={'error': 'invalid_token'})
            return httpx.Response(
                200,
                headers={'content-type': 'text/event-stream'},
                stream=httpx.ByteStream(b'data: {"ok":true}\n\ndata: [DONE]\n\n'),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream:
            app = bridge.create_bridge_app(cfg, client=upstream)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1:18771') as cl:
                bad = await cl.post('/v1/chat/completions', headers={'Authorization': 'Bearer wrong'}, json={})
                self.assertEqual(bad.status_code, 401)
                self.assertEqual(counts, {'token': 0, 'gateway': 0})

                r1 = await cl.post('/v1/chat/completions', headers={'Authorization': 'Bearer sk-colab-oauth-valid'}, json={})
                self.assertEqual(r1.status_code, 200)
                self.assertIn('data: {"ok":true}', r1.text)
                self.assertEqual(counts, {'token': 1, 'gateway': 1})

                # Next call triggers simulated upstream 401 -> force refreshes token once and succeeds.
                r2 = await cl.post('/v1/chat/completions', headers={'Authorization': 'Bearer sk-colab-oauth-valid'}, json={})
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(counts, {'token': 2, 'gateway': 3})


class ColabInferProvisionTests(unittest.TestCase):
    def test_oweb_uses_a_dedicated_inference_identity(self):
        self.assertEqual(provision.CLIENT, 'agent-web-colab-inference')
        self.assertEqual(provision.SCOPES, ('google_ultra_colab_infer',))

    def test_validate_claims_rejects_mcp_or_monitor_audiences(self):
        expected = dict(
            issuer='https://issuer.example',
            subject='colab-sub',
            resource='https://api.example/google-ultra/colab',
            verifier='verifier-id',
            forbidden_resources=['https://api.example/google-ultra/mcp', 'https://api.example/google-ultra/monitor'],
        )
        valid = {
            'active': True,
            'iss': expected['issuer'],
            'sub': expected['subject'],
            'client_id': provision.CLIENT,
            'aud': [expected['resource'], expected['verifier']],
            'scope': 'google_ultra_colab_infer',
            'iat': 1000,
            'exp': 1300,
        }
        provision.validate_claims(valid, **expected)
        for bad_aud in expected['forbidden_resources']:
            with self.assertRaises(ValueError):
                provision.validate_claims({**valid, 'aud': [expected['resource'], bad_aud]}, **expected)

import time
import unittest
from unittest.mock import patch

import httpx
from starlette.responses import JSONResponse

import gateway


class MonitorOAuthTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {
            'public_url': 'https://api.example.com/google-ultra/mcp',
            'metadata_url': 'https://api.example.com/.well-known/oauth-protected-resource/google-ultra/mcp',
            'issuer': 'https://issuer.example.com',
            'introspection_endpoint': 'https://issuer.example.com/introspect',
            'introspection_client_id': 'fixture-verifier', 'introspection_client_secret': 'fixture',
            'allowed_subjects': ['owner'], 'required_scope': 'google_ultra',
            'upstream_url': 'https://backend.example.com/mcp', 'relay_secret': 'fixture',
            'monitor_oauth': {
                'public_url': 'https://api.example.com/google-ultra/monitor',
                'allowed_subjects': ['monitor-service-subject'],
                'client_id': 'api-monitor-google-status-power',
            },
        }
        self.claims = {
            'active': True, 'iss': self.config['issuer'], 'sub': 'monitor-service-subject',
            'aud': self.config['monitor_oauth']['public_url'],
            'client_id': 'api-monitor-google-status-power',
            'scope': 'google_ultra_monitor_read google_ultra_monitor_power', 'exp': time.time() + 300,
        }
        self.actions = []

    async def exchange(self, method='GET', path='/gcloud-monitor/status', *, claims=None, config=None):
        async def endpoint(request):
            self.actions.append(request.url.path)
            return JSONResponse({'ok': True})

        def backend(request):
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.claims if claims is None else claims)
            self.fail('A monitor token must never reach the MCP or inference upstream')

        with patch.object(gateway, '_make_colab_handler', return_value=(endpoint,) * 4):
            async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
                app = gateway.create_app(config or self.config, client=upstream)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                    return await client.request(method, path, headers={'Authorization': 'Bearer fixture'}, json={})

    async def test_monitor_grant_allows_only_three_routes(self):
        for method, path in [('GET', '/colab-monitor/status'), ('GET', '/gcloud-monitor/status'),
                             ('POST', '/colab-monitor/power')]:
            self.assertEqual((await self.exchange(method, path)).status_code, 200)
        self.assertEqual(len(self.actions), 3)

    async def test_monitor_grant_cannot_infer_or_call_mcp(self):
        for method, path in [('GET', '/colab-v1/models'), ('POST', '/colab-v1/chat/completions'),
                             ('POST', '/google-ultra/mcp'), ('POST', '/mcp')]:
            self.assertEqual((await self.exchange(method, path)).status_code, 401)
        self.assertEqual(self.actions, [])

    async def test_read_scope_cannot_control_power(self):
        read = dict(self.claims, scope='google_ultra_monitor_read')
        self.assertEqual((await self.exchange(claims=read)).status_code, 200)
        self.assertEqual((await self.exchange('POST', '/colab-monitor/power', claims=read)).status_code, 401)

    async def test_power_scope_cannot_read_status(self):
        power = dict(self.claims, scope='google_ultra_monitor_power')
        self.assertEqual((await self.exchange(claims=power)).status_code, 401)
        self.assertEqual((await self.exchange('POST', '/colab-monitor/power', claims=power)).status_code, 200)

    async def test_wrong_identity_audience_issuer_expiry_and_client_are_rejected(self):
        for field, value in [('sub', 'owner'), ('aud', self.config['public_url']), ('active', False),
                             ('iss', 'https://other.example'), ('client_id', 'another-client'),
                             ('scope', 'google_ultra'), ('exp', time.time() - 1)]:
            with self.subTest(field=field):
                self.assertEqual((await self.exchange(claims=dict(self.claims, **{field: value}))).status_code, 401)
        self.assertEqual(self.actions, [])

    async def test_monitor_configuration_fails_closed(self):
        for grant in [None, {}, {'public_url': self.config['public_url']},
                      dict(self.config['monitor_oauth'], allowed_subjects=[]),
                      dict(self.config['monitor_oauth'], client_id='')]:
            self.assertEqual((await self.exchange(config=dict(self.config, monitor_oauth=grant))).status_code, 401)

    async def test_original_owner_grant_still_reads_status(self):
        owner = dict(self.claims, sub='owner', aud=self.config['public_url'], scope='google_ultra')
        self.assertEqual((await self.exchange(claims=owner)).status_code, 200)

    async def test_monitor_route_methods_are_restricted(self):
        for method, path in [('POST', '/gcloud-monitor/status'), ('POST', '/colab-monitor/status'),
                             ('GET', '/colab-monitor/power'), ('DELETE', '/colab-monitor/power')]:
            self.assertEqual((await self.exchange(method, path)).status_code, 405)
        self.assertEqual(self.actions, [])

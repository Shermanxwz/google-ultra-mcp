import gzip
import json
import tempfile
import time
import unittest
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gateway

SCOPE = 'google_ultra'
SLUG = 'google-ultra'


class GatewaySafetyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = {
            'state_dir': tmp.name, 'adc_path': str(Path(tmp.name) / 'absent-adc.json'),
            'public_url': f'https://api.example.com/{SLUG}/mcp',
            'metadata_url': f'https://api.example.com/.well-known/oauth-protected-resource/{SLUG}/mcp',
            'issuer': 'https://issuer.example.com', 'introspection_endpoint': 'https://issuer.example.com/introspect',
            'introspection_client_id': 'fixture', 'introspection_client_secret': 'fixture',
            'allowed_subjects': ['owner'], 'required_scope': SCOPE,
            'upstream_url': 'https://backend.example.com/mcp', 'relay_secret': 'fixture-relay',
        }
        self.valid = {'active': True, 'iss': self.config['issuer'], 'sub': 'owner',
                      'aud': self.config['public_url'], 'scope': SCOPE, 'exp': time.time() + 300}

    async def exchange(self, payload=None, upstream=None, headers=None):
        calls = []
        def handler(request):
            calls.append(str(request.url))
            if str(request.url) == self.config['introspection_endpoint']:
                return httpx.Response(200, json=self.valid if payload is None else payload)
            self.assertNotIn('authorization', request.headers)
            self.assertEqual(request.headers['X-Playwright-Relay-Secret'], 'fixture-relay')
            return upstream(request) if upstream else httpx.Response(200, stream=httpx.ByteStream(b'{"ok":true}'))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as backend:
            app = gateway.create_app(self.config, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='https://api.example.com') as client:
                response = await client.post(f'/{SLUG}/mcp', headers={'Authorization': 'Bearer fixture', **(headers or {})},
                                             json={'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})
        return response, calls

    async def test_rejects_invalid_claims_without_calling_upstream(self):
        cases = [('active', False), ('iss', 'https://evil.example'), ('sub', 'other'),
                 ('aud', 'https://wrong.example/mcp'), ('scope', 'other'),
                 ('exp', time.time() - 1), ('exp', True), ('exp', 'forever')]
        for key, value in cases:
            with self.subTest(claim=key, value=value):
                response, calls = await self.exchange(payload={**self.valid, key: value})
                self.assertEqual(response.status_code, 401)
                self.assertNotIn(self.config['upstream_url'], calls)

    async def test_rejects_nonfinite_expiry(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
            200, content=json.dumps({**self.valid, 'exp': float('inf')}).encode()))) as backend:
            self.assertFalse(await gateway.verify_oauth_token('fixture', self.config, backend))

    async def test_invalid_origin_is_rejected_before_token_or_upstream(self):
        response, calls = await self.exchange(headers={'Origin': 'https://evil.example'})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(calls, [])

    async def test_allowed_origin_and_relay_strip_bearer(self):
        response, calls = await self.exchange(headers={'Origin': 'https://api.example.com'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(calls[-1], self.config['upstream_url'])

    async def test_compressed_upstream_is_decoded_consistently(self):
        raw = b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
        response, _ = await self.exchange(upstream=lambda r: httpx.Response(200,
            headers={'Content-Type': 'application/json', 'Content-Encoding': 'gzip'},
            stream=httpx.ByteStream(gzip.compress(raw))))
        self.assertEqual(response.content, raw)
        self.assertNotIn('content-encoding', response.headers)

    async def test_upstream_timeout_maps_to_504(self):
        def fail(request):
            raise httpx.ReadTimeout('fixture', request=request)
        response, _ = await self.exchange(upstream=fail)
        self.assertEqual(response.status_code, 504)

    async def test_upstream_transport_error_maps_to_502(self):
        def fail(request):
            raise httpx.ConnectError('fixture', request=request)
        response, _ = await self.exchange(upstream=fail)
        self.assertEqual(response.status_code, 502)

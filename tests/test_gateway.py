import json
import time
import unittest
import tempfile
import inspect
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gateway


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.state_dir = Path(temp.name)
        adc = self.state_dir / "adc.json"
        adc.write_text(json.dumps({"client_id": "fixture", "client_secret": "fixture", "refresh_token": "fixture"}))
        self.config = {
            "state_dir": str(self.state_dir),
            "adc_path": str(adc),
            "public_url": "https://api.example.com/google-ultra/mcp",
            "metadata_url": "https://api.example.com/.well-known/oauth-protected-resource/google-ultra/mcp",
            "issuer": "https://api.example.com/memorybridge-auth/realms/memorybridge",
            "introspection_endpoint": "http://127.0.0.1:18080/memorybridge-auth/realms/memorybridge/protocol/openid-connect/token/introspect",
            "introspection_client_id": "playwright-mcp-resource-server",
            "introspection_client_secret": "fixture-secret",
            "allowed_subjects": ["owner-sub-1"],
            "required_scope": "google_ultra",
            "upstream_url": "https://browser-node.example.com/__internal/google-ultra-mcp",
            "relay_secret": "fixture-relay-secret",

        }

    def _auth_transport(self, handler):
        async def wrapped(request):
            if str(request.url) == self.config["introspection_endpoint"]:
                return httpx.Response(200, json={"active": True, "iss": self.config["issuer"],
                    "sub": "owner-sub-1", "aud": self.config["public_url"],
                    "scope": "google_ultra", "exp": time.time() + 300})
            result = handler(request)
            return await result if inspect.isawaitable(result) else result
        return httpx.MockTransport(wrapped)

    def _mock_client(self, introspection_payload: dict, upstream_body: str = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'):
        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) == self.config["introspection_endpoint"]:
                return httpx.Response(200, json=introspection_payload)
            if str(request.url) == self.config["upstream_url"]:
                assert request.headers.get("X-Playwright-Relay-Secret") == self.config["relay_secret"]
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream", "mcp-session-id": "sess-123"},
                    stream=httpx.ByteStream(upstream_body.encode("utf-8")),
                )
            return httpx.Response(404)

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def test_protected_resource_metadata(self):
        upstream_client = self._mock_client({"active": False})
        app = gateway.create_app(self.config, client=upstream_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example.com") as client:

            resp_gu = await client.get("/.well-known/oauth-protected-resource/google-ultra/mcp")
            self.assertEqual(resp_gu.status_code, 200)
            self.assertEqual(resp_gu.json(), {
                "resource": "https://api.example.com/google-ultra/mcp",
                "authorization_servers": [self.config["issuer"]],
                "scopes_supported": ["google_ultra"],
                "bearer_methods_supported": ["header"],
            })
        await upstream_client.aclose()

    async def test_unauthenticated_and_wrong_scope_rejected(self):
        wrong_scope_payload = {
            "active": True,
            "iss": self.config["issuer"],
            "sub": "owner-sub-1",
            "aud": [self.config["public_url"]],
            "scope": "openid memory",
            "exp": int(time.time()) + 300,
        }
        upstream_client = self._mock_client(wrong_scope_payload)
        app = gateway.create_app(self.config, client=upstream_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example.com") as client:
            r1 = await client.post("/google-ultra/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            self.assertEqual(r1.status_code, 401)
            self.assertIn(self.config["metadata_url"], r1.headers.get("www-authenticate", ""))

            r2 = await client.post(
                "/google-ultra/mcp",
                headers={"Authorization": "Bearer memory-only-token"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            self.assertEqual(r2.status_code, 401)
        await upstream_client.aclose()

    async def test_valid_oauth_token_proxies_to_upstream(self):
        valid_payload = {
            "active": True,
            "iss": self.config["issuer"],
            "sub": "owner-sub-1",
            "aud": [self.config["public_url"], "playwright-mcp-resource-server"],
            "scope": "openid google_ultra",
            "exp": int(time.time()) + 300,
        }
        upstream_client = self._mock_client(valid_payload)
        app = gateway.create_app(self.config, client=upstream_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example.com") as client:
            resp = await client.post(
                "/google-ultra/mcp",
                headers={"Authorization": "Bearer valid-playwright-token", "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("mcp-session-id"), "sess-123")
            self.assertIn('"ok":true', resp.text)
        await upstream_client.aclose()


    async def test_vertex_v1_route_removed(self):
        upstream_client = self._mock_client({"active": False})
        app = gateway.create_app(self.config, client=upstream_client)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example.com") as client:
            self.assertEqual((await client.get("/vertex-v1/models")).status_code, 404)
            self.assertEqual((await client.post("/vertex-v1/chat/completions", json={})).status_code, 404)
        await upstream_client.aclose()


    async def test_colab_proxy_converts_unparsed_qwen_xml_tool_calls(self):
        c1 = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "flash"}
        sse = "\n\n".join([
            "data: " + json.dumps({**c1, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "<tool"}, "finish_reason": None}]}),
            "data: " + json.dumps({**c1, "choices": [{"index": 0, "delta": {"content": "_call>\n<function=mcp__cweb_chatgpt>\n</function>\n</tool_call>"}, "finish_reason": None}]}),
            "data: " + json.dumps({**c1, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        ]) + "\n\n"
        def handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if u.endswith("/colab-status"):
                return httpx.Response(200, json={"mode": "flash", "llama_ready": True})
            if u.endswith("/health"):
                return httpx.Response(200, json={"status": "ok"})
            if u.endswith("/v1/chat/completions"):
                if json.loads(req.content).get("stream"):
                    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(sse.encode()))
                xml_msg = "<tool_call>\n<function=fn1>\n<parameter=arguments>\n{\"k\":1}\n</parameter>\n</function>\n</tool_call>"
                return httpx.Response(200, json={"id": "c2", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": xml_msg}, "finish_reason": "stop"}]})
            return httpx.Response(404)
        async with httpx.AsyncClient(transport=self._auth_transport(handler)) as backend:
            app = gateway.create_app(self.config, client=backend)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example.com") as cl:
                sr = await cl.post("/colab-v1/chat/completions", headers={"Authorization": "Bearer f"}, json={"model": "flash", "stream": True, "messages": []})
                self.assertEqual(sr.status_code, 200)
                self.assertNotIn("<tool_call>", sr.text)
                ev = [json.loads(x[6:]) for x in sr.text.splitlines() if x.startswith("data: ") and x != "data: [DONE]"]
                tcs = [e for e in ev if e["choices"][0].get("delta", {}).get("tool_calls")]
                self.assertEqual(tcs[0]["choices"][0]["delta"]["tool_calls"][0]["function"], {"name": "mcp__cweb_chatgpt", "arguments": "{}"})
                self.assertEqual(ev[-1]["choices"][0]["finish_reason"], "tool_calls")
                nr = (await cl.post("/colab-v1/chat/completions", headers={"Authorization": "Bearer f"}, json={"model": "flash", "stream": False, "messages": []})).json()
                self.assertEqual(nr["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(json.loads(nr["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"arguments": {"k": 1}})
                _, fenced = gateway._extract_xml_tool_calls("```xml\n<tool_call>\n<function=f>\n</function>\n</tool_call>\n```")
                self.assertEqual(fenced, [])
                rem_j, tcs_j = gateway._extract_xml_tool_calls("先检查状态\n<tool_call>\n{\"name\": \"mcp__gateway__call_tool\", \"arguments\": {\"name\": \"demo-shell\", \"arguments\": {\"command\": \"uptime\"}}}\n</tool_call>")
                self.assertEqual(rem_j, "先检查状态")
                self.assertEqual(len(tcs_j), 1)
                self.assertEqual(tcs_j[0]["function"]["name"], "mcp__gateway__call_tool")
                self.assertEqual(json.loads(tcs_j[0]["function"]["arguments"]), {"name": "demo-shell", "arguments": {"command": "uptime"}})
                rem_bad, tcs_bad = gateway._extract_xml_tool_calls("普通说明 <tool_call>not a valid call</tool_call>")
                self.assertEqual(tcs_bad, [])
                self.assertIn("<tool_call>", rem_bad)

if __name__ == "__main__":
    unittest.main()


import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import colab_official_mcp as official
import server


SAMPLE_UPSTREAM_TOOLS = [
    {
        "name": "list_runtime_specs",
        "description": "Lists eligible runtime specs.",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {},
            "$schema": "https://json-schema.org/draft/2020-12/schema",
        },
        "outputSchema": {"type": "object", "properties": {"runtimeSpecs": {"type": "array"}}},
    },
    {
        "name": "create_runtime",
        "description": "Creates a Colab runtime and waits until ready.",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "$defs": {
                "Key": {
                    "type": "object",
                    "properties": {
                        "variant": {
                            "type": "string",
                            "enum": ["VARIANT_CPU", "VARIANT_GPU"],
                            "x-google-enum-descriptions": ["CPU", "GPU"],
                        },
                        "accelerator": {"type": "string"},
                    },
                    "required": ["variant", "accelerator"],
                },
                "Runtime": {
                    "type": "object",
                    "properties": {
                        "runtimeSpec": {"$ref": "#/$defs/Key"},
                        "version": {"type": "string", "readOnly": False},
                    },
                },
            },
            "properties": {
                "runtime": {"$ref": "#/$defs/Runtime"},
                "requestId": {"type": "string"},
            },
            "required": ["runtime"],
        },
        "outputSchema": {"type": "object", "$defs": {"Huge": {"type": "object"}}},
    },
    {
        "name": "execute_code",
        "description": "Runs Python in a Colab runtime's Jupyter kernel.",
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "session": {"type": "string"},
                "runtime": {"type": "string"},
            },
            "required": ["code"],
        },
    },
]


class OfficialColabMCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.adc = self.dir / "adc.json"
        self.adc.write_text(
            json.dumps(
                {
                    "client_id": "cid",
                    "client_secret": "csec",
                    "refresh_token": "rtok",
                    "quota_project_id": "proj-test",
                }
            ),
            encoding="utf-8",
        )
        self.sessions_file = self.dir / "sessions.json"

    def _make_client(self, handler, *, cache_ttl: float = 900.0, quota_project: str = ""):
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http_client.aclose)
        return official.OfficialColabMCPClient(
            adc_path=self.adc,
            quota_project=quota_project,
            cache_ttl_seconds=cache_ttl,
            sessions_file=self.sessions_file,
            http_client=http_client,
        )

    def test_sanitize_inlines_defs_and_strips_vendor_keywords(self):
        item = official.normalize_official_tool(SAMPLE_UPSTREAM_TOOLS[1])
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item["name"], "colab_api_create_runtime")
        self.assertNotIn("outputSchema", item)
        schema = item["inputSchema"]
        self.assertNotIn("$defs", schema)
        spec_schema = schema["properties"]["runtime"]["properties"]["runtimeSpec"]
        self.assertEqual(spec_schema["type"], "object")
        self.assertNotIn("x-google-enum-descriptions", spec_schema["properties"]["variant"])
        self.assertEqual(spec_schema["properties"]["variant"]["enum"], ["VARIANT_CPU", "VARIANT_GPU"])
        # readOnlyHint=True tools should omit contradictory destructiveHint/idempotentHint
        ro = official.normalize_official_tool(SAMPLE_UPSTREAM_TOOLS[0])
        assert ro is not None
        self.assertTrue(ro["annotations"]["readOnlyHint"])
        self.assertNotIn("destructiveHint", ro["annotations"])

    async def test_dynamic_tools_list_sync_cache_and_future_tool_pickup(self):
        tools_version = [list(SAMPLE_UPSTREAM_TOOLS)]
        list_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal list_calls
            if "oauth2.googleapis.com/token" in str(request.url):
                return httpx.Response(200, json={"access_token": "tok-1", "expires_in": 3600})
            body = json.loads(request.content)
            self.assertEqual(request.headers["X-Goog-User-Project"], "proj-test")
            if body["method"] == "tools/list":
                list_calls += 1
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": tools_version[0]}})
            return httpx.Response(404)

        client = self._make_client(handler, cache_ttl=60.0)
        first = await client.list_official_tools()
        second = await client.list_official_tools()
        self.assertEqual(list_calls, 1)
        self.assertEqual([t["name"] for t in first], ["colab_api_list_runtime_specs", "colab_api_create_runtime", "colab_api_execute_code"])
        self.assertEqual(first, second)

        # Simulate Google adding a brand-new official tool upstream and TTL expiring
        tools_version[0] = [
            *SAMPLE_UPSTREAM_TOOLS,
            {
                "name": "upload_notebook_v2",
                "description": "Future official Google Colab tool.",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        ]
        client._tools_cache_ts = 0.0
        refreshed = await client.list_official_tools()
        self.assertEqual(list_calls, 2)
        self.assertIn("colab_api_upload_notebook_v2", [t["name"] for t in refreshed])

    async def test_token_401_retry_and_sse_response_parsing(self):
        token_calls = 0
        mcp_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal token_calls, mcp_calls
            if "oauth2.googleapis.com/token" in str(request.url):
                token_calls += 1
                return httpx.Response(200, json={"access_token": f"tok-{token_calls}", "expires_in": 3600})
            mcp_calls += 1
            if mcp_calls == 1:
                return httpx.Response(401, text="expired")
            self.assertEqual(request.headers["Authorization"], "Bearer tok-2")
            payload = {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"tier": "SUBSCRIPTION_TIER_PRO_PLUS"}, "content": [{"type": "text", "text": "{}"}]}}
            sse = f"event: message\ndata: {json.dumps(payload)}\n\n"
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse)

        client = self._make_client(handler)
        res = await client.get_structured("get_subscription")
        self.assertEqual(res["tier"], "SUBSCRIPTION_TIER_PRO_PLUS")
        self.assertEqual(token_calls, 2)
        self.assertEqual(mcp_calls, 2)

        # Explicit quota_project overrides adc.json quota_project_id
        seen_proj = []

        def proj_handler(request: httpx.Request) -> httpx.Response:
            if "oauth2.googleapis.com/token" in str(request.url):
                return httpx.Response(200, json={"access_token": "tok-p", "expires_in": 3600})
            seen_proj.append(request.headers.get("X-Goog-User-Project"))
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"ok": True}, "content": []}})

        override_client = self._make_client(proj_handler, quota_project="proj-explicit")
        await override_client.get_structured("get_subscription")
        self.assertEqual(seen_proj, ["proj-explicit"])

    async def test_protected_qwen_llm_runtime_guard(self):
        self.sessions_file.write_text(
            json.dumps({"gguf-llm": {"name": "gguf-llm", "endpoint": "m-s-protected123", "token": "t", "url": "https://rt"}}),
            encoding="utf-8",
        )
        upstream_calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth2.googleapis.com/token" in str(request.url):
                return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
            body = json.loads(request.content)
            upstream_calls.append(body)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": "ok"}]}})

        client = self._make_client(handler)
        # Blocked: deleting protected runtime
        del_res = await client.call_official_tool("colab_api_delete_runtime", {"name": "runtimes/m-s-protected123"})
        self.assertTrue(del_res["isError"])
        self.assertEqual(upstream_calls, [])

        # Blocked: deleting session on protected runtime
        del_sess = await client.call_official_tool("colab_api_delete_session", {"name": "runtimes/m-s-protected123/sessions/s1"})
        self.assertTrue(del_sess["isError"])
        self.assertEqual(upstream_calls, [])

        # Blocked: destructive execute_code targeting protected runtime
        exec_bad = await client.call_official_tool("colab_api_execute_code", {"runtime": "runtimes/m-s-protected123", "code": "import os; os.system('pkill llama-server')"})
        self.assertTrue(exec_bad["isError"])
        self.assertEqual(upstream_calls, [])

        # Allowed: deleting an unrelated runtime
        del_other = await client.call_official_tool("colab_api_delete_runtime", {"name": "runtimes/m-s-other999"})
        self.assertFalse(del_other.get("isError", False))
        self.assertEqual(len(upstream_calls), 1)

    async def test_server_tools_list_and_usage_sessions_redaction(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth2.googleapis.com/token" in str(request.url):
                return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
            body = json.loads(request.content)
            if body["method"] == "tools/list":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": SAMPLE_UPSTREAM_TOOLS}})
            if body["method"] == "tools/call":
                name = body["params"]["name"]
                if name == "get_subscription":
                    sc = {"name": "subscription", "tier": "SUBSCRIPTION_TIER_PRO_PLUS"}
                elif name == "list_runtime_specs":
                    sc = {
                        "runtimeSpecs": [
                            {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
                            {"eligible": False, "key": {"variant": "VARIANT_GPU", "accelerator": "X999", "shape": "SHAPE_STANDARD"}},
                        ]
                    }
                elif name == "list_runtimes":
                    sc = {
                        "runtimes": [
                            {
                                "name": "runtimes/m-s-abc",
                                "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                                "connectionInfo": {"url": "https://rt.example", "token": "SECRET-PROXY-TOKEN", "expireTime": "2026-12-05T00:00:00Z"},
                            }
                        ]
                    }
                else:
                    sc = {"echo": name}
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": json.dumps(sc)}], "structuredContent": sc}})
            return httpx.Response(404)

        mock_client = self._make_client(handler)
        with patch.object(server, "official_colab", mock_client), patch.object(
            server, "run_cmd", new=AsyncMock(return_value={"ok": True, "exit_code": 0, "stdout": "balance=500", "stderr": ""})
        ):
            list_resp, _ = await server.handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            names = [t["name"] for t in list_resp["result"]["tools"]]
            self.assertIn("colab_llm_start", names)
            self.assertIn("colab_api_list_runtime_specs", names)
            self.assertIn("colab_api_execute_code", names)

            usage_out = await server.dispatch_tool("colab_usage", {})
            self.assertTrue(usage_out["ok"])
            self.assertEqual(usage_out["official_subscription"]["tier"], "SUBSCRIPTION_TIER_PRO_PLUS")
            self.assertEqual(len(usage_out["official_eligible_specs"]), 1)
            self.assertEqual(usage_out["official_eligible_specs"][0]["accelerator"], "L4")
            self.assertEqual(usage_out["official_active_runtimes"][0]["connectionInfo"]["token"], "<redacted>")

            sess_out = await server.dispatch_tool("colab_sessions", {})
            self.assertTrue(sess_out["official_runtimes"]["ok"])
            self.assertEqual(sess_out["official_runtimes"]["runtimes"][0]["connectionInfo"]["token"], "<redacted>")

    async def test_official_runtime_binary_and_chunked_file_transfer(self):
        put_calls = []
        created_dirs = []
        seen_ranges = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "oauth2.googleapis.com/token" in url:
                return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
            if url == official.OFFICIAL_COLAB_MCP_URL:
                body = json.loads(request.content)
                sc = {
                    "name": "runtimes/m-s-files1",
                    "connectionInfo": {"url": "https://proxy.colab.test", "token": "proxy-tok-xyz", "expireTime": "2026-12-05T01:00:00Z"},
                }
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": json.dumps(sc)}], "structuredContent": sc}})
            self.assertEqual(request.headers["X-Colab-Runtime-Proxy-Token"], "proxy-tok-xyz")
            if request.method == "PUT" and "/api/contents/" in url:
                payload = json.loads(request.content)
                if payload.get("type") == "directory":
                    dir_path = url.split("/api/contents/", 1)[1]
                    created_dirs.append(dir_path)
                    return httpx.Response(201, json={"type": "directory"})
                put_calls.append(payload)
                return httpx.Response(201, json={"ok": True})
            if request.method == "GET" and "/api/contents" in url:
                if "content=0" in url:
                    dir_path = url.split("/api/contents/", 1)[1].split("?", 1)[0]
                    return httpx.Response(200 if dir_path in created_dirs else 404, json={})
                return httpx.Response(200, json={"content": [{"name": "plot.png", "path": "plot.png", "type": "file", "size": 4}]})
            if request.method == "GET" and "/files/" in url:
                rng = request.headers.get("Range")
                if rng:
                    seen_ranges.append(rng)
                    return httpx.Response(206, content=b"PNG")
                return httpx.Response(200, content=b"\x89PNG\r\n")
            if request.method == "DELETE" and "/api/contents/" in url:
                return httpx.Response(204)
            return httpx.Response(404)

        client = self._make_client(handler)

        # ls
        ls_res = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="ls", remote_path=".")
        self.assertTrue(ls_res["ok"])
        self.assertEqual(ls_res["entries"][0]["name"], "plot.png")

        # explicit mkdir creates parent levels one-by-one
        mk_res = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="mkdir", remote_path="content/nested/dir")
        self.assertTrue(mk_res["ok"])
        self.assertEqual(created_dirs, ["content", "content/nested", "content/nested/dir"])

        # binary base64 upload auto-creates missing parent directory
        b64 = base64.b64encode(b"\x00\x01\x02\xff").decode("ascii")
        up_res = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="upload_base64", remote_path="content/bin/test.bin", content_base64=b64)
        self.assertTrue(up_res["ok"])
        self.assertEqual(up_res["chunks"], 1)
        self.assertIn("content/bin", created_dirs)
        self.assertEqual(put_calls[-1]["format"], "base64")

        # chunked upload when exceeding chunk threshold
        with patch.object(official, "UPLOAD_CHUNK_RAW_BYTES", 4):
            put_calls.clear()
            big = base64.b64encode(b"0123456789").decode("ascii")
            up_big = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="upload_base64", remote_path="content/bin/big.bin", content_base64=big)
            self.assertTrue(up_big["ok"])
            self.assertEqual(up_big["chunks"], 3)
            self.assertEqual([c["chunk"] for c in put_calls], [1, 2, -1])

        # binary base64 download, Range partial download & local file download
        dl_b64 = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="download_base64", remote_path="plot.png")
        self.assertTrue(dl_b64["ok"])
        self.assertFalse(dl_b64["partial"])
        self.assertEqual(base64.b64decode(dl_b64["content_base64"]), b"\x89PNG\r\n")

        dl_rng = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="download", remote_path="plot.png", range_start=1, range_end=3)
        self.assertTrue(dl_rng["ok"])
        self.assertTrue(dl_rng["partial"])
        self.assertEqual(dl_rng["content"], "PNG")
        self.assertEqual(seen_ranges, ["bytes=1-3"])

        dest = self.dir / "out" / "plot.png"
        dl_local = await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="download_local_file", remote_path="plot.png", local_path=str(dest))
        self.assertTrue(dl_local["ok"])
        self.assertEqual(dest.read_bytes(), b"\x89PNG\r\n")

        # path traversal rejected
        with self.assertRaises(ValueError):
            await client.runtime_files_action(runtime_name="runtimes/m-s-files1", action="download", remote_path="../../etc/passwd")

    async def test_auto_uuid_idempotency_for_create_runtime_and_session_execute(self):
        sent_args = []

        def handler(request: httpx.Request) -> httpx.Response:
            if "oauth2.googleapis.com/token" in str(request.url):
                return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
            body = json.loads(request.content)
            sent_args.append((body["params"]["name"], body["params"]["arguments"]))
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": "{}"}], "structuredContent": {"ok": True}}},
            )

        client = self._make_client(handler)
        r1 = await client.call_official_tool("colab_api_create_runtime", {"runtime": {"runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}}})
        r2 = await client.call_official_tool("colab_api_execute_code", {"session": "runtimes/r1/sessions/s1", "code": "1+1"})
        r3 = await client.call_official_tool("colab_api_execute_code", {"runtime": "runtimes/r1", "code": "1+1"})

        self.assertTrue(sent_args[0][1].get("requestId"))
        self.assertEqual(r1["structuredContent"]["_clientGenerated"]["requestId"], sent_args[0][1]["requestId"])
        self.assertTrue(sent_args[1][1].get("executionId"))
        self.assertEqual(r2["structuredContent"]["_clientGenerated"]["executionId"], sent_args[1][1]["executionId"])
        # runtime-targeted execute_code must NOT inject executionId (only session-targeted supports reattach)
        self.assertNotIn("executionId", sent_args[2][1])


if __name__ == "__main__":
    unittest.main()

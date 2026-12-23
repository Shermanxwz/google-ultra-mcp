import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createGatewayServer } from '../server.mjs';

test('gemini-notebook-mcp gateway enforces Keycloak OAuth, serves RFC9728 metadata, flattens schemas, and refreshes Google ADC on 401', async (t) => {
  const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'gn-mcp-test-'));
  t.after(() => rm(tmpDir, { recursive: true, force: true }));
  const adcFile = path.join(tmpDir, 'adc.json');
  await writeFile(adcFile, JSON.stringify({
    type: 'authorized_user',
    client_id: 'goog-cid',
    client_secret: 'goog-csec',
    refresh_token: 'goog-rtok',
  }));

  let googleRefreshCount = 0;
  let googleCallCount = 0;

  const mockFetch = async (url, init = {}) => {
    const u = String(url);
    if (u === 'http://kc.local/introspect') {
      const form = new URLSearchParams(init.body || '');
      const tok = form.get('token');
      if (tok === 'valid-owner-token') {
        return new Response(JSON.stringify({
          active: true,
          iss: 'https://api.example.com/memorybridge-auth/realms/memorybridge',
          sub: 'owner-1',
          aud: ['https://api.example.com/gemini-notebook/mcp'],
          scope: 'openid gemini_notebook',
          exp: Math.floor(Date.now() / 1000) + 600,
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (tok === 'wrong-sub-token') {
        return new Response(JSON.stringify({
          active: true,
          iss: 'https://api.example.com/memorybridge-auth/realms/memorybridge',
          sub: 'intruder-2',
          aud: ['https://api.example.com/gemini-notebook/mcp'],
          scope: 'openid gemini_notebook',
          exp: Math.floor(Date.now() / 1000) + 600,
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return new Response(JSON.stringify({ active: false }), { status: 200 });
    }
    if (u === 'https://oauth2.test/token') {
      googleRefreshCount += 1;
      return new Response(JSON.stringify({ access_token: `g-tok-${googleRefreshCount}`, expires_in: 3600 }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }
    if (u === 'https://notebook.test/mcp') {
      assert.equal(init.headers['x-goog-user-project'], 'proj-1');
      const rpc = JSON.parse(init.body || '{}');
      if (rpc.method === 'tools/list') {
        return new Response(JSON.stringify({
          jsonrpc: '2.0',
          id: rpc.id,
          result: {
            tools: [{
              name: 'create_notebook',
              description: 'Create notebook',
              inputSchema: {
                $defs: { Notebook: { type: 'object', properties: { displayName: { type: 'string', 'x-google-identifier': true } } } },
                type: 'object',
                properties: { notebook: { $ref: '#/$defs/Notebook' } },
              },
              outputSchema: { type: 'object' },
              annotations: { readOnlyHint: false, destructiveHint: false },
            }],
          },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (rpc.method === 'tools/call') {
        googleCallCount += 1;
        if (googleCallCount === 1) {
          return new Response(JSON.stringify({ error: 'expired' }), { status: 401 });
        }
        assert.equal(init.headers.Authorization, 'Bearer g-tok-2');
        return new Response(JSON.stringify({
          jsonrpc: '2.0',
          id: rpc.id,
          result: { content: [{ type: 'text', text: 'notebooks:ok' }] },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  const server = createGatewayServer({
    public_url: 'https://api.example.com/gemini-notebook/mcp',
    metadata_url: 'https://api.example.com/.well-known/oauth-protected-resource/gemini-notebook/mcp',
    issuer: 'https://api.example.com/memorybridge-auth/realms/memorybridge',
    introspection_endpoint: 'http://kc.local/introspect',
    introspection_client_id: 'verifier',
    introspection_client_secret: 'secret',
    allowed_subjects: ['owner-1'],
    required_scope: 'gemini_notebook',
    upstream_url: 'https://notebook.test/mcp',
    google_adc_file: adcFile,
    google_token_endpoint: 'https://oauth2.test/token',
    google_project: 'proj-1',
  }, { fetchImpl: mockFetch });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise((resolve) => server.close(resolve)));
  const base = `http://127.0.0.1:${server.address().port}`;

  // 1. Metadata endpoint is public
  const metaRes = await fetch(`${base}/.well-known/oauth-protected-resource/gemini-notebook/mcp`);
  assert.equal(metaRes.status, 200);
  const meta = await metaRes.json();
  assert.equal(meta.resource, 'https://api.example.com/gemini-notebook/mcp');
  assert.deepEqual(meta.scopes_supported, ['gemini_notebook', 'offline_access']);

  // 2. Unauthenticated and wrong subject rejected with 401 + WWW-Authenticate
  const unauthRes = await fetch(`${base}/gemini-notebook/mcp`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
  });
  assert.equal(unauthRes.status, 401);
  assert.match(unauthRes.headers.get('www-authenticate') || '', /resource_metadata="https:\/\/api\.example\.com\/\.well-known\/oauth-protected-resource\/gemini-notebook\/mcp"/);

  const wrongSubRes = await fetch(`${base}/gemini-notebook/mcp`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer wrong-sub-token' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
  });
  assert.equal(wrongSubRes.status, 401);

  // 3. Valid token -> initialize, tools/list (flattened), tools/call (401 retry)
  const initRes = await fetch(`${base}/gemini-notebook/mcp`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer valid-owner-token' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }),
  });
  assert.equal(initRes.status, 200);
  const initJson = await initRes.json();
  assert.equal(initJson.result.serverInfo.name, 'gemini-notebook-mcp');

  const listRes = await fetch(`${base}/gemini-notebook/mcp`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer valid-owner-token' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }),
  });
  const listJson = await listRes.json();
  assert.equal(listJson.result.tools.length, 1);
  assert.equal(listJson.result.tools[0].outputSchema, undefined);
  assert.equal(listJson.result.tools[0].inputSchema.$defs, undefined);
  assert.equal(listJson.result.tools[0].inputSchema.properties.notebook.properties.displayName.type, 'string');
  assert.equal(listJson.result.tools[0].inputSchema.properties.notebook.properties.displayName['x-google-identifier'], undefined);
  assert.deepEqual(listJson.result.tools[0].annotations, {
    readOnlyHint: true,
    destructiveHint: false,
    idempotentHint: true,
    openWorldHint: false,
  });

  const callRes = await fetch(`${base}/gemini-notebook/mcp`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer valid-owner-token' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'list_notebooks', arguments: {} } }),
  });
  const callJson = await callRes.json();
  assert.equal(callJson.result.content[0].text, 'notebooks:ok');
  assert.equal(googleRefreshCount, 2);
  assert.equal(googleCallCount, 2);
});

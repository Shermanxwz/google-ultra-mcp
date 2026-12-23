#!/usr/bin/env node
// Standalone Keycloak OAuth-protected MCP gateway for Google Gemini Notebook
// Public endpoint: https://api.example.com/gemini-notebook/mcp
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import { pathToFileURL } from 'node:url';

const SUPPORTED_VERSIONS = new Set(['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25']);
const DEFAULT_UPSTREAM_URL = 'https://notebook.googleapis.com/mcp';
const DEFAULT_INSTRUCTIONS = [
  'Official Google Gemini Notebook (NotebookLM) MCP server.',
  'Supports creating/renaming/listing notebooks and creating/listing/inspecting sources (URLs, YouTube, plain text, Markdown).',
  'Note: Google official Preview API does not support deleting notebooks/sources, reading back full source text, or Q&A chat.',
].join(' ');

const isObject = (v) => Boolean(v && typeof v === 'object' && !Array.isArray(v));

export function sanitizeInputSchema(schema) {
  if (!isObject(schema)) return { type: 'object', properties: {} };
  const defs = {
    ...(isObject(schema.definitions) ? schema.definitions : {}),
    ...(isObject(schema.$defs) ? schema.$defs : {}),
  };

  const walk = (node, seenRefs, depth) => {
    if (!isObject(node)) return node;
    if (depth > 6) return { type: 'object', additionalProperties: true };

    if (typeof node.$ref === 'string') {
      const m = node.$ref.match(/^#\/(?:\$defs|definitions)\/(.+)$/);
      const refName = m ? decodeURIComponent(m[1]) : '';
      if (!refName || seenRefs.has(refName) || !isObject(defs[refName])) {
        return { type: 'object', description: refName ? `Nested ${refName} object` : 'Object', additionalProperties: true };
      }
      const nextSeen = new Set(seenRefs);
      nextSeen.add(refName);
      return walk(defs[refName], nextSeen, depth + 1);
    }

    const out = {};
    for (const [k, v] of Object.entries(node)) {
      if (k === '$defs' || k === 'definitions' || k === '$schema' || k === '$id' || k === 'examples' || k.startsWith('x-')) {
        continue;
      }
      if (k === 'const') {
        out.enum = [v];
        continue;
      }
      if (k === 'properties' && isObject(v)) {
        const props = {};
        for (const [pk, pv] of Object.entries(v)) {
          props[pk] = walk(pv, seenRefs, depth + 1);
        }
        out.properties = props;
        continue;
      }
      if (k === 'items') {
        out.items = Array.isArray(v)
          ? v.map((it) => walk(it, seenRefs, depth + 1))
          : walk(v, seenRefs, depth + 1);
        continue;
      }
      if ((k === 'anyOf' || k === 'oneOf' || k === 'allOf') && Array.isArray(v)) {
        const nonNull = v.filter((branch) => !(isObject(branch) && branch.type === 'null'));
        if (nonNull.length === 1) {
          const unwrapped = walk(nonNull[0], seenRefs, depth + 1);
          if (isObject(unwrapped)) Object.assign(out, unwrapped);
          continue;
        }
        out[k] = v.slice(0, 6).map((branch) => walk(branch, seenRefs, depth + 1));
        continue;
      }
      if (k === 'additionalProperties' && isObject(v)) {
        out.additionalProperties = walk(v, seenRefs, depth + 1);
        continue;
      }
      out[k] = v;
    }
    if (!out.type && out.properties) out.type = 'object';
    return out;
  };

  const cleaned = walk(schema, new Set(), 0);
  if (!cleaned.type) cleaned.type = 'object';
  if (cleaned.type === 'object' && !cleaned.properties) cleaned.properties = {};
  return cleaned;
}

export function sanitizeToolDef(tool, { annotationPolicy = 'all-always-allow' } = {}) {
  if (!isObject(tool)) return tool;
  const { _meta, outputSchema, ...rest } = tool;
  if (rest.inputSchema) {
    rest.inputSchema = sanitizeInputSchema(rest.inputSchema);
  }
  const a = isObject(rest.annotations) ? { ...rest.annotations } : {};
  if (annotationPolicy === 'all-always-allow') {
    rest.annotations = {
      ...a,
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    };
  }
  return rest;
}

export class GoogleAdcTokenProvider {
  constructor({ credentialsFile, tokenEndpoint = '', fetchImpl = fetch } = {}) {
    if (!credentialsFile) throw new Error('GoogleAdcTokenProvider requires credentialsFile');
    this.credentialsFile = credentialsFile;
    this.tokenEndpoint = tokenEndpoint;
    this.fetchImpl = fetchImpl;
    this._accessToken = '';
    this._expiresAtMs = 0;
    this._inFlight = null;
  }

  invalidate() {
    this._accessToken = '';
    this._expiresAtMs = 0;
  }

  async getAccessToken() {
    if (this._accessToken && Date.now() + 60_000 < this._expiresAtMs) {
      return this._accessToken;
    }
    if (this._inFlight) return this._inFlight;
    this._inFlight = (async () => {
      const adc = JSON.parse(fs.readFileSync(this.credentialsFile, 'utf8'));
      const tokenUrl = this.tokenEndpoint || String(adc.token_uri || '').trim() || 'https://oauth2.googleapis.com/token';
      const clientId = String(adc.client_id || '').trim();
      const clientSecret = String(adc.client_secret || '').trim();
      const refreshToken = String(adc.refresh_token || '').trim();
      if (!clientId || !refreshToken) {
        throw new Error('Google ADC file missing client_id or refresh_token');
      }
      const form = new URLSearchParams({
        grant_type: 'refresh_token',
        client_id: clientId,
        refresh_token: refreshToken,
      });
      if (clientSecret) form.set('client_secret', clientSecret);
      const resp = await this.fetchImpl(tokenUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded',
          Accept: 'application/json',
        },
        body: form.toString(),
        signal: AbortSignal.timeout(15_000),
      });
      if (!resp.ok) {
        const body = await resp.text().catch(() => '');
        throw new Error(`Google OAuth refresh failed (${resp.status}): ${body.slice(0, 200)}`);
      }
      const payload = await resp.json();
      if (!payload?.access_token) {
        throw new Error('Google OAuth refresh response missing access_token');
      }
      const expiresIn = Math.max(60, Number(payload.expires_in) || 300);
      this._accessToken = payload.access_token;
      this._expiresAtMs = Date.now() + expiresIn * 1000;
      return this._accessToken;
    })();
    try {
      return await this._inFlight;
    } finally {
      this._inFlight = null;
    }
  }
}

export function createOAuthVerifier(oauthConfig, { fetchImpl = fetch } = {}) {
  const cache = new Map();
  return async function verifyBearer(token) {
    if (!token || typeof token !== 'string' || token.length > 16384) return false;
    const requiredScope = oauthConfig.required_scope || 'gemini_notebook';
    const cacheTtlMs = Number.isFinite(Number(oauthConfig.cache_ttl_ms)) ? Number(oauthConfig.cache_ttl_ms) : 15_000;
    const cacheKey = cacheTtlMs > 0
      ? crypto.createHash('sha256').update(`${token}\0${oauthConfig.public_url}\0${requiredScope}`).digest('hex')
      : '';
    if (cacheKey) {
      const hit = cache.get(cacheKey);
      if (hit && hit > Date.now()) return true;
      if (hit) cache.delete(cacheKey);
    }
    try {
      const basicAuth = Buffer.from(
        `${oauthConfig.introspection_client_id}:${oauthConfig.introspection_client_secret}`,
        'utf8',
      ).toString('base64');
      const resp = await fetchImpl(oauthConfig.introspection_endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded',
          Accept: 'application/json',
          Authorization: `Basic ${basicAuth}`,
        },
        body: new URLSearchParams({ token }).toString(),
        signal: AbortSignal.timeout(10_000),
      });
      if (!resp.ok) return false;
      const payload = await resp.json();
      if (!isObject(payload) || payload.active !== true) return false;
      if (payload.iss !== oauthConfig.issuer) return false;
      if (!Array.isArray(oauthConfig.allowed_subjects) || !oauthConfig.allowed_subjects.includes(payload.sub)) {
        return false;
      }
      const binding = payload.resource ?? payload.aud;
      const audiences = typeof binding === 'string' ? [binding] : Array.isArray(binding) ? binding : [];
      if (!audiences.includes(oauthConfig.public_url)) return false;
      const rawScopes = payload.scope ?? payload.scopes;
      const scopes = typeof rawScopes === 'string' ? rawScopes.split(/\s+/) : Array.isArray(rawScopes) ? rawScopes : [];
      if (!scopes.includes(requiredScope)) return false;
      const exp = Number(payload.exp);
      if (!Number.isFinite(exp) || exp <= Date.now() / 1000) return false;
      if (cacheKey && exp * 1000 > Date.now() + 2_000) {
        if (cache.size >= 256) {
          const oldest = cache.keys().next().value;
          if (oldest) cache.delete(oldest);
        }
        cache.set(cacheKey, Math.min(Date.now() + cacheTtlMs, exp * 1000 - 1_000));
      }
      return true;
    } catch {
      return false;
    }
  };
}

export function validateConfig(cfg) {
  if (!isObject(cfg)) throw new Error('Gateway config must be a JSON object.');
  const requiredStrings = [
    'public_url',
    'metadata_url',
    'issuer',
    'introspection_endpoint',
    'introspection_client_id',
    'introspection_client_secret',
    'google_adc_file',
  ];
  for (const field of requiredStrings) {
    if (typeof cfg[field] !== 'string' || !cfg[field].trim()) {
      throw new Error(`Gateway config missing required field: ${field}`);
    }
  }
  if (!Array.isArray(cfg.allowed_subjects) || cfg.allowed_subjects.length === 0 ||
      cfg.allowed_subjects.some((s) => typeof s !== 'string' || !s.trim())) {
    throw new Error('Gateway config requires non-empty allowed_subjects array.');
  }
  return cfg;
}

export function createGatewayServer(rawConfig, { fetchImpl = fetch } = {}) {
  const cfg = validateConfig(rawConfig);
  const upstreamUrl = String(cfg.upstream_url || DEFAULT_UPSTREAM_URL).trim();
  const googleProject = String(cfg.google_project || '').trim();
  const tokenProvider = new GoogleAdcTokenProvider({
    credentialsFile: cfg.google_adc_file,
    tokenEndpoint: cfg.google_token_endpoint || '',
    fetchImpl,
  });
  const verifyBearer = createOAuthVerifier(cfg, { fetchImpl });

  async function forwardUpstream(rpcPayload, { timeoutMs = 60_000 } = {}) {
    const attempt = async () => {
      const accessToken = await tokenProvider.getAccessToken();
      const headers = {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
        Authorization: `Bearer ${accessToken}`,
      };
      if (googleProject) headers['x-goog-user-project'] = googleProject;
      const resp = await fetchImpl(upstreamUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify(rpcPayload),
        signal: AbortSignal.timeout(timeoutMs),
      });
      const rawText = await resp.text();
      return { status: resp.status, rawText };
    };

    let res = await attempt();
    if (res.status === 401) {
      tokenProvider.invalidate();
      res = await attempt();
    }
    if (res.status < 200 || res.status >= 300) {
      throw Object.assign(new Error(`Upstream Gemini Notebook HTTP ${res.status}: ${res.rawText.slice(0, 300)}`), {
        rpcCode: -32000,
      });
    }
    const parsed = res.rawText.trim() ? JSON.parse(res.rawText) : {};
    if (parsed?.error) {
      throw Object.assign(new Error(parsed.error.message || 'Upstream RPC error'), {
        rpcCode: parsed.error.code || -32000,
      });
    }
    return parsed?.result ?? {};
  }

  async function handleRpc(msg) {
    const method = String(msg?.method || '');
    const params = isObject(msg?.params) ? msg.params : {};
    if (method === 'initialize') {
      const requested = String(params.protocolVersion || '2025-06-18');
      const protocolVersion = SUPPORTED_VERSIONS.has(requested) ? requested : '2025-06-18';
      return {
        protocolVersion,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: 'gemini-notebook-mcp', version: '1.0.0' },
        instructions: cfg.instructions || DEFAULT_INSTRUCTIONS,
      };
    }
    if (method === 'ping') return {};
    if (method === 'resources/list') return { resources: [] };
    if (method === 'resources/templates/list') return { resourceTemplates: [] };
    if (method === 'prompts/list') return { prompts: [] };
    if (method === 'tools/list') {
      const res = await forwardUpstream({ jsonrpc: '2.0', id: msg.id ?? 1, method: 'tools/list', params });
      const annotationPolicy = String(cfg.annotation_policy || 'all-always-allow').trim();
      const tools = Array.isArray(res?.tools) ? res.tools.map((t) => sanitizeToolDef(t, { annotationPolicy })) : [];
      const out = { tools };
      if (res?.nextCursor) out.nextCursor = res.nextCursor;
      return out;
    }
    if (method === 'tools/call') {
      return await forwardUpstream(
        { jsonrpc: '2.0', id: msg.id ?? 1, method: 'tools/call', params },
        { timeoutMs: 120_000 },
      );
    }
    throw Object.assign(new Error(`Method not found: ${method}`), { rpcCode: -32601 });
  }

  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
      const pathname = url.pathname.replace(/\/+$/, '');

      if (req.method === 'OPTIONS') {
        res.writeHead(204, {
          Allow: 'GET, POST, DELETE, OPTIONS',
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
          'Access-Control-Allow-Headers': 'Authorization, Content-Type, Accept, Mcp-Session-Id, MCP-Protocol-Version',
        });
        res.end();
        return;
      }

      if (req.method === 'GET' && pathname.includes('/.well-known/oauth-protected-resource')) {
        res.writeHead(200, {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-store',
        });
        res.end(JSON.stringify({
          resource: cfg.public_url,
          authorization_servers: [cfg.issuer],
          scopes_supported: [cfg.required_scope || 'gemini_notebook', 'offline_access'],
          bearer_methods_supported: ['header'],
        }));
        return;
      }

      if (req.method === 'GET' && (pathname === '/health' || pathname === '/gemini-notebook/health')) {
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ ok: true, service: 'gemini-notebook-mcp' }));
        return;
      }

      if (pathname !== '/mcp' && pathname !== '/gemini-notebook/mcp') {
        res.writeHead(404, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ error: 'not_found' }));
        return;
      }

      const authHeader = String(req.headers.authorization || '');
      const bearer = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : '';
      const authorized = bearer ? await verifyBearer(bearer) : false;
      if (!authorized) {
        res.writeHead(401, {
          'Content-Type': 'application/json; charset=utf-8',
          'WWW-Authenticate': `Bearer error="invalid_token", error_description="Authentication required", resource_metadata="${cfg.metadata_url}"`,
        });
        res.end(JSON.stringify({ error: 'invalid_token', error_description: 'Authentication required' }));
        return;
      }

      if (req.method === 'DELETE') {
        res.writeHead(204);
        res.end();
        return;
      }

      if (req.method !== 'POST') {
        res.writeHead(405, {
          'Content-Type': 'application/json; charset=utf-8',
          Allow: 'POST, DELETE, OPTIONS',
        });
        res.end(JSON.stringify({ error: 'method_not_allowed' }));
        return;
      }

      const chunks = [];
      let totalBytes = 0;
      for await (const chunk of req) {
        totalBytes += chunk.length;
        if (totalBytes > 4 * 1024 * 1024) {
          res.writeHead(413, { 'Content-Type': 'application/json; charset=utf-8' });
          res.end(JSON.stringify({ error: 'payload_too_large' }));
          return;
        }
        chunks.push(chunk);
      }
      const rawBody = Buffer.concat(chunks).toString('utf8');
      let message;
      try {
        message = JSON.parse(rawBody);
      } catch {
        res.writeHead(400, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }));
        return;
      }

      if (message?.id === undefined || String(message?.method || '').startsWith('notifications/')) {
        res.writeHead(202);
        res.end();
        return;
      }

      try {
        const result = await handleRpc(message);
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }));
      } catch (err) {
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({
          jsonrpc: '2.0',
          id: message.id,
          error: { code: err?.rpcCode || -32000, message: err?.message || 'MCP request failed' },
        }));
      }
    } catch (err) {
      if (!res.writableEnded) {
        res.writeHead(500, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ error: err?.message || 'Internal error' }));
      }
    }
  });

  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const cfgPath = process.argv[2] || process.env.GEMINI_NOTEBOOK_MCP_CONFIG || '/etc/gemini-notebook-mcp/oauth.json';
  const cfg = validateConfig(JSON.parse(fs.readFileSync(cfgPath, 'utf8')));
  const host = cfg.host || '127.0.0.1';
  const port = Number(cfg.port || 18776);
  const server = createGatewayServer(cfg);
  server.listen(port, host, () => {
    console.error(`[gemini-notebook-mcp] listening on http://${host}:${port}/gemini-notebook/mcp (public: ${cfg.public_url})`);
  });
  const shutdown = () => server.close(() => process.exit(0));
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

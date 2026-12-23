# Google Ultra MCP

Connect Google Cloud, hosted Colab, and Gemini Notebook to one MCP client. Start a GGUF model on a GPU when you need it, stream responses through an OpenAI-compatible endpoint, and track usage in [agent-web](https://github.com/Shermanxwz/agent-web).

面向个人和团队的 Google Cloud、Colab 与 Gemini Notebook MCP 服务。一个本地入口可以检查算力和账单、使用托管式笔记本工具、按需启动 GPU 推理，并把运行状态回传至工作区。模型、Google 项目和 OAuth 授权范围均可独立配置。

## Pick an entry point

| Need | Component | What it does |
| --- | --- | --- |
| Cloud inventory | [server.py](server.py) | Runs `gcloud` under your Application Default Credentials (ADC) to inspect projects, Compute Engine and billing. |
| Hosted notebooks | [Colab client](colab_official_mcp.py) | Discovers tools from `https://colaboratory.googleapis.com/mcp`, normalizes schemas, and protects the active inference session. The CLI also provides ephemeral execution and file management. |
| Research sources | [Notebook client](notebook_official_mcp.py) | Exposes Gemini Notebook (NotebookLM) notebook and source operations from `https://notebook.googleapis.com/mcp`. A [standalone Node gateway](packages/gemini-notebook-mcp/server.mjs) is included. |
| GPU inference | [Manager](llm_manager.py) and [worker](colab_llm_worker.py) | Allocates a runtime, loads llama.cpp, starts a loopback OpenSSH forward via `colab ssh --proxy-mode`, reports actual context capacity and releases idle sessions. |
| Remote clients | [OAuth gateway](gateway.py) | Validates issuer, audience, subject, scope and expiry. Provides MCP, streaming inference and live monitor endpoints. |

## Local quick start

Use Python 3.12 on Linux. For live cloud tools, install `gcloud`, `google-colab-cli` (the `colab` command), and OpenSSH under the same service account. Check that `colab --help` lists the commands you intend to use. Grant ADC only the permissions for those services. The Drive cache and Notebook integration require their own appropriate scopes.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
gcloud auth application-default login
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/gcloud/application_default_credentials.json"
# Optionally set GOOGLE_NOTEBOOK_ADC_FILE to a separate authorized-user ADC file.
python server.py
```

Connect a trusted local client to `http://127.0.0.1:18930/mcp`. Inspect the handshake before invoking any tools.

```bash
curl --fail-with-body http://127.0.0.1:18930/mcp \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"demo","version":"1"}}}'
```

The inner listener uses your local credentials and can run code or start billable resources. Keep it on loopback. Use the gateway for remote clients.

## From a model name to a running session

1. Read `colab_usage` and `colab_sessions`. Select a profile. Review the actual GPU policy in [llm_manager.py](llm_manager.py) before starting a session.
2. Call `colab_llm_start` with `{"mode":"daily","idle_timeout_minutes":20}`. A lower `ctx_size` may be supplied. The worker tries smaller contexts when memory is tight.
3. Check `colab_llm_status` until ready. A configured context is a ceiling. Read the live value before submitting a long prompt.
4. Through the authenticated gateway, list `GET /colab-v1/models` and call `POST /colab-v1/chat/completions` with `"model":"colab-daily"`. The SSH endpoint stays on loopback.
5. Call `colab_llm_stop` when finished. Check `colab_sessions` to verify release even if a client disconnected.

| Alias | Default GGUF repository | Quantization | Requested GPU pool |
| --- | --- | --- | --- |
| `colab-daily` | [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/main) | Q4_K_M | L4 |
| `colab-flash` | [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/main) | Q5_K_M | G4, high-memory A100, H100 |
| `colab-max` | [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B-GGUF/tree/main) | Q8_0 | A100 standard |
| `colab-muse` | [Qwen3 32B](https://huggingface.co/Qwen/Qwen3-32B-GGUF/tree/main) | Q6_K | G4, high-memory A100, H100 |

The four defaults are text-only with a 32,768-token target. To customize, copy [models.json](models.json) outside the checkout and set `COLAB_MODELS_CONFIG` to the absolute path in **both** service environments before startup. Keep all four keys. Each row takes `hf_repo`, a single GGUF `model_file`, `min_bytes` and `ctx_size`. Optional `mmproj_file`, `mtp_file`, `lora_file` and `lora_scale` are for compatible models in the same repository. The model catalog, worker payload and optional `colab_drive_sync` CPU job share the validated file list. Cache names must identify one repository unambiguously. Drive synchronization can transfer many gigabytes. Only short-lived Drive access tokens travel to the worker.

## OAuth and monitoring

Run `python gateway.py /etc/google-ultra-gateway/config.json` as a dedicated unprivileged account. Use a private configuration file (mode `0600`) and a writable state directory. Substitute real service values in this example on the host.

```json
{
  "host": "127.0.0.1",
  "port": 18770,
  "upstream_url": "http://127.0.0.1:18930/mcp",
  "public_url": "https://api.example.com/google-ultra/mcp",
  "metadata_url": "https://api.example.com/.well-known/oauth-protected-resource/google-ultra/mcp",
  "issuer": "https://auth.example.com/realms/demo",
  "introspection_endpoint": "https://auth.example.com/realms/demo/protocol/openid-connect/token/introspect",
  "introspection_client_id": "ultra-resource",
  "introspection_client_secret": "REPLACE_LOCALLY",
  "allowed_subjects": ["YOUR_SUBJECT"],
  "required_scope": "google_ultra",
  "state_dir": "/var/lib/google-ultra-gateway"
}
```

Expose the gateway behind TLS. Keep `/colab-monitor/status` and `/gcloud-monitor/status` separate from the power-changing `/colab-monitor/power`. Use dedicated `monitor_oauth` and `colab_infer_oauth` grants with distinct audiences and explicit service subjects. See [monitor tests](tests/test_monitor_oauth.py) and [inference tests](tests/test_colab_infer_oauth.py) for complete fixtures. [colab_infer_bridge.py](colab_infer_bridge.py) exchanges client credentials locally and accepts requests at `127.0.0.1:18771/v1` with a separate channel credential.

For [systemd](deploy/gateway/), provision the `google-ultra` user, its home, a writable state directory, the checkout at `/opt/google-ultra-mcp` and the virtual environment first. Supply the same project, ADC and catalog settings to each unit. The provisioning helpers under `deploy/` target the [MemoryBridge](https://github.com/Shermanxwz/MemoryBridge) Keycloak layout. Review their realm, client and container settings before use. Other OAuth servers can be configured directly.

## 离线验证与运行边界

以下测试使用本地模拟的 OAuth、Colab 和 Notebook 响应，无需登录或分配 GPU。真实运行时先确认项目、授权范围、可用算力和预算。需要视觉输入时，配置与模型匹配的投影文件。关闭推理后再次查看会话列表，确认云端实例已经释放。

```bash
python -m unittest discover -s tests -v
node --test packages/gemini-notebook-mcp/test/server.test.mjs
```

Use Node.js 24 for the standalone Notebook gateway and its tests. [MIT license](LICENSE) covers this project. Model weights and external runtimes retain their respective terms.

#!/usr/bin/env python3
"""Provision the 'gemini_notebook' OAuth scope and audience-bound verifier client in Keycloak."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:18080/memorybridge-auth"
ROOT = "/admin/realms/memorybridge"
SCOPE = "gemini_notebook"
CLIENT = "gemini-notebook-mcp-resource-server"


def container_env(name: str) -> dict[str, str]:
    doc = json.loads(subprocess.check_output(["docker", "inspect", name]))[0]
    return dict(item.split("=", 1) for item in doc["Config"]["Env"] if "=" in item)


def request(path: str, token: str | None = None, data: object = None, method: str | None = None):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    body = None
    if data is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(data).encode("utf-8")
    with urlopen(Request(BASE + path, data=body, headers=headers, method=method), timeout=20) as response:
        raw = response.read(1024 * 1024)
        return json.loads(raw) if raw else None


def admin_token() -> str:
    env = container_env("memorybridge-chatgpt-auth")
    body = urlencode({
        "client_id": "admin-cli",
        "grant_type": "password",
        "username": env["KC_BOOTSTRAP_ADMIN_USERNAME"],
        "password": env["KC_BOOTSTRAP_ADMIN_PASSWORD"],
    }).encode("utf-8")
    with urlopen(Request(BASE + "/realms/master/protocol/openid-connect/token", data=body), timeout=20) as resp:
        return json.load(resp)["access_token"]


def provision(public_url: str, output: Path, adc_file: str, google_project: str) -> None:
    parsed = urlsplit(public_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.path != "/gemini-notebook/mcp":
        raise ValueError("public_url must be https://<domain>/gemini-notebook/mcp")
    metadata_url = f"https://{parsed.hostname}/.well-known/oauth-protected-resource/gemini-notebook/mcp"

    mb_env = container_env("memorybridge-chatgpt")
    owners = [p.strip() for p in mb_env["MEMORYBRIDGE_OAUTH_ALLOWED_SUBJECTS"].split(",") if p.strip()]
    if not owners:
        raise ValueError("owner allowlist is empty")

    token = admin_token()
    scopes = request(ROOT + "/client-scopes", token)
    clients = request(ROOT + "/clients", token)
    policies = request(
        ROOT + "/components?type=org.keycloak.services.clientregistration.policy.ClientRegistrationPolicy",
        token,
    )

    nb_scope = next((s for s in scopes if s["name"] == SCOPE), None)
    if nb_scope is None:
        request(ROOT + "/client-scopes", token, {
            "name": SCOPE,
            "description": "Access Google Gemini Notebook MCP gateway",
            "protocol": "openid-connect",
            "attributes": {
                "include.in.token.scope": "true",
                "display.on.consent.screen": "true",
                "consent.screen.text": "Access Google Gemini Notebook MCP gateway",
            },
        }, "POST")
        nb_scope = next(s for s in request(ROOT + "/client-scopes", token) if s["name"] == SCOPE)

    scope_id = nb_scope["id"]
    mappers = request(ROOT + "/client-scopes/" + scope_id + "/protocol-mappers/models", token)
    for name, audience in (("gemini-notebook-mcp-resource", public_url), ("gemini-notebook-mcp-introspection", CLIENT)):
        if any(m["name"] == name for m in mappers):
            continue
        request(ROOT + "/client-scopes/" + scope_id + "/protocol-mappers/models", token, {
            "name": name,
            "protocol": "openid-connect",
            "protocolMapper": "oidc-audience-mapper",
            "consentRequired": False,
            "config": {
                "id.token.claim": "false",
                "access.token.claim": "true",
                "introspection.token.claim": "true",
                "included.custom.audience": audience,
            },
        }, "POST")

    defaults = request(ROOT + "/default-default-client-scopes", token)
    if any(s["id"] == scope_id for s in defaults):
        request(ROOT + "/default-default-client-scopes/" + scope_id, token, method="DELETE")

    optional = request(ROOT + "/default-optional-client-scopes", token)
    if not any(s["id"] == scope_id for s in optional):
        request(ROOT + "/default-optional-client-scopes/" + scope_id, token, method="PUT")

    for client in clients:
        if client.get("standardFlowEnabled") and client["clientId"] not in (
            "account", "account-console", "security-admin-console", "admin-cli", "realm-management", "broker"
        ):
            if SCOPE not in client.get("defaultClientScopes", []) and SCOPE not in client.get("optionalClientScopes", []):
                request(ROOT + "/clients/" + client["id"] + "/optional-client-scopes/" + scope_id, token, method="PUT")

    for policy in policies:
        if policy["providerId"] == "allowed-client-templates":
            allowed = policy.setdefault("config", {}).setdefault("allowed-client-scopes", [])
            if SCOPE not in allowed:
                allowed.append(SCOPE)
                request(ROOT + "/components/" + policy["id"], token, policy, "PUT")

    resource = next((c for c in clients if c["clientId"] == CLIENT), None)
    if resource is None:
        request(ROOT + "/clients", token, {
            "clientId": CLIENT,
            "name": "Gemini Notebook MCP token verifier",
            "protocol": "openid-connect",
            "publicClient": False,
            "standardFlowEnabled": False,
            "directAccessGrantsEnabled": False,
            "serviceAccountsEnabled": False,
            "fullScopeAllowed": False,
            "defaultClientScopes": [],
        }, "POST")
        resource = next(c for c in request(ROOT + "/clients", token) if c["clientId"] == CLIENT)

    secret = request(ROOT + "/clients/" + resource["id"] + "/client-secret", token)["value"]
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = {
        "public_url": public_url,
        "metadata_url": metadata_url,
        "issuer": mb_env["MEMORYBRIDGE_AUTH_ISSUER"],
        "introspection_endpoint": BASE + "/realms/memorybridge/protocol/openid-connect/token/introspect",
        "introspection_client_id": CLIENT,
        "introspection_client_secret": secret,
        "allowed_subjects": owners,
        "required_scope": SCOPE,
        "upstream_url": "https://notebook.googleapis.com/mcp",
        "google_adc_file": adc_file,
        "google_project": google_project,
        "host": "127.0.0.1",
        "port": 18776,
    }
    output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    os.chmod(output, 0o600)
    print(json.dumps({"ready": True, "scope": SCOPE, "client": CLIENT, "public_url": public_url}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-url", default="https://api.example.com/gemini-notebook/mcp")
    parser.add_argument("--output", type=Path, default=Path("/etc/gemini-notebook-mcp/oauth.json"))
    parser.add_argument("--adc-file", default="/etc/google-ultra-mcp/notebook-adc.json")
    parser.add_argument("--google-project", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    args = parser.parse_args()
    provision(args.public_url, args.output, args.adc_file, args.google_project)

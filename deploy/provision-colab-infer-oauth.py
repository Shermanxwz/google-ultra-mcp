#!/usr/bin/env python3
"""Provision only agent-web's isolated Colab inference OAuth service account.

Requires a verified application-consistent Keycloak backup before --apply.
Never emits passwords, client secrets, channel secrets, access tokens or bodies.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE = 'http://127.0.0.1:18080/memorybridge-auth'
ROOT = '/admin/realms/memorybridge'
CLIENT = 'agent-web-colab-inference'
SCOPES = ('google_ultra_colab_infer',)


class ProvisionError(ValueError):
    """A developer-authored diagnostic that contains no secret response values."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(NoRedirect)


def request(path, *, token=None, data=None, form=None, basic=None, method=None):
    headers = {'Accept': 'application/json'}
    body = None
    if token:
        headers['Authorization'] = 'Bearer ' + token
    if basic:
        headers['Authorization'] = 'Basic ' + base64.b64encode((':'.join(basic)).encode()).decode()
    if data is not None:
        headers['Content-Type'] = 'application/json'
        body = json.dumps(data).encode()
    if form is not None:
        headers['Content-Type'] = 'application/x-www-form-urlencoded'
        body = urlencode(form).encode()
    with OPENER.open(Request(BASE + path, data=body, headers=headers, method=method), timeout=20) as response:
        raw = response.read(1024 * 1024)
        return json.loads(raw) if raw else None


def admin_token():
    container = json.loads(subprocess.check_output(
        ['docker', 'inspect', 'memorybridge-chatgpt-auth'], stderr=subprocess.DEVNULL))[0]
    env = dict(value.split('=', 1) for value in container['Config']['Env'] if '=' in value)
    return request('/realms/master/protocol/openid-connect/token', form={
        'client_id': 'admin-cli', 'grant_type': 'password',
        'username': env['KC_BOOTSTRAP_ADMIN_USERNAME'],
        'password': env['KC_BOOTSTRAP_ADMIN_PASSWORD'],
    })['access_token']


def audience_mapper(name, audience):
    return {'name': name, 'protocol': 'openid-connect', 'protocolMapper': 'oidc-audience-mapper',
            'consentRequired': False, 'config': {'id.token.claim': 'false', 'access.token.claim': 'true',
            'introspection.token.claim': 'true', 'included.custom.audience': audience}}


def verify_existing_client(client):
    expected = {'enabled': True, 'publicClient': False, 'serviceAccountsEnabled': True,
                'standardFlowEnabled': False, 'directAccessGrantsEnabled': False,
                'implicitFlowEnabled': False, 'fullScopeAllowed': False}
    if any(client.get(key, False) != value for key, value in expected.items()):
        raise ProvisionError('Existing dedicated client has unexpected access settings')
    if (client.get('authorizationServicesEnabled') or client.get('redirectUris')
            or client.get('webOrigins') or client.get('protocolMappers')):
        raise ProvisionError('Existing dedicated client has unrelated access settings')
    if client.get('attributes', {}).get('access.token.lifespan') != '300':
        raise ProvisionError('Existing dedicated client has an unexpected token lifetime')


def validate_claims(claims, *, issuer, subject, resource, verifier, forbidden_resources):
    audiences = claims.get('aud', [])
    if isinstance(audiences, str):
        audiences = [audiences]
    if (claims.get('active') is not True or claims.get('iss') != issuer or claims.get('sub') != subject
            or claims.get('client_id', claims.get('azp')) != CLIENT
            or set(str(claims.get('scope', '')).split()) != set(SCOPES)
            or resource not in audiences or any(f in audiences for f in forbidden_resources if f)
            or not set(audiences).issubset({resource, verifier})
            or not isinstance(claims.get('exp'), (int, float))
            or not isinstance(claims.get('iat'), (int, float))
            or not 0 < claims['exp'] - claims['iat'] <= 330):
        raise ProvisionError('Dedicated token does not have the exact expected Colab-infer-only grant')


def remove_new_client_defaults(client_id, account_id, token, *, known_new):
    defaults_path = ROOT + '/clients/' + client_id + '/default-client-scopes'
    defaults = request(defaults_path, token=token)
    mapping_path = ROOT + '/users/' + account_id + '/role-mappings'
    mappings = request(mapping_path, token=token)
    realm_roles = mappings.get('realmMappings', [])
    if not known_new:
        if defaults or realm_roles or mappings.get('clientMappings'):
            raise ProvisionError('Existing dedicated client has defaults or roles; inspect partial state before resuming')
        return
    if (any(scope.get('name') != 'service_account' for scope in defaults)
            or any(role.get('name') != 'default-roles-memorybridge' for role in realm_roles)
            or mappings.get('clientMappings')):
        raise ProvisionError('New dedicated client has unrecognized automatic scopes or roles')
    for scope in defaults:
        request(defaults_path + '/' + scope['id'], token=token, method='DELETE')
    if realm_roles:
        request(mapping_path + '/realm', token=token, data=realm_roles, method='DELETE')
    remaining = request(mapping_path, token=token)
    if request(defaults_path, token=token) or remaining.get('realmMappings') or remaining.get('clientMappings'):
        raise ProvisionError('Dedicated defaults removal could not be verified')


def atomic_private_write(path, text):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        if path.exists():
            stat = path.stat()
            os.chown(temporary, stat.st_uid, stat.st_gid)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def merge_environment(existing, settings):
    lines = []
    for key, value in settings.items():
        if any(character in value for character in '\r\n\0'):
            raise ProvisionError('Environment values must be single-line strings')
    for line in existing.splitlines(keepends=True):
        candidate = line.strip()
        if candidate.startswith('export '):
            candidate = candidate[7:].lstrip()
        key = candidate.split('=', 1)[0].strip() if '=' in candidate else None
        if key not in settings:
            lines.append(line)
    preserved = ''.join(lines)
    if preserved and not preserved.endswith(('\n', '\r')):
        preserved += '\n'
    return preserved + ''.join(key + '=' + value + '\n' for key, value in settings.items())


def provision(args):
    config_path = Path(args.gateway_config)
    config = json.loads(config_path.read_text())
    origin = urlsplit(config['public_url'])
    if origin.scheme != 'https' or not origin.netloc:
        raise ProvisionError('Existing resource must use HTTPS')
    resource = f'{origin.scheme}://{origin.netloc}/google-ultra/colab'
    gateway_base = 'http://127.0.0.1:' + str(int(config.get('port', 18770)))
    if config.get('host', '127.0.0.1') != '127.0.0.1':
        raise ProvisionError('Existing gateway must bind explicit IPv4 loopback')
    verifier = config['introspection_client_id']
    if not args.apply:
        print(json.dumps({'apply': False, 'client': CLIENT, 'scopes': SCOPES,
                          'resource': resource, 'gateway_base': gateway_base, 'backup_required': True}))
        return
    if not args.backup_id:
        raise ProvisionError('A verified Keycloak backup receipt must be supplied')
    token = admin_token()
    clients = request(ROOT + '/clients?' + urlencode({'clientId': CLIENT, 'exact': 'true'}), token=token)
    clients = [c for c in clients if c.get('clientId') == CLIENT]
    if len(clients) > 1:
        raise ProvisionError('Duplicate dedicated clients')
    if args.resume_new_client and (len(clients) != 1 or not args.resume_client_uuid
                                   or clients[0]['id'] != args.resume_client_uuid):
        raise ProvisionError('Resume requires exact previously verified dedicated client UUID')
    scopes = request(ROOT + '/client-scopes', token=token)
    for name in SCOPES:
        matches = [s for s in scopes if s.get('name') == name]
        if len(matches) > 1:
            raise ProvisionError('Duplicate dedicated scopes')
        if not matches:
            request(ROOT + '/client-scopes', token=token, method='POST', data={
                'name': name, 'description': 'agent-web Colab inference only: ' + name,
                'protocol': 'openid-connect',
                'attributes': {'include.in.token.scope': 'true', 'display.on.consent.screen': 'false'},
                'protocolMappers': [audience_mapper('colab-infer-resource', resource),
                                    audience_mapper('colab-infer-verifier', verifier)],
            })
            scopes = request(ROOT + '/client-scopes', token=token)
            matches = [s for s in scopes if s.get('name') == name]
        if len(matches) != 1:
            raise ProvisionError('Cannot verify dedicated scope after creation')
        scope = matches[0]
        mappers = request(ROOT + '/client-scopes/' + scope['id'] + '/protocol-mappers/models', token=token)
        expected = {('colab-infer-resource', resource), ('colab-infer-verifier', verifier)}
        actual = {(m.get('name'), m.get('config', {}).get('included.custom.audience')) for m in mappers
                  if m.get('protocolMapper') == 'oidc-audience-mapper'}
        if len(mappers) != 2 or actual != expected or scope.get('attributes', {}).get('include.in.token.scope') != 'true':
            raise ProvisionError('Existing dedicated scope has unexpected mappers or attributes')
    created = not clients
    if created:
        request(ROOT + '/clients', token=token, method='POST', data={
            'clientId': CLIENT, 'name': 'agent-web Colab GPU inference only',
            'protocol': 'openid-connect', 'enabled': True, 'publicClient': False,
            'serviceAccountsEnabled': True, 'standardFlowEnabled': False,
            'directAccessGrantsEnabled': False, 'implicitFlowEnabled': False,
            'fullScopeAllowed': False, 'authorizationServicesEnabled': False,
            'defaultClientScopes': [], 'optionalClientScopes': list(SCOPES),
            'attributes': {'access.token.lifespan': '300', 'use.refresh.tokens': 'false'},
        })
        clients = request(ROOT + '/clients?' + urlencode({'clientId': CLIENT, 'exact': 'true'}), token=token)
        clients = [c for c in clients if c.get('clientId') == CLIENT]
    if len(clients) != 1:
        raise ProvisionError('Cannot verify dedicated client after creation')
    client = request(ROOT + '/clients/' + clients[0]['id'], token=token)
    verify_existing_client(client)
    optional = request(ROOT + '/clients/' + client['id'] + '/optional-client-scopes', token=token)
    if {s.get('name') for s in optional} != set(SCOPES):
        raise ProvisionError('Dedicated client has unexpected optional scopes')
    account = request(ROOT + '/clients/' + client['id'] + '/service-account-user', token=token)
    remove_new_client_defaults(client['id'], account['id'], token, known_new=created or args.resume_new_client)
    for kind in ('default', 'optional'):
        assigned = request(ROOT + '/clients/' + client['id'] + '/' + kind + '-client-scopes', token=token)
        desired = set() if kind == 'default' else set(SCOPES)
        if {s.get('name') for s in assigned} != desired:
            raise ProvisionError('Dedicated client has unexpected assigned scopes')
    mappings = request(ROOT + '/users/' + account['id'] + '/role-mappings', token=token)
    if mappings.get('realmMappings') or mappings.get('clientMappings'):
        raise ProvisionError('Dedicated service account has role mappings')
    secret = request(ROOT + '/clients/' + client['id'] + '/client-secret', token=token)['value']
    issued = request('/realms/memorybridge/protocol/openid-connect/token', form={
        'grant_type': 'client_credentials', 'client_id': CLIENT, 'client_secret': secret,
        'scope': ' '.join(SCOPES), 'resource': resource})
    if issued.get('refresh_token'):
        raise ProvisionError('Unexpected refresh token issued')
    claims = request('/realms/memorybridge/protocol/openid-connect/token/introspect',
                     form={'token': issued['access_token']}, basic=(verifier, config['introspection_client_secret']))
    monitor_res = (config.get('monitor_oauth') or {}).get('public_url', '')
    validate_claims(claims, issuer=config['issuer'], subject=account['id'], resource=resource,
                    verifier=verifier, forbidden_resources=[config['public_url'], monitor_res])
    config['colab_infer_oauth'] = {'public_url': resource, 'client_id': CLIENT, 'allowed_subjects': [account['id']]}
    atomic_private_write(args.client_secret_file, secret + '\n')
    ch_path = Path(args.channel_secret_file)
    if not ch_path.exists() or not ch_path.read_text(encoding='utf-8').strip():
        atomic_private_write(ch_path, 'sk-colab-oauth-' + secrets.token_urlsafe(32) + '\n')
    else:
        os.chmod(ch_path, 0o600)
    settings = {
        'COLAB_INFER_BRIDGE_HOST': '127.0.0.1',
        'COLAB_INFER_BRIDGE_PORT': str(int(args.bridge_port)),
        'COLAB_INFER_GATEWAY_BASE_URL': gateway_base,
        'COLAB_INFER_TOKEN_URL': BASE + '/realms/memorybridge/protocol/openid-connect/token',
        'COLAB_INFER_CLIENT_ID': CLIENT,
        'COLAB_INFER_CLIENT_SECRET_FILE': str(Path(args.client_secret_file).resolve()),
        'COLAB_INFER_CHANNEL_SECRET_FILE': str(ch_path.resolve()),
        'COLAB_INFER_RESOURCE': resource,
        'COLAB_INFER_SCOPE': ' '.join(SCOPES),
    }
    env_path = Path(args.environment_file)
    existing = env_path.read_bytes().decode('utf-8') if env_path.exists() else ''
    atomic_private_write(env_path, merge_environment(existing, settings))
    atomic_private_write(config_path, json.dumps(config, indent=2) + '\n')
    print(json.dumps({'ok': True, 'client_created': created, 'client_resumed': bool(args.resume_new_client),
                      'client': CLIENT, 'scopes': SCOPES, 'resource': resource, 'gateway_base': gateway_base,
                      'colab_infer_grant_verified': True, 'roles_empty': True,
                      'token_lifetime_seconds': claims['exp'] - claims['iat'],
                      'backup_receipt': args.backup_id, 'restart_performed': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--resume-new-client', action='store_true')
    parser.add_argument('--resume-client-uuid')
    parser.add_argument('--backup-id')
    parser.add_argument('--bridge-port', type=int, default=18771)
    parser.add_argument('--gateway-config', default='/etc/google-ultra-gateway/config.json')
    parser.add_argument('--client-secret-file', required=True)
    parser.add_argument('--channel-secret-file', required=True)
    parser.add_argument('--environment-file', required=True)
    args = parser.parse_args()
    try:
        provision(args)
    except Exception as error:
        print(json.dumps({'ok': False, 'error_type': type(error).__name__,
                          'http_status': error.code if isinstance(error, HTTPError) else None,
                          'reason': str(error) if isinstance(error, ProvisionError) else None,
                          'note': 'No secrets printed; inspect target resource state before retrying writes.'}))
        raise SystemExit(1)


if __name__ == '__main__':
    main()

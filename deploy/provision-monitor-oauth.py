#!/usr/bin/env python3
"""Provision only API-Monitor's authorized status/power service account.

Requires a verified application-consistent Keycloak backup before --apply.
Never emits passwords, client secrets, access tokens or response bodies.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE = 'http://127.0.0.1:18080/memorybridge-auth'
ROOT = '/admin/realms/memorybridge'
CLIENT = 'api-monitor-google-status-power'
SCOPES = ('google_ultra_monitor_read', 'google_ultra_monitor_power')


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
    # Exact existing auth container used by the deployment's existing provisioner.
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


def validate_claims(claims, *, issuer, subject, resource, verifier, full_resource):
    audiences = claims.get('aud', [])
    if isinstance(audiences, str):
        audiences = [audiences]
    if (claims.get('active') is not True or claims.get('iss') != issuer or claims.get('sub') != subject
            or claims.get('client_id', claims.get('azp')) != CLIENT
            or set(str(claims.get('scope', '')).split()) != set(SCOPES)
            or resource not in audiences or full_resource in audiences
            or not set(audiences).issubset({resource, verifier})
            or not isinstance(claims.get('exp'), (int, float))
            or not isinstance(claims.get('iat'), (int, float))
            or not 0 < claims['exp'] - claims['iat'] <= 330):
        raise ProvisionError('Dedicated token does not have the exact expected monitor-only grant')


def remove_new_client_defaults(client_id, account_id, token, *, known_new):
    """Remove only Keycloak's observed defaults from this task's new client.

    A stopped partial creation requires an explicit resume flag after read-only
    verification. Unknown scopes/roles always stop; realm defaults are untouched.
    """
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
    # All defaults are validated before the first removal.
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
    """Replace only this integration's keys, preserving all other settings."""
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
    resource = f'{origin.scheme}://{origin.netloc}/google-ultra/monitor'
    monitor_base = 'http://127.0.0.1:' + str(int(config.get('port', 18770)))
    if config.get('host', '127.0.0.1') != '127.0.0.1':
        raise ProvisionError('Existing gateway must bind the explicit IPv4 loopback used by the panel')
    verifier = config['introspection_client_id']
    if not args.apply:
        print(json.dumps({'apply': False, 'client': CLIENT, 'scopes': SCOPES,
            'resource': resource, 'base_url': monitor_base, 'backup_required': True}))
        return
    if not args.backup_id:
        raise ProvisionError('A verified Keycloak backup receipt must be supplied')
    token = admin_token()
    clients = request(ROOT + '/clients?' + urlencode({'clientId': CLIENT, 'exact': 'true'}), token=token)
    clients = [client for client in clients if client.get('clientId') == CLIENT]
    if len(clients) > 1:
        raise ProvisionError('Duplicate dedicated clients')
    if args.resume_new_client and (len(clients) != 1 or not args.resume_client_uuid
                                  or clients[0]['id'] != args.resume_client_uuid):
        raise ProvisionError('Resume requires the exact previously verified dedicated client UUID; no creation is allowed')
    # These scope objects are not made default/optional for the realm or any other client.
    scopes = request(ROOT + '/client-scopes', token=token)
    ids = []
    for name in SCOPES:
        matches = [scope for scope in scopes if scope.get('name') == name]
        if len(matches) > 1:
            raise ProvisionError('Duplicate dedicated scopes')
        if not matches:
            request(ROOT + '/client-scopes', token=token, method='POST', data={
                'name': name, 'description': 'API-Monitor only: ' + name,
                'protocol': 'openid-connect',
                'attributes': {'include.in.token.scope': 'true', 'display.on.consent.screen': 'false'},
                'protocolMappers': [audience_mapper('api-monitor-resource', resource),
                                    audience_mapper('api-monitor-verifier', verifier)],
            })
            scopes = request(ROOT + '/client-scopes', token=token)
            matches = [scope for scope in scopes if scope.get('name') == name]
        if len(matches) != 1:
            raise ProvisionError('Cannot verify dedicated scope after creation')
        scope = matches[0]
        mappers = request(ROOT + '/client-scopes/' + scope['id'] + '/protocol-mappers/models', token=token)
        expected = {('api-monitor-resource', resource), ('api-monitor-verifier', verifier)}
        actual = {(m.get('name'), m.get('config', {}).get('included.custom.audience')) for m in mappers
                  if m.get('protocolMapper') == 'oidc-audience-mapper'}
        if len(mappers) != 2 or actual != expected or scope.get('attributes', {}).get('include.in.token.scope') != 'true':
            raise ProvisionError('Existing dedicated scope has unexpected mappers or attributes')
        ids.append(scope['id'])
    created = not clients
    if created:
        request(ROOT + '/clients', token=token, method='POST', data={
            'clientId': CLIENT, 'name': 'API-Monitor Google status and power only',
            'protocol': 'openid-connect', 'enabled': True, 'publicClient': False,
            'serviceAccountsEnabled': True, 'standardFlowEnabled': False,
            'directAccessGrantsEnabled': False, 'implicitFlowEnabled': False,
            'fullScopeAllowed': False, 'authorizationServicesEnabled': False,
            'defaultClientScopes': [], 'optionalClientScopes': list(SCOPES),
            'attributes': {'access.token.lifespan': '300', 'use.refresh.tokens': 'false'},
        })
        clients = request(ROOT + '/clients?' + urlencode({'clientId': CLIENT, 'exact': 'true'}), token=token)
        clients = [client for client in clients if client.get('clientId') == CLIENT]
    if len(clients) != 1:
        raise ProvisionError('Cannot verify dedicated client after creation')
    client = request(ROOT + '/clients/' + clients[0]['id'], token=token)
    verify_existing_client(client)
    optional = request(ROOT + '/clients/' + client['id'] + '/optional-client-scopes', token=token)
    if {scope.get('name') for scope in optional} != set(SCOPES):
        raise ProvisionError('Dedicated client has unexpected optional scopes; stop before defaults cleanup')
    account = request(ROOT + '/clients/' + client['id'] + '/service-account-user', token=token)
    remove_new_client_defaults(client['id'], account['id'], token,
                               known_new=created or args.resume_new_client)
    for kind in ('default', 'optional'):
        assigned = request(ROOT + '/clients/' + client['id'] + '/' + kind + '-client-scopes', token=token)
        desired = set() if kind == 'default' else set(SCOPES)
        if {scope.get('name') for scope in assigned} != desired:
            raise ProvisionError('Dedicated client has unexpected assigned scopes')
    mapping_path = ROOT + '/users/' + account['id'] + '/role-mappings'
    mappings = request(mapping_path, token=token)
    if mappings.get('realmMappings') or mappings.get('clientMappings'):
        raise ProvisionError('Dedicated service account has role mappings; stop for review')
    secret = request(ROOT + '/clients/' + client['id'] + '/client-secret', token=token)['value']
    issued = request('/realms/memorybridge/protocol/openid-connect/token', form={
        'grant_type': 'client_credentials', 'client_id': CLIENT, 'client_secret': secret,
        'scope': ' '.join(SCOPES), 'resource': resource})
    if issued.get('refresh_token'):
        raise ProvisionError('Unexpected refresh token issued')
    claims = request('/realms/memorybridge/protocol/openid-connect/token/introspect',
        form={'token': issued['access_token']}, basic=(verifier, config['introspection_client_secret']))
    validate_claims(claims, issuer=config['issuer'], subject=account['id'], resource=resource,
                    verifier=verifier, full_resource=config['public_url'])
    config['monitor_oauth'] = {'public_url': resource, 'client_id': CLIENT, 'allowed_subjects': [account['id']]}
    atomic_private_write(args.secret_file, secret + '\n')
    settings = {
        'GOOGLE_MONITOR_BASE_URL': monitor_base,
        'GOOGLE_MONITOR_TOKEN_URL': BASE + '/realms/memorybridge/protocol/openid-connect/token',
        'GOOGLE_MONITOR_CLIENT_ID': CLIENT, 'GOOGLE_MONITOR_CLIENT_SECRET_FILE': str(Path(args.secret_file).resolve()),
        'GOOGLE_MONITOR_RESOURCE': resource, 'GOOGLE_MONITOR_SCOPE': ' '.join(SCOPES),
    }
    # Only replace this integration's keys; do not clobber the panel's existing .env.
    env_path = Path(args.environment_file)
    existing = env_path.read_bytes().decode('utf-8') if env_path.exists() else ''
    atomic_private_write(env_path, merge_environment(existing, settings))
    atomic_private_write(config_path, json.dumps(config, indent=2) + '\n')
    print(json.dumps({'ok': True, 'client_created': created, 'client_resumed': bool(args.resume_new_client), 'client': CLIENT, 'scopes': SCOPES,
        'resource': resource, 'base_url': monitor_base, 'monitor_grant_verified': True,
        'roles_empty': True, 'token_lifetime_seconds': claims['exp'] - claims['iat'],
        'backup_receipt': args.backup_id, 'restart_performed': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--resume-new-client', action='store_true',
                        help='Only after verifying this task created the dedicated client before a partial failure')
    parser.add_argument('--resume-client-uuid',
                        help='Exact previously verified Keycloak client UUID, required for --resume-new-client')
    parser.add_argument('--backup-id')
    parser.add_argument('--gateway-config', default='/etc/google-ultra-gateway/config.json')
    parser.add_argument('--secret-file', required=True)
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

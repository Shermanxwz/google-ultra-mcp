import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('monitor_provision', Path(__file__).resolve().parents[1] / 'deploy' / 'provision-monitor-oauth.py')
provision = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(provision)


class ProvisionSafetyTests(unittest.TestCase):
    def setUp(self):
        self.expected = dict(issuer='https://issuer.example', subject='monitor-subject',
            resource='https://api.example/google-ultra/monitor', verifier='google-verifier',
            full_resource='https://api.example/google-ultra/mcp')
        self.claims = {'active': True, 'iss': self.expected['issuer'], 'sub': self.expected['subject'],
            'client_id': provision.CLIENT, 'aud': [self.expected['resource'], self.expected['verifier']],
            'scope': ' '.join(provision.SCOPES), 'iat': 1000, 'exp': 1300}

    def test_exact_short_lived_grant_is_accepted(self):
        provision.validate_claims(self.claims, **self.expected)

    def test_extra_or_missing_permissions_fail_closed(self):
        for field, value in [('scope', self.claims['scope'] + ' google_ultra'),
                             ('scope', provision.SCOPES[0]), ('aud', self.claims['aud'] + [self.expected['full_resource']]),
                             ('aud', self.claims['aud'] + ['https://other-resource']),
                             ('sub', 'owner'), ('client_id', 'unrelated-client'), ('exp', 5000),
                             ('active', False), ('iss', 'https://wrong-issuer')]:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    provision.validate_claims(dict(self.claims, **{field: value}), **self.expected)

    def test_existing_client_with_broader_flows_is_not_mutated(self):
        client = {'enabled': True, 'publicClient': False, 'serviceAccountsEnabled': True,
                  'standardFlowEnabled': False, 'directAccessGrantsEnabled': False,
                  'implicitFlowEnabled': False, 'fullScopeAllowed': False,
                  'attributes': {'access.token.lifespan': '300'}}
        provision.verify_existing_client(client)
        for field in ('publicClient', 'standardFlowEnabled', 'directAccessGrantsEnabled',
                      'implicitFlowEnabled', 'fullScopeAllowed', 'authorizationServicesEnabled'):
            with self.assertRaises(ValueError):
                provision.verify_existing_client(dict(client, **{field: True}))

    def test_private_atomic_file_has_no_world_or_group_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'secret'
            provision.atomic_private_write(target, 'fixture\n')
            self.assertEqual(target.read_text(), 'fixture\n')
            self.assertEqual(os.stat(target).st_mode & 0o777, 0o600)
            provision.atomic_private_write(target, 'replacement\n')
            self.assertEqual(target.read_text(), 'replacement\n')
            self.assertEqual(list(Path(temp).iterdir()), [target])

    def test_environment_merge_preserves_other_keys_and_replaces_only_target(self):
        existing = '# kept\r\nOTHER_SECRET=fixture\r\nGOOGLE_MONITOR_SCOPE=old\nexport GOOGLE_MONITOR_SCOPE=duplicate\n'
        result = provision.merge_environment(existing, {'GOOGLE_MONITOR_SCOPE': 'read power'})
        self.assertEqual(result, '# kept\r\nOTHER_SECRET=fixture\r\nGOOGLE_MONITOR_SCOPE=read power\n')
        with self.assertRaises(ValueError):
            provision.merge_environment(existing, {'GOOGLE_MONITOR_SCOPE': 'read\nOTHER=bad'})

    def test_ipv6_only_gateway_fails_before_any_provisioning(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / 'config.json'
            config.write_text(json.dumps({'public_url': 'https://api.example/google-ultra/mcp',
                                          'host': '::1', 'port': 18770}))
            with self.assertRaises(provision.ProvisionError):
                provision.provision(SimpleNamespace(gateway_config=str(config), apply=False))

    def test_known_new_client_removes_only_observed_automatic_defaults(self):
        defaults = [{'id': 'scope-fixture', 'name': 'service_account'}]
        roles = [{'id': 'role-fixture', 'name': 'default-roles-memorybridge'}]
        writes = []
        def api(path, **kwargs):
            if kwargs.get('method') == 'DELETE':
                writes.append(path)
                if path.endswith('/scope-fixture'):
                    defaults.clear()
                else:
                    roles.clear()
                return
            if path.endswith('/default-client-scopes'):
                return defaults.copy()
            return {'realmMappings': roles.copy()} if roles else {}
        with patch.object(provision, 'request', side_effect=api):
            provision.remove_new_client_defaults('client-fixture', 'subject-fixture', 'fixture', known_new=True)
            self.assertEqual(len(writes), 2)
            provision.remove_new_client_defaults('client-fixture', 'subject-fixture', 'fixture', known_new=False)
            self.assertEqual(len(writes), 2)
        self.assertTrue(all('/clients/client-fixture/' in path or '/users/subject-fixture/' in path for path in writes))

    def test_existing_or_unrecognized_defaults_stop_before_any_write(self):
        for known_new, scopes, roles in [
            (False, [{'id': 'x', 'name': 'service_account'}], []),
            (True, [{'id': 'x', 'name': 'email'}], []),
            (True, [{'id': 'x', 'name': 'service_account'}], [{'id': 'r', 'name': 'admin'}]),
        ]:
            calls = []
            def api(path, **kwargs):
                calls.append(kwargs.get('method', 'GET'))
                return scopes if path.endswith('/default-client-scopes') else {'realmMappings': roles}
            with patch.object(provision, 'request', side_effect=api), self.assertRaises(provision.ProvisionError):
                provision.remove_new_client_defaults('client', 'subject', 'fixture', known_new=known_new)
            self.assertEqual(calls, ['GET', 'GET'])

    def test_resume_cannot_create_or_select_a_different_client(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / 'config.json'
            config.write_text(json.dumps({'public_url': 'https://api.example/google-ultra/mcp',
                'host': '127.0.0.1', 'port': 18770, 'introspection_client_id': 'fixture-verifier'}))
            args = SimpleNamespace(gateway_config=str(config), apply=True, backup_id='fixture-backup',
                                   resume_new_client=True, resume_client_uuid='expected-uuid')
            for candidates in ([], [{'id': 'different-uuid', 'clientId': provision.CLIENT}]):
                with patch.object(provision, 'admin_token', return_value='fixture'), \
                     patch.object(provision, 'request', return_value=candidates) as api, \
                     self.assertRaises(provision.ProvisionError):
                    provision.provision(args)
                self.assertEqual(api.call_count, 1)
                self.assertNotIn('method', api.call_args.kwargs)

import json
import os
import sys

import pytest

from weiview.agent.agent_connection import CodexConnection


class ExitingService(CodexConnection):
    def __init__(self, root, diagnostic):
        super().__init__('codex.exe', root)
        self.diagnostic = diagnostic

    def _launch(self, args, env):
        if args[1] == '--version':
            code = 'print("codex-cli 0.163.0")'
        else:
            code = f'import sys; print({self.diagnostic!r}, file=sys.stderr); sys.exit(5)'
        return super()._launch([sys.executable, '-c', code], env)


@pytest.mark.skipif(os.name != 'nt', reason='Windows Codex runtime directory error')
@pytest.mark.parametrize('diagnostic, expected', [
    ('could not create tempdir: Access is denied. (os error 5) at path .codex/tmp/arg0/private-probe',
     'codex_runtime_access_denied'),
    ('could not create other file: Access is denied. (os error 5) at path private-probe',
     'codex_service_error'),
    ('could not create tempdir: (os error 50) at path .codex/tmp/arg0/private-probe',
     'codex_service_error'),
])
def test_owned_cli_startup_diagnostics_do_not_expose_raw_stderr(tmp_path, diagnostic, expected):
    connection = ExitingService(tmp_path, diagnostic)
    try:
        metadata = connection.connect(timeout=5)
        assert metadata['status'] == 'failed' and metadata['version'] == '0.163.0'
        assert metadata['error']['code'] == expected
        assert not metadata['authenticated'] and not metadata['execution_available']
        assert 'private-probe' not in json.dumps(metadata)
    finally:
        connection.close()
    assert not list(tmp_path.iterdir())

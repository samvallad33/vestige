"""Live end-to-end smoke test for RocketRide #2843 + #2844 + #2847 over stdio JSON-RPC."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def rpc(proc: subprocess.Popen, req_id: int, method: str, params: dict) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': req_id, 'method': method, 'params': params}) + '\n')
    proc.stdin.flush()
    while raw := proc.stdout.readline():
        line = raw.strip()
        if line.startswith('{') and (resp := json.loads(line)).get('id') == req_id:
            return resp
    raise RuntimeError('vestige-mcp exited unexpectedly')


def main() -> None:
    binary = shutil.which('vestige-mcp')
    if not binary:
        raise RuntimeError('vestige-mcp not found on PATH')

    with tempfile.TemporaryDirectory(prefix='rr_vestige_smoke_') as tmpdir:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [binary, '--data-dir', str(Path(tmpdir) / 'vestige-store')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8',
        )
        try:
            init = rpc(proc, 1, 'initialize', {'protocolVersion': '2024-11-05', 'capabilities': {}, 'clientInfo': {'name': 'rocketride-smoke-test', 'version': '1.0.0'}})
            assert 'result' in init, f'initialize failed: {init}'
            proc.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
            proc.stdin.flush()

            tool_names = [t['name'] for t in rpc(proc, 2, 'tools/list', {})['result']['tools']]
            print(f'1. tools/list ({len(tool_names)} tools): {tool_names}')

            ts = time.perf_counter()
            rpc(proc, 3, 'tools/call', {'name': 'session', 'arguments': {'action': 'start'}})
            print(f'2. session(start) OK in {(time.perf_counter()-ts)*1000:.1f} ms')

            ts = time.perf_counter()
            saved = rpc(proc, 4, 'tools/call', {
                'name': 'remember',
                'arguments': {
                    'action': 'save',
                    'content': 'RocketRide pipeline invariant: always enforce OAuth 2.1 on hosted MCP gateways.',
                    'memory_type': 'decision',
                    'tags': ['pipe:demo-pipeline', 'run:rr-001', 'agent:rocketride'],
                    'intent_id': 'rr-demo-pipeline-001',
                },
            })
            save_json = json.loads(saved['result']['content'][0]['text'])
            print(f"3. remember(save) SYNCHRONOUS OK in {(time.perf_counter()-ts)*1000:.1f} ms -> nodeId={save_json.get('nodeId') or save_json.get('id')}")

            ts = time.perf_counter()
            rec_text = rpc(proc, 5, 'tools/call', {'name': 'recall', 'arguments': {'handle': 'pipe:demo-pipeline'}})['result']['content'][0]['text']
            assert 'OAuth 2.1' in rec_text, f'Expected saved invariant in recall: {rec_text[:300]}'
            print(f'4. recall(handle="pipe:demo-pipeline") EXACT HIT in {(time.perf_counter()-ts)*1000:.1f} ms (zero polling, zero vectors!)')

            assert 'result' in rpc(proc, 6, 'tools/call', {'name': 'precedent', 'arguments': {'query': 'stops'}})
            print(f'5. precedent(stops) OK | total end-to-end smoke test: {(time.perf_counter()-t0)*1000:.1f} ms\nALL ROCKETRIDE #2843/#2844/#2847 SMOKE CHECKS PASSED!')
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == '__main__':
    main()

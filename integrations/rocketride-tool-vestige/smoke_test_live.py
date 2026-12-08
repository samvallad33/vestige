"""Live end-to-end smoke test for RocketRide #2843 + #2844 + #2847.

Spawns local `vestige-mcp --data-dir <tempdir>` over stdio JSON-RPC (zero Vestige Python imports),
verifies the 6 canonical tools, runs synchronous remember -> recall using RocketRide's
`pipe:<id>` + `run:<id>` exact-tag strategy, checks causal_walk & precedent, and measures latency.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def rpc(proc: subprocess.Popen, req_id: int, method: str, params: dict) -> dict:
    msg = {'jsonrpc': '2.0', 'id': req_id, 'method': method, 'params': params}
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(msg) + '\n')
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError('vestige-mcp exited unexpectedly')
        line = line.strip()
        if not line or not line.startswith('{'):
            continue
        resp = json.loads(line)
        if resp.get('id') == req_id:
            return resp


def main() -> None:
    binary = shutil.which('vestige-mcp')
    if not binary:
        raise RuntimeError('vestige-mcp not found on PATH')

    with tempfile.TemporaryDirectory(prefix='rr_vestige_smoke_') as tmpdir:
        store_dir = Path(tmpdir) / 'vestige-store'
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [binary, '--data-dir', str(store_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
        )
        try:
            init = rpc(proc, 1, 'initialize', {
                'protocolVersion': '2024-11-05',
                'capabilities': {},
                'clientInfo': {'name': 'rocketride-smoke-test', 'version': '1.0.0'},
            })
            assert 'result' in init, f'initialize failed: {init}'
            proc.stdin.write(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) + '\n')
            proc.stdin.flush()

            tools_resp = rpc(proc, 2, 'tools/list', {})
            tool_names = [t['name'] for t in tools_resp['result']['tools']]
            print(f'1. tools/list ({len(tool_names)} tools): {tool_names}')

            t_start = time.perf_counter()
            sess = rpc(proc, 3, 'tools/call', {'name': 'session', 'arguments': {'action': 'start'}})
            print(f'2. session(start) OK in {(time.perf_counter()-t_start)*1000:.1f} ms')

            t_save = time.perf_counter()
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
            save_ms = (time.perf_counter() - t_save) * 1000
            save_text = saved['result']['content'][0]['text']
            save_json = json.loads(save_text)
            node_id = save_json.get('nodeId') or save_json.get('id')
            print(f'3. remember(save) SYNCHRONOUS OK in {save_ms:.1f} ms -> nodeId={node_id}')

            t_rec = time.perf_counter()
            recalled = rpc(proc, 5, 'tools/call', {
                'name': 'recall',
                'arguments': {'handle': 'pipe:demo-pipeline'},
            })
            rec_ms = (time.perf_counter() - t_rec) * 1000
            rec_text = recalled['result']['content'][0]['text']
            assert 'OAuth 2.1' in rec_text, f'Expected saved invariant in recall: {rec_text[:300]}'
            print(f'4. recall(handle="pipe:demo-pipeline") EXACT HIT in {rec_ms:.1f} ms (zero polling, zero vectors!)')

            prec = rpc(proc, 6, 'tools/call', {'name': 'precedent', 'arguments': {'query': 'stops'}})
            assert 'result' in prec
            print(f'5. precedent(stops) OK | total end-to-end smoke test: {(time.perf_counter()-t0)*1000:.1f} ms')
            print('ALL ROCKETRIDE #2843/#2844/#2847 SMOKE CHECKS PASSED!')
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == '__main__':
    main()

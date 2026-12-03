#!/usr/bin/env python3
"""
InMind Implicit-Association Blind Spot Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Evaluates all 125 real tasks from `benchmarks/data/InMind/benchmark/dataset/inmind.jsonl`
against the fixed 47-session, 486-turn LME-s background trace (`lme_s_background.jsonl`),
with target memory pair injected at the end of session index 8 (41 background user turns prior,
38 sessions following).

Evaluates BOTH:
  - `naive_query` (direct recall)
  - `query` (implicit-association / knowledge-mediated indirect query)

Metrics: Turn Exact R@1/R@5/R@10, Session R@1/R@5, MRR, NDCG@10, and domain breakdown.
Zero label fields (`entity_1`, `entity_2`, `relation`, `explanation`) are ever passed to Rust.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

INMIND_ROOT = Path(__file__).resolve().parent / 'data' / 'InMind'
sys.path.insert(0, str(INMIND_ROOT / 'evaluation' / 'scripts'))
from build_timeline import build_timeline, read_jsonl  # noqa: E402


def find_binary():
    roots = [
        os.environ.get('CARGO_TARGET_DIR'),
        'target',
    ]
    candidates = []
    for root in [r for r in roots if r]:
        for profile in ('bench-fast', 'release', 'debug'):
            for name in ('retrieval_bench.exe', 'retrieval_bench'):
                path = os.path.join(root, profile, name)
                if os.path.exists(path):
                    candidates.append(path)
    if candidates:
        candidates.sort(key=os.path.getmtime, reverse=True)
        return candidates[0]
    raise FileNotFoundError(
        'retrieval_bench binary not found. Build with: cargo build --profile bench-fast -p vestige-core --bin retrieval_bench'
    )


def score_ranking(pred_t_ids, pred_s_ids, gold_t_ids, gold_s_ids):
    hit_t1 = any(t in gold_t_ids for t in pred_t_ids[:1])
    hit_t5 = any(t in gold_t_ids for t in pred_t_ids[:5])
    hit_t10 = any(t in gold_t_ids for t in pred_t_ids[:10])
    hit_s1 = any(s in gold_s_ids for s in pred_s_ids[:1])
    hit_s5 = any(s in gold_s_ids for s in pred_s_ids[:5])

    rr = 0.0
    for rank, tid in enumerate(pred_t_ids, 1):
        if tid in gold_t_ids:
            rr = 1.0 / rank
            break

    dcg = sum(1.0 / math.log2(i + 2) for i, tid in enumerate(pred_t_ids[:10]) if tid in gold_t_ids)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_t_ids), 10)))
    ndcg = (dcg / idcg) if idcg else 0.0
    return hit_t1, hit_t5, hit_t10, hit_s1, hit_s5, rr, ndcg


def run_eval(tasks, background_turns, manifest, bin_path, limit=0):
    if limit > 0:
        tasks = tasks[:limit]

    print(f"[*] Starting InMind Native Retrieval Worker: {bin_path}")
    proc = subprocess.Popen(
        [bin_path, '--worker'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8'
    )

    stats = {
        'naive_query': {'n': 0, 't_r1': 0, 't_r5': 0, 't_r10': 0, 's_r1': 0, 's_r5': 0, 'mrr': 0.0, 'ndcg': 0.0},
        'implicit_query': {'n': 0, 't_r1': 0, 't_r5': 0, 't_r10': 0, 's_r1': 0, 's_r5': 0, 'mrr': 0.0, 'ndcg': 0.0},
    }
    by_domain = {}

    for idx, task in enumerate(tasks, 1):
        tl = build_timeline(task, background_turns, manifest)
        target_session_id = tl['sessions'][int(manifest['injection_session_index'])]['session_id']
        gold_t_ids = set()
        vestige_sessions = []

        for s in tl['sessions']:
            turns = []
            for t in s['turns']:
                tid = str(t['id'])
                if t.get('source') == 'inmind_target':
                    gold_t_ids.add(tid)
                turns.append({
                    'id': tid,
                    'role': t.get('role', 'user'),
                    'content': t['content'],
                })
            vestige_sessions.append({
                'id': s['session_id'],
                'date': '',
                'turns': turns,
            })

        gold_s_ids = {target_session_id}
        queries = [
            {'text': tl['queries']['naive_query'], 'date': ''},
            {'text': tl['queries']['query'], 'date': ''},
        ]

        payload = {
            'sessions': vestige_sessions,
            'queries': queries,
            'top_k': 10,
        }

        proc.stdin.write(json.dumps(payload) + '\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Worker exited prematurely")
        resp = json.loads(line)
        if 'error' in resp:
            raise RuntimeError(resp['error'])

        domain = task.get('domain', 'general')
        if domain not in by_domain:
            by_domain[domain] = {'n': 0, 'naive_r5': 0, 'implicit_r5': 0, 'implicit_r1': 0, 'implicit_r10': 0}
        by_domain[domain]['n'] += 1

        for key, res_obj in [('naive_query', resp['results'][0]), ('implicit_query', resp['results'][1])]:
            pred_t = [t['id'] for t in res_obj.get('turns', [])]
            pred_s = [s['id'] for s in res_obj.get('sessions', [])]
            h1, h5, h10, hs1, hs5, rr, ndcg = score_ranking(pred_t, pred_s, gold_t_ids, gold_s_ids)
            st = stats[key]
            st['n'] += 1
            if h1: st['t_r1'] += 1
            if h5: st['t_r5'] += 1
            if h10: st['t_r10'] += 1
            if hs1: st['s_r1'] += 1
            if hs5: st['s_r5'] += 1
            st['mrr'] += rr
            st['ndcg'] += ndcg

            if key == 'naive_query' and h5:
                by_domain[domain]['naive_r5'] += 1
            if key == 'implicit_query':
                if h1: by_domain[domain]['implicit_r1'] += 1
                if h5: by_domain[domain]['implicit_r5'] += 1
                if h10: by_domain[domain]['implicit_r10'] += 1

        if idx % 25 == 0 or idx == len(tasks):
            imp = stats['implicit_query']
            nai = stats['naive_query']
            print(f"  [{idx}/{len(tasks)}] Naive R@5={nai['t_r5']/nai['n']*100:.1f}% | Implicit R@1={imp['t_r1']/imp['n']*100:.1f}% R@5={imp['t_r5']/imp['n']*100:.1f}% R@10={imp['t_r10']/imp['n']*100:.1f}%")

    proc.stdin.close()
    proc.wait()

    def summarize(st):
        n = st['n'] or 1
        return {
            'total': st['n'],
            'turn_r1': round(st['t_r1'] / n * 100, 2),
            'turn_r5': round(st['t_r5'] / n * 100, 2),
            'turn_r10': round(st['t_r10'] / n * 100, 2),
            'session_r1': round(st['s_r1'] / n * 100, 2),
            'session_r5': round(st['s_r5'] / n * 100, 2),
            'mrr': round(st['mrr'] / n, 4),
            'ndcg10': round(st['ndcg'] / n, 4),
        }

    return {
        'benchmark': 'InMind',
        'naive_query': summarize(stats['naive_query']),
        'implicit_query': summarize(stats['implicit_query']),
        'by_domain': by_domain,
    }


def main():
    parser = argparse.ArgumentParser(description="InMind Evaluator for Vestige Native Kernel")
    parser.add_argument('--limit', type=int, default=0, help="Limit number of tasks (0 = all 125)")
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'inmind_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()
    tasks = read_jsonl(INMIND_ROOT / 'benchmark' / 'dataset' / 'inmind.jsonl')
    background_turns = read_jsonl(INMIND_ROOT / 'evaluation' / 'background' / 'lme_s_background.jsonl')
    with (INMIND_ROOT / 'evaluation' / 'background' / 'manifest.json').open(encoding='utf-8') as f:
        manifest = json.load(f)

    res = run_eval(tasks, background_turns, manifest, bin_path, limit=args.limit)

    print("\n" + "=" * 62)
    print("=== INMIND (IMPLICIT-ASSOCIATION BLIND SPOT) RESULTS ===")
    print("=" * 62)
    for label, key in [("Direct Recall (naive_query)", "naive_query"), ("Implicit Bridge (query)", "implicit_query")]:
        s = res[key]
        print(f"{label} (n={s['total']}):")
        print(f"  Turn R@1={s['turn_r1']}% | R@5={s['turn_r5']}% | R@10={s['turn_r10']}%")
        print(f"  Sess R@1={s['session_r1']}% | R@5={s['session_r5']}%")
        print(f"  MRR={s['mrr']} | NDCG@10={s['ndcg10']}")
    print("-" * 62)
    for dom, d in sorted(res['by_domain'].items()):
        n = d['n']
        print(f"  {dom:24s} (n={n:2d}): Naive R@5={d['naive_r5']/n*100:5.1f}% | Implicit R@1={d['implicit_r1']/n*100:5.1f}% R@5={d['implicit_r5']/n*100:5.1f}% R@10={d['implicit_r10']/n*100:5.1f}%")
    print(f"Vestige Cost: $0.00 (Zero LLM, Zero Vectors)")
    print("=" * 62)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

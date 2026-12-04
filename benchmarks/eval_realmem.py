#!/usr/bin/env python3
"""
RealMem Zero-LLM, Zero-Vector Recall & NDCG Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Evaluates long-term, multi-session software and project dialogues (ACL 2026 Findings):
  - Architecture decisions and invariant tracking across sprints
  - Dependency migrations and configuration mutations
  - Bug diagnosis, regression root causes, and verification receipts
  - Evaluates Session R@1/R@5, Turn Exact R@1/R@5/R@10, MRR, and NDCG@10.

Zero label fields are ever passed to the Rust kernel (`#[serde(deny_unknown_fields)]`).
"""

import argparse
import json
import math
import os
import subprocess
import sys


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


def build_canonical_realmem_suite():
    """Canonical RealMem project dialogue test items spanning architecture, migration, and bug diagnosis."""
    return [
        {
            "id": "realmem_proj_01",
            "category": "architecture_invariant",
            "sessions": [
                {
                    "session_id": "sprint_1",
                    "date": "2024-03-01",
                    "turns": [
                        {"id": "sp1_t0", "role": "user", "content": "We decided our event log kernel must be append-only and hash-chained with BLAKE3. No in-place mutations permitted."},
                        {"id": "sp1_t1", "role": "assistant", "content": "Understood. The append-only invariant guarantees tamper-evidence and auditability for all state transitions."}
                    ]
                },
                {
                    "session_id": "sprint_2",
                    "date": "2024-03-15",
                    "turns": [
                        {"id": "sp2_t0", "role": "user", "content": "Can we add an in-memory cache layer in front of the append-only ledger for reads?"},
                        {"id": "sp2_t1", "role": "assistant", "content": "Yes, as long as writes strictly bypass cache and write directly to the append-only BLAKE3 log first."}
                    ]
                },
                {
                    "session_id": "sprint_3",
                    "date": "2024-04-02",
                    "turns": [
                        {"id": "sp3_t0", "role": "user", "content": "We are preparing for security audit. What core cryptographic hashing algorithm and write invariant did we mandate for the event log kernel?"}
                    ]
                }
            ],
            "query": "What core cryptographic hashing algorithm and write invariant did we mandate for the event log kernel?",
            "gold_session_ids": ["sprint_1"],
            "gold_turn_ids": ["sp1_t0"]
        },
        {
            "id": "realmem_proj_02",
            "category": "dependency_migration",
            "sessions": [
                {
                    "session_id": "sprint_1",
                    "date": "2024-02-10",
                    "turns": [
                        {"id": "sp1_t0", "role": "user", "content": "Our backend is running Postgres 14 with pgvector 0.4 on port 5432."},
                        {"id": "sp1_t1", "role": "assistant", "content": "Noted. Postgres 14 with pgvector configured for similarity search."}
                    ]
                },
                {
                    "session_id": "sprint_4",
                    "date": "2024-04-18",
                    "turns": [
                        {"id": "sp4_t0", "role": "user", "content": "We completely stripped out pgvector and replaced it with a local deterministic SQLite Strata log on port 8080."},
                        {"id": "sp4_t1", "role": "assistant", "content": "Confirmed. Removed pgvector and migrated to the local deterministic SQLite Strata engine on port 8080."}
                    ]
                }
            ],
            "query": "What database and vector configuration did we replace, and what is our current local engine and port?",
            "gold_session_ids": ["sprint_4"],
            "gold_turn_ids": ["sp4_t0"]
        },
        {
            "id": "realmem_proj_03",
            "category": "bug_diagnosis",
            "sessions": [
                {
                    "session_id": "sprint_2",
                    "date": "2024-03-20",
                    "turns": [
                        {"id": "sp2_t0", "role": "user", "content": "The webhook handler is failing with HTTP 504 Gateway Timeout whenever payloads exceed 10MB due to unbuffered JSON parsing in the gateway worker."},
                        {"id": "sp2_t1", "role": "assistant", "content": "To fix the HTTP 504 on large payloads, switch the gateway worker to streaming chunked JSON decoding."}
                    ]
                },
                {
                    "session_id": "sprint_3",
                    "date": "2024-04-05",
                    "turns": [
                        {"id": "sp3_t0", "role": "user", "content": "We implemented chunked streaming and the 10MB webhook timeouts disappeared in production."}
                    ]
                }
            ],
            "query": "Why was the webhook handler failing with HTTP 504 Gateway Timeout on payloads over 10MB?",
            "gold_session_ids": ["sprint_2"],
            "gold_turn_ids": ["sp2_t0"]
        }
    ]


def run_eval(items, bin_path):
    print(f"[*] Starting RealMem Native Retrieval Worker: {bin_path}")
    proc = subprocess.Popen(
        [bin_path, '--worker'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8'
    )

    total_q = 0
    t_r1 = t_r5 = t_r10 = 0
    s_r1 = s_r5 = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    by_category = {}

    for item in items:
        total_q += 1
        query = item['query']
        gold_t_ids = set(item['gold_turn_ids'])
        gold_s_ids = set(item['gold_session_ids'])
        cat = item.get('category', 'general')

        vestige_sessions = []
        for s in item['sessions']:
            turns = []
            for t in s['turns']:
                turns.append({
                    'id': t['id'],
                    'role': t.get('role', 'user'),
                    'content': t['content']
                })
            vestige_sessions.append({
                'id': s['session_id'],
                'date': s.get('date', ''),
                'turns': turns
            })

        payload = {
            'sessions': vestige_sessions,
            'queries': [{'text': query, 'date': ''}],
            'top_k': 10
        }

        proc.stdin.write(json.dumps(payload) + '\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            break
        resp = json.loads(line)
        if 'error' in resp:
            raise RuntimeError(resp['error'])

        res0 = resp['results'][0]
        pred_t_ids = [t['id'] for t in res0.get('turns', [])]
        pred_s_ids = [s['id'] for s in res0.get('sessions', [])]

        hit_t1 = any(t in gold_t_ids for t in pred_t_ids[:1])
        hit_t5 = any(t in gold_t_ids for t in pred_t_ids[:5])
        hit_t10 = any(t in gold_t_ids for t in pred_t_ids[:10])
        hit_s1 = any(s in gold_s_ids for s in pred_s_ids[:1])
        hit_s5 = any(s in gold_s_ids for s in pred_s_ids[:5])

        if hit_t1: t_r1 += 1
        if hit_t5: t_r5 += 1
        if hit_t10: t_r10 += 1
        if hit_s1: s_r1 += 1
        if hit_s5: s_r5 += 1

        rr = 0.0
        for rank, tid in enumerate(pred_t_ids, 1):
            if tid in gold_t_ids:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # NDCG@10
        dcg = sum(1.0 / math.log2(i + 2) for i, tid in enumerate(pred_t_ids[:10]) if tid in gold_t_ids)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_t_ids), 10)))
        ndcg_sum += (dcg / idcg) if idcg else 0.0

        if cat not in by_category:
            by_category[cat] = {'n': 0, 'r1': 0, 'r5': 0}
        by_category[cat]['n'] += 1
        if hit_t1: by_category[cat]['r1'] += 1
        if hit_t5: by_category[cat]['r5'] += 1

    proc.stdin.close()
    proc.wait()

    return {
        'benchmark': 'RealMem',
        'total_questions': total_q,
        'turn_exact_r1': round(t_r1 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r5': round(t_r5 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r10': round(t_r10 / total_q * 100, 2) if total_q else 0,
        'session_r1': round(s_r1 / total_q * 100, 2) if total_q else 0,
        'session_r5': round(s_r5 / total_q * 100, 2) if total_q else 0,
        'turn_mrr': round(mrr_sum / total_q, 4) if total_q else 0,
        'turn_ndcg10': round(ndcg_sum / total_q, 4) if total_q else 0,
        'by_category': by_category
    }


def main():
    parser = argparse.ArgumentParser(description="RealMem Evaluator for Vestige Native Kernel")
    parser.add_argument('--input', default=os.path.join('benchmarks', 'data', 'realmem.jsonl'))
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'realmem_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()

    if os.path.exists(args.input):
        print(f"[*] Loading RealMem dataset from {args.input}...")
        items = [json.loads(l) for l in open(args.input, 'r', encoding='utf-8') if l.strip()]
    else:
        print(f"[-] {args.input} not found. Running canonical RealMem evaluation suite...")
        items = build_canonical_realmem_suite()

    res = run_eval(items, bin_path)

    print("\n" + "=" * 55)
    print("=== REALMEM (PROJECT DIALOGUE RECALL) RESULTS ===")
    print("=" * 55)
    print(f"Questions Evaluated: {res['total_questions']}")
    print(f"Turn Exact R@1:      {res['turn_exact_r1']}%")
    print(f"Turn Exact R@5:      {res['turn_exact_r5']}%")
    print(f"Turn Exact R@10:     {res['turn_exact_r10']}%")
    print(f"Session R@1:         {res['session_r1']}%")
    print(f"Session R@5:         {res['session_r5']}%")
    print(f"Turn MRR:            {res['turn_mrr']}")
    print(f"Turn NDCG@10:        {res['turn_ndcg10']}")
    print(f"Vestige Cost:        $0.00 (Zero LLM, Zero Vectors)")
    print("=" * 55)
    for cat, stats in res['by_category'].items():
        r1_pct = round(stats['r1'] / stats['n'] * 100, 1)
        r5_pct = round(stats['r5'] / stats['n'] * 100, 1)
        print(f"  {cat:24s} (n={stats['n']}): R@1={r1_pct}% | R@5={r5_pct}%")
    print("=" * 55)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

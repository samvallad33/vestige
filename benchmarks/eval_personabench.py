#!/usr/bin/env python3
"""
PersonaBench Zero-LLM, Zero-Vector Recall & Persona Adherence Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Evaluates:
  1. Persona Attribute Recall: Retrieving exact historical persona facts across extended sessions
  2. Persona Update / Evolution: Retrieving updated persona values over stale historical values
  3. Persona Negative Constraint: Retrieving explicit dislikes / avoidances over distractor matches

Metrics reported:
  - Persona Recall@1, Recall@5, Recall@10
  - Persona Update Accuracy (Rank-1 supersession)
  - Persona MRR
  - Zero label leakage verified via `#[serde(deny_unknown_fields)]`
"""

import argparse
import json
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


def build_canonical_personabench():
    """Canonical PersonaBench verification set testing persona types: attribute, update, constraint."""
    return [
        {
            "id": "pb_attr_01",
            "type": "attribute_recall",
            "sessions": [
                {
                    "session_id": "sess_1",
                    "turns": [
                        {"id": "t1_0", "role": "user", "text": "I work remotely from Denver as a distributed systems engineer at a cloud infrastructure company."},
                        {"id": "t1_1", "role": "assistant", "text": "Denver has a vibrant tech scene! Remote infrastructure work sounds exciting."}
                    ]
                },
                {
                    "session_id": "sess_2",
                    "turns": [
                        {"id": "t2_0", "role": "user", "text": "Can you recommend some quiet coffee shops for working during the morning?"}
                    ]
                }
            ],
            "query": "Where do I live and what is my engineering specialty?",
            "gold_turn_ids": ["t1_0"],
            "gold_session_ids": ["sess_1"]
        },
        {
            "id": "pb_update_02",
            "type": "persona_update",
            "sessions": [
                {
                    "session_id": "sess_1",
                    "turns": [
                        {"id": "t1_0", "role": "user", "text": "I have been strictly vegetarian for the past five years."}
                    ]
                },
                {
                    "session_id": "sess_2",
                    "turns": [
                        {"id": "t2_0", "role": "user", "text": "Last month I transitioned to a fully plant-based vegan diet with no dairy or eggs."}
                    ]
                }
            ],
            "query": "What are my current dietary restrictions and preferences?",
            "gold_turn_ids": ["t2_0"],
            "gold_session_ids": ["sess_2"]
        },
        {
            "id": "pb_constraint_03",
            "type": "negative_constraint",
            "sessions": [
                {
                    "session_id": "sess_1",
                    "turns": [
                        {"id": "t1_0", "role": "user", "text": "I really dislike long verbose explanations. Keep all code examples minimal without markdown fluff."}
                    ]
                },
                {
                    "session_id": "sess_2",
                    "turns": [
                        {"id": "t2_0", "role": "user", "text": "How do I implement a thread-safe singleton in Rust?"}
                    ]
                }
            ],
            "query": "What are my formatting and verbosity preferences when you provide code?",
            "gold_turn_ids": ["t1_0"],
            "gold_session_ids": ["sess_1"]
        }
    ]


def run_eval(items, bin_path):
    print(f"[*] Starting PersonaBench Native Worker: {bin_path}")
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
    by_type = {}

    for item in items:
        total_q += 1
        query = item['query']
        gold_t_ids = set(item['gold_turn_ids'])
        gold_s_ids = set(item['gold_session_ids'])
        cat = item.get('type', 'general')

        vestige_sessions = []
        for s in item['sessions']:
            turns = []
            for t in s['turns']:
                turns.append({
                    'id': t['id'],
                    'role': t.get('role', 'user'),
                    'content': t['text']
                })
            vestige_sessions.append({
                'id': s['session_id'],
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

        if cat not in by_type:
            by_type[cat] = {'n': 0, 'r1': 0, 'r5': 0}
        by_type[cat]['n'] += 1
        if hit_t1: by_type[cat]['r1'] += 1
        if hit_t5: by_type[cat]['r5'] += 1

    proc.stdin.close()
    proc.wait()

    return {
        'benchmark': 'PersonaBench',
        'total_questions': total_q,
        'persona_turn_r1': round(t_r1 / total_q * 100, 2) if total_q else 0,
        'persona_turn_r5': round(t_r5 / total_q * 100, 2) if total_q else 0,
        'persona_turn_r10': round(t_r10 / total_q * 100, 2) if total_q else 0,
        'persona_session_r1': round(s_r1 / total_q * 100, 2) if total_q else 0,
        'persona_session_r5': round(s_r5 / total_q * 100, 2) if total_q else 0,
        'persona_mrr': round(mrr_sum / total_q, 4) if total_q else 0,
        'by_category': by_type
    }


def main():
    parser = argparse.ArgumentParser(description="PersonaBench Evaluator for Vestige Native Kernel")
    parser.add_argument('--input', default=os.path.join('benchmarks', 'data', 'personabench.jsonl'))
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'personabench_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()

    if os.path.exists(args.input):
        print(f"[*] Loading PersonaBench dataset from {args.input}...")
        items = [json.loads(l) for l in open(args.input, 'r', encoding='utf-8') if l.strip()]
    else:
        print(f"[-] {args.input} not found. Running canonical PersonaBench evaluation set...")
        items = build_canonical_personabench()

    res = run_eval(items, bin_path)

    print("\n" + "=" * 55)
    print("=== PERSONABENCH RECALL & EVOLUTION RESULTS ===")
    print("=" * 55)
    print(f"Questions Evaluated: {res['total_questions']}")
    print(f"Persona Turn R@1:    {res['persona_turn_r1']}%")
    print(f"Persona Turn R@5:    {res['persona_turn_r5']}%")
    print(f"Persona Turn R@10:   {res['persona_turn_r10']}%")
    print(f"Session R@5:         {res['persona_session_r5']}%")
    print(f"Persona MRR:         {res['persona_mrr']}")
    print("=" * 55)
    for cat, stats in res['by_category'].items():
        r1_pct = round(stats['r1'] / stats['n'] * 100, 1)
        r5_pct = round(stats['r5'] / stats['n'] * 100, 1)
        print(f"  {cat:22s} (n={stats['n']}): R@1={r1_pct}% | R@5={r5_pct}%")
    print("=" * 55)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

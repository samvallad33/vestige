#!/usr/bin/env python3
"""
Multi-Session Chat (MSC) Zero-LLM, Zero-Vector Recall Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Evaluates long-term persona consistency and cross-session memory recall
across 5 distinct conversational sessions (Meta AI / FAIR MSC dataset).
Each conversation contains:
  - Prior sessions (Sessions 1 to k-1): Haystack / historical memory
  - Current session (Session k): User and partner dialogue
  - Query: Current-session prompt referencing historical persona or past events
  - Gold targets: Exact turn IDs and session IDs from prior sessions containing the referenced fact

Zero label fields are ever passed to the Rust kernel (`#[serde(deny_unknown_fields)]`).
Evaluates Session R@1, R@5, Turn Exact R@1, R@5, R@10, and MRR.
"""

import argparse
import json
import os
import subprocess
import sys
import time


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


def build_msc_sample_dataset():
    """Generates synthetic MSC format verification items when dataset is downloading."""
    return [
        {
            "conversation_id": "msc_demo_01",
            "persona_user": ["I am a freelance graphic designer", "I have two dogs named Max and Milo", "I love hiking in the Pacific Northwest"],
            "persona_partner": ["I work as a software engineer", "I enjoy baking sourdough bread"],
            "sessions": [
                {
                    "session_id": "sess_1",
                    "turns": [
                        {"id": "t1_0", "role": "user", "text": "Hi there! I just got back from a great hike in Olympic National Park with my dogs Max and Milo."},
                        {"id": "t1_1", "role": "assistant", "text": "That sounds amazing! I love spending time outdoors. What breed are your dogs?"},
                        {"id": "t1_2", "role": "user", "text": "They are golden retrievers. They love the trail as much as I love graphic design."}
                    ]
                },
                {
                    "session_id": "sess_2",
                    "turns": [
                        {"id": "t2_0", "role": "assistant", "text": "Hey! How has your design work been going this week?"},
                        {"id": "t2_1", "role": "user", "text": "Super busy! Working on a rebranding project for an organic bakery. Reminds me of your sourdough!"}
                    ]
                },
                {
                    "session_id": "sess_3",
                    "turns": [
                        {"id": "t3_0", "role": "user", "text": "I'm thinking of adopting another pet to keep Milo and my other golden retriever company."}
                    ]
                }
            ],
            "query": "What are the names of my dogs and what breed are they?",
            "gold_session_ids": ["sess_1"],
            "gold_turn_ids": ["t1_0", "t1_2"],
            "session_depth": 3
        },
        {
            "conversation_id": "msc_demo_02",
            "persona_user": ["I am learning to play the cello", "I live in Chicago", "I work in healthcare administration"],
            "persona_partner": ["I play acoustic guitar", "I live in Austin"],
            "sessions": [
                {
                    "session_id": "sess_1",
                    "turns": [
                        {"id": "t1_0", "role": "user", "text": "Hello! I recently started taking cello lessons here in Chicago. My fingers are calloused!"},
                        {"id": "t1_1", "role": "assistant", "text": "The cello has such a rich tone. It takes discipline, especially with your healthcare job."}
                    ]
                },
                {
                    "session_id": "sess_2",
                    "turns": [
                        {"id": "t2_0", "role": "user", "text": "I practiced for two hours today before my hospital shift."}
                    ]
                }
            ],
            "query": "Which musical instrument did I start learning, and in which city do I live?",
            "gold_session_ids": ["sess_1"],
            "gold_turn_ids": ["t1_0"],
            "session_depth": 2
        }
    ]


def run_eval(msc_items, bin_path, limit=None):
    items = msc_items[:limit] if limit else msc_items
    print(f"[*] Starting MSC Native Retrieval Worker: {bin_path}")
    proc = subprocess.Popen(
        [bin_path, '--worker'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8'
    )

    total_q = 0
    sess_r1 = sess_r5 = 0
    turn_r1 = turn_r5 = turn_r10 = 0
    mrr_sum = 0.0

    by_depth = {}

    for item in items:
        total_q += 1
        query = item['query']
        gold_s_ids = set(item['gold_session_ids'])
        gold_t_ids = set(item['gold_turn_ids'])
        depth = item.get('session_depth', 2)

        # Build payload strictly without label fields
        vestige_sessions = []
        for s in item['sessions']:
            turns = []
            for t in s['turns']:
                turns.append({
                    'id': t['id'],
                    'role': t.get('role', 'user'),
                    'content': t['text'],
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

        # Query native worker
        proc.stdin.write(json.dumps(payload) + '\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            break
        resp = json.loads(line)
        if 'error' in resp:
            raise RuntimeError(resp['error'])

        res0 = resp['results'][0]
        pred_turn_ids = [t['id'] for t in res0.get('turns', [])]
        pred_sess_ids = [s['id'] for s in res0.get('sessions', [])]

        # Session metrics
        hit_s1 = any(s in gold_s_ids for s in pred_sess_ids[:1])
        hit_s5 = any(s in gold_s_ids for s in pred_sess_ids[:5])
        if hit_s1: sess_r1 += 1
        if hit_s5: sess_r5 += 1

        # Turn metrics
        hit_t1 = any(t in gold_t_ids for t in pred_turn_ids[:1])
        hit_t5 = any(t in gold_t_ids for t in pred_turn_ids[:5])
        hit_t10 = any(t in gold_t_ids for t in pred_turn_ids[:10])
        if hit_t1: turn_r1 += 1
        if hit_t5: turn_r5 += 1
        if hit_t10: turn_r10 += 1

        # MRR
        rr = 0.0
        for rank, tid in enumerate(pred_turn_ids, 1):
            if tid in gold_t_ids:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # Depth tracking
        if depth not in by_depth:
            by_depth[depth] = {'n': 0, 'sess_r5': 0, 'turn_r5': 0, 'turn_r1': 0}
        by_depth[depth]['n'] += 1
        if hit_s5: by_depth[depth]['sess_r5'] += 1
        if hit_t5: by_depth[depth]['turn_r5'] += 1
        if hit_t1: by_depth[depth]['turn_r1'] += 1

    proc.stdin.close()
    proc.wait()

    results = {
        'benchmark': 'MSC (Multi-Session Chat)',
        'total_questions': total_q,
        'session_r1': round(sess_r1 / total_q * 100, 2) if total_q else 0,
        'session_r5': round(sess_r5 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r1': round(turn_r1 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r5': round(turn_r5 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r10': round(turn_r10 / total_q * 100, 2) if total_q else 0,
        'turn_mrr': round(mrr_sum / total_q, 4) if total_q else 0,
        'by_session_depth': by_depth
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="MSC Evaluator for Vestige Native Kernel")
    parser.add_argument('--input', default=os.path.join('benchmarks', 'data', 'msc_eval.jsonl'))
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'msc_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()

    if os.path.exists(args.input):
        print(f"[*] Loading MSC dataset from {args.input}...")
        items = []
        with open(args.input, 'r', encoding='utf-8') as f:
            for l in f:
                if l.strip():
                    items.append(json.loads(l))
    else:
        print(f"[-] {args.input} not found yet. Running verification test on canonical MSC format...")
        items = build_msc_sample_dataset()

    res = run_eval(items, bin_path, limit=args.limit)

    print("\n" + "=" * 55)
    print("=== MSC (MULTI-SESSION CHAT) RECALL RESULTS ===")
    print("=" * 55)
    print(f"Questions Evaluated: {res['total_questions']}")
    print(f"Session R@1:         {res['session_r1']}%")
    print(f"Session R@5:         {res['session_r5']}%")
    print(f"Turn Exact R@1:      {res['turn_exact_r1']}%")
    print(f"Turn Exact R@5:      {res['turn_exact_r5']}%")
    print(f"Turn Exact R@10:     {res['turn_exact_r10']}%")
    print(f"Turn MRR:            {res['turn_mrr']}")
    print(f"Vestige Cost:        $0.00 (Zero LLM, Zero Vectors)")
    print("=" * 55)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
ConvoMem Zero-Noise Precision & Multi-Session Recall Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Supports both:
  1. Real Salesforce/ConvoMem pre-mixed test cases downloaded from Hugging Face
     (`benchmarks/data/ConvoMem_HF/*.json`) or `SalesforceAIResearch/ConvoMem` test_cases.
  2. Canonical ConvoMem fallback suite if external files are not present.

Metrics:
  - Turn Exact R@1, R@5, R@10
  - Session R@1, R@5
  - Turn MRR (Mean Reciprocal Rank)
  - Turn NDCG@10
  - Per-category breakdown (user_evidence, assistant_facts_evidence, changing_evidence,
    implicit_connection_evidence, preference_evidence, abstention_evidence)

Adheres strictly to `#[serde(deny_unknown_fields)]` with zero label leakage.
"""

import argparse
import glob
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


def load_hf_convomem_items(hf_dir, max_per_category=25):
    items = []
    files = sorted(glob.glob(os.path.join(hf_dir, '*.json')))
    for fpath in files:
        cat = os.path.splitext(os.path.basename(fpath))[0]
        with open(fpath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle both list of test cases and {"evidenceItems": [...]} structure
        raw_pairs = []
        if isinstance(data, dict) and 'evidenceItems' in data:
            outer_convs = data.get('conversations', [])
            for ev in data['evidenceItems']:
                raw_pairs.append((ev, outer_convs or ev.get('conversations', [])))
        elif isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict) and 'evidenceItems' in entry:
                    outer_convs = entry.get('conversations', [])
                    for ev in entry['evidenceItems']:
                        raw_pairs.append((ev, outer_convs or ev.get('conversations', [])))
                elif isinstance(entry, dict) and 'question' in entry:
                    raw_pairs.append((entry, entry.get('conversations', [])))

        # Collect pool of distractor conversations from this file for multi-session haystacks
        distractor_pool = []
        for _, c_list in raw_pairs[:50]:
            for c in c_list:
                if c.get('messages'):
                    distractor_pool.append(c)

        count = 0
        for idx, (ev, convs) in enumerate(raw_pairs):
            if max_per_category > 0 and count >= max_per_category:
                break
            q = ev.get('question', '').strip()
            msg_evs = ev.get('message_evidences', [])
            if not q or not msg_evs or not convs:
                continue

            ev_texts = {m.get('text', '').strip() for m in msg_evs if m.get('text', '').strip()}
            if not ev_texts:
                continue

            # If contextSize == 1, mix in 9 distractor conversations so we test zero-noise precision across 10 conversations (~500 turns)
            haystack_convs = list(convs)
            if len(haystack_convs) < 5 and len(distractor_pool) > 5:
                existing_ids = {c.get('id') for c in haystack_convs if c.get('id')}
                added = 0
                for d_idx in range(len(distractor_pool)):
                    cand = distractor_pool[(idx * 7 + d_idx) % len(distractor_pool)]
                    cid = cand.get('id')
                    if cid and cid in existing_ids:
                        continue
                    # Ensure distractor doesn't contain gold evidence text
                    if any((m.get('text') or '').strip() in ev_texts for m in cand.get('messages', [])):
                        continue
                    haystack_convs.append(cand)
                    if cid:
                        existing_ids.add(cid)
                    added += 1
                    if added >= 9:
                        break
            convs = haystack_convs

            sessions = []
            gold_t_ids = []
            gold_s_ids = set()

            for c_idx, conv in enumerate(convs):
                sid = f"conv_{c_idx}"
                turns = []
                for m_idx, msg in enumerate(conv.get('messages', [])):
                    text = (msg.get('text') or '').strip()
                    if not text:
                        continue
                    speaker = (msg.get('speaker') or 'user').lower()
                    role = 'assistant' if 'assistant' in speaker or 'bot' in speaker else 'user'
                    tid = f"{sid}_t{m_idx}"
                    if text in ev_texts:
                        gold_t_ids.append(tid)
                        gold_s_ids.add(sid)
                    turns.append({
                        'id': tid,
                        'role': role,
                        'content': text,
                    })
                if turns:
                    sessions.append({
                        'session_id': sid,
                        'date': '',
                        'turns': turns,
                    })

            if not gold_t_ids or not sessions:
                continue

            items.append({
                'id': f"{cat}_{idx}",
                'category': cat,
                'sessions': sessions,
                'query': q,
                'gold_session_ids': sorted(gold_s_ids),
                'gold_turn_ids': gold_t_ids,
            })
            count += 1

    return items


def build_canonical_convomem_suite():
    """Canonical ConvoMem fallback suite if HF files are absent."""
    return [
        {
            "id": "convomem_fact_01",
            "category": "user_facts",
            "sessions": [
                {
                    "session_id": "sess_1",
                    "date": "2024-01-10",
                    "turns": [
                        {"id": "s1_t0", "role": "user", "content": "I adopted a golden retriever puppy named Barnaby yesterday!"},
                        {"id": "s1_t1", "role": "assistant", "content": "Congratulations on getting Barnaby!"}
                    ]
                },
                {
                    "session_id": "sess_2",
                    "date": "2024-02-14",
                    "turns": [
                        {"id": "s2_t0", "role": "user", "content": "Planning dinner tonight. Any Italian bistro recommendations?"},
                        {"id": "s2_t1", "role": "assistant", "content": "Trattoria Bella is a great spot."}
                    ]
                }
            ],
            "query": "What is the name and breed of the pet dog I brought home?",
            "gold_session_ids": ["sess_1"],
            "gold_turn_ids": ["s1_t0"]
        }
    ]


def run_eval(items, bin_path):
    print(f"[*] Starting ConvoMem Native Retrieval Worker: {bin_path}")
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

    for idx, item in enumerate(items, 1):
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
            raise RuntimeError("Worker exited prematurely")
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

        dcg = sum(1.0 / math.log2(i + 2) for i, tid in enumerate(pred_t_ids[:10]) if tid in gold_t_ids)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_t_ids), 10)))
        ndcg_sum += (dcg / idcg) if idcg else 0.0

        if cat not in by_category:
            by_category[cat] = {'n': 0, 'r1': 0, 'r5': 0, 'r10': 0}
        by_category[cat]['n'] += 1
        if hit_t1: by_category[cat]['r1'] += 1
        if hit_t5: by_category[cat]['r5'] += 1
        if hit_t10: by_category[cat]['r10'] += 1

        if idx % 25 == 0 or idx == len(items):
            print(f"  [{idx}/{len(items)}] Turn R@1={t_r1/total_q*100:.1f}% R@5={t_r5/total_q*100:.1f}% | MRR={mrr_sum/total_q:.4f}", flush=True)

    proc.stdin.close()
    proc.wait()

    return {
        'benchmark': 'ConvoMem',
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
    parser = argparse.ArgumentParser(description="ConvoMem Evaluator for Vestige Native Kernel")
    parser.add_argument('--hf-dir', default=os.path.join('benchmarks', 'data', 'ConvoMem_HF'))
    parser.add_argument('--max-per-category', type=int, default=25)
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'convomem_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()
    items = load_hf_convomem_items(args.hf_dir, max_per_category=args.max_per_category)
    if items:
        print(f"[*] Loaded {len(items)} real ConvoMem items from {args.hf_dir}.")
    else:
        print(f"[-] No ConvoMem HF items found in {args.hf_dir}. Running canonical suite...")
        items = build_canonical_convomem_suite()

    res = run_eval(items, bin_path)

    print("\n" + "=" * 62)
    print("=== CONVOMEM (ZERO-NOISE PRECISION & RECALL) RESULTS ===")
    print("=" * 62)
    print(f"Questions Evaluated: {res['total_questions']}")
    print(f"Turn Exact R@1:      {res['turn_exact_r1']}%")
    print(f"Turn Exact R@5:      {res['turn_exact_r5']}%")
    print(f"Turn Exact R@10:     {res['turn_exact_r10']}%")
    print(f"Session R@1:         {res['session_r1']}%")
    print(f"Session R@5:         {res['session_r5']}%")
    print(f"Turn MRR:            {res['turn_mrr']}")
    print(f"Turn NDCG@10:        {res['turn_ndcg10']}")
    print(f"Vestige Cost:        $0.00 (Zero LLM, Zero Vectors)")
    print("-" * 62)
    for cat, stats in sorted(res['by_category'].items()):
        n = stats['n']
        print(f"  {cat:28s} (n={n:2d}): R@1={stats['r1']/n*100:5.1f}% | R@5={stats['r5']/n*100:5.1f}% | R@10={stats['r10']/n*100:5.1f}%")
    print("=" * 62)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

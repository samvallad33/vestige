#!/usr/bin/env python3
"""
LongMemEval Temporal Supersession & Reasoning Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Evaluates `knowledge-update` (78 questions) and `temporal-reasoning` (133 questions)
from `benchmarks/data/longmemeval_s_cleaned.json` (211 total temporal & supersession queries).

Metrics:
  - Session R@1 / R@5 / R@10 (Any-hit and All-hit)
  - Turn Exact R@1 / R@5 / R@10 (for items with turn-level `has_answer` annotations)
  - MRR & NDCG@10
  - Breakdown by `knowledge-update` (temporal supersession) vs `temporal-reasoning`

Adheres strictly to `#[serde(deny_unknown_fields)]` with zero label leakage.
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


def run_eval(items, bin_path, limit=0):
    if limit > 0:
        items = items[:limit]

    print(f"[*] Starting LongMemEval Temporal Native Worker: {bin_path}")
    proc = subprocess.Popen(
        [bin_path, '--worker'],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8'
    )

    total = 0
    s_any1 = s_any5 = s_any10 = 0
    s_all5 = s_all10 = 0
    t_any1 = t_any5 = t_any10 = 0
    t_total = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    by_type = {}

    for idx, item in enumerate(items, 1):
        total += 1
        qtype = item['question_type']
        qtext = item['question']
        qdate = item.get('question_date', '')
        gold_s_ids = set(item['answer_session_ids'])

        vestige_sessions = []
        gold_t_ids = set()

        for s_idx, (sid, sdate, turns) in enumerate(zip(
            item['haystack_session_ids'],
            item['haystack_dates'],
            item['haystack_sessions']
        )):
            v_turns = []
            for t_idx, t in enumerate(turns):
                tid = f"{sid}_t{t_idx}"
                if t.get('has_answer', False):
                    gold_t_ids.add(tid)
                v_turns.append({
                    'id': tid,
                    'role': t.get('role', 'user'),
                    'content': t['content'],
                })
            vestige_sessions.append({
                'id': sid,
                'date': sdate,
                'turns': v_turns,
            })

        payload = {
            'sessions': vestige_sessions,
            'queries': [{'text': qtext, 'date': qdate}],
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

        res0 = resp['results'][0]
        pred_s = [s['id'] for s in res0.get('sessions', [])]
        pred_t = [t['id'] for t in res0.get('turns', [])]

        hs1 = any(s in gold_s_ids for s in pred_s[:1])
        hs5 = any(s in gold_s_ids for s in pred_s[:5])
        hs10 = any(s in gold_s_ids for s in pred_s[:10])
        hall5 = gold_s_ids.issubset(set(pred_s[:5]))
        hall10 = gold_s_ids.issubset(set(pred_s[:10]))

        if hs1: s_any1 += 1
        if hs5: s_any5 += 1
        if hs10: s_any10 += 1
        if hall5: s_all5 += 1
        if hall10: s_all10 += 1

        rr = 0.0
        for rank, sid in enumerate(pred_s, 1):
            if sid in gold_s_ids:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        dcg = sum(1.0 / math.log2(i + 2) for i, sid in enumerate(pred_s[:10]) if sid in gold_s_ids)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_s_ids), 10)))
        ndcg_sum += (dcg / idcg) if idcg else 0.0

        ht1 = ht5 = ht10 = False
        if gold_t_ids:
            t_total += 1
            ht1 = any(t in gold_t_ids for t in pred_t[:1])
            ht5 = any(t in gold_t_ids for t in pred_t[:5])
            ht10 = any(t in gold_t_ids for t in pred_t[:10])
            if ht1: t_any1 += 1
            if ht5: t_any5 += 1
            if ht10: t_any10 += 1

        if qtype not in by_type:
            by_type[qtype] = {
                'n': 0, 's_any1': 0, 's_any5': 0, 's_any10': 0,
                's_all5': 0, 't_n': 0, 't_any1': 0, 't_any5': 0,
            }
        bt = by_type[qtype]
        bt['n'] += 1
        if hs1: bt['s_any1'] += 1
        if hs5: bt['s_any5'] += 1
        if hs10: bt['s_any10'] += 1
        if hall5: bt['s_all5'] += 1
        if gold_t_ids:
            bt['t_n'] += 1
            if ht1: bt['t_any1'] += 1
            if ht5: bt['t_any5'] += 1

        if idx % 25 == 0 or idx == len(items):
            print(f"  [{idx}/{len(items)}] Sess Any@1={s_any1/total*100:.1f}% Any@5={s_any5/total*100:.1f}% All@5={s_all5/total*100:.1f}% | MRR={mrr_sum/total:.4f}", flush=True)

    proc.stdin.close()
    proc.wait()

    return {
        'benchmark': 'LongMemEval_Temporal_Supersession',
        'total_questions': total,
        'session_any_r1': round(s_any1 / total * 100, 2) if total else 0,
        'session_any_r5': round(s_any5 / total * 100, 2) if total else 0,
        'session_any_r10': round(s_any10 / total * 100, 2) if total else 0,
        'session_all_r5': round(s_all5 / total * 100, 2) if total else 0,
        'session_all_r10': round(s_all10 / total * 100, 2) if total else 0,
        'turn_any_r1': round(t_any1 / t_total * 100, 2) if t_total else 0,
        'turn_any_r5': round(t_any5 / t_total * 100, 2) if t_total else 0,
        'turn_any_r10': round(t_any10 / t_total * 100, 2) if t_total else 0,
        'session_mrr': round(mrr_sum / total, 4) if total else 0,
        'session_ndcg10': round(ndcg_sum / total, 4) if total else 0,
        'by_type': by_type,
    }


def main():
    parser = argparse.ArgumentParser(description="LongMemEval Temporal Supersession Evaluator")
    parser.add_argument('--input', default=os.path.join('benchmarks', 'data', 'longmemeval_s_cleaned.json'))
    parser.add_argument('--limit', type=int, default=0, help="Limit total questions (0 = all 211)")
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'longmemeval_temporal_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()
    with open(args.input, 'r', encoding='utf-8') as f:
        all_items = json.load(f)

    target_types = {'knowledge-update', 'temporal-reasoning'}
    items = [x for x in all_items if x.get('question_type') in target_types]
    print(f"[*] Filtered {len(items)} Temporal Supersession & Reasoning items from {args.input}.")

    res = run_eval(items, bin_path, limit=args.limit)

    print("\n" + "=" * 64)
    print("=== LONGMEMEVAL (TEMPORAL SUPERSESSION & REASONING) RESULTS ===")
    print("=" * 64)
    print(f"Questions Evaluated: {res['total_questions']}")
    print(f"Session Any R@1:     {res['session_any_r1']}%")
    print(f"Session Any R@5:     {res['session_any_r5']}%")
    print(f"Session Any R@10:    {res['session_any_r10']}%")
    print(f"Session All R@5:     {res['session_all_r5']}%")
    print(f"Turn Exact Any R@1:  {res['turn_any_r1']}%")
    print(f"Turn Exact Any R@5:  {res['turn_any_r5']}%")
    print(f"Turn Exact Any R@10: {res['turn_any_r10']}%")
    print(f"Session MRR:         {res['session_mrr']}")
    print(f"Session NDCG@10:     {res['session_ndcg10']}")
    print(f"Vestige Cost:        $0.00 (Zero LLM, Zero Vectors)")
    print("-" * 64)
    for qtype, st in res['by_type'].items():
        n = st['n']
        tn = st['t_n'] or 1
        print(f"  {qtype:20s} (n={n:3d}): Sess Any@1={st['s_any1']/n*100:5.1f}% Any@5={st['s_any5']/n*100:5.1f}% All@5={st['s_all5']/n*100:5.1f}% | Turn R@1={st['t_any1']/tn*100:5.1f}% R@5={st['t_any5']/tn*100:5.1f}%")
    print("=" * 64)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
STATE-Bench Mutable Agent State Evaluator
for the compiled Vestige native retrieval worker (`retrieval_bench --worker`).

Evaluates real enterprise task trajectories from `benchmarks/data/STATE-Bench/datasets/train_task_trajectories/`
across three domains:
  - customer_support (returns, refunds, exchanges, warranties, cancellations)
  - shopping_assistant (cart updates, promos, loyalty redemption, compatibility)
  - travel (flight, hotel, car rental bookings, cancellations, fee reasoning)

For each test case:
  - Builds a multi-session enterprise memory bank (target trajectory + distractor trajectories).
  - Serializes user turns, assistant replies, and tool call execution receipts (`tool_calls`).
  - Strips the final confirmation turn and `[TASK_DONE]` marker from the indexed bank, and uses
    the final user state-confirmation/verification message as the query to retrieve the exact
    state-mutating turn(s) and session from the enterprise haystack.

Metrics: Turn Exact R@1/R@5/R@10, Session R@1/R@5, MRR, NDCG@10, and domain breakdown.
Adheres strictly to `#[serde(deny_unknown_fields)]` with zero label leakage.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

STATEBENCH_DATA = Path(__file__).resolve().parent / 'data' / 'STATE-Bench' / 'datasets' / 'train_task_trajectories'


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


def format_tool_calls(tool_calls):
    if not tool_calls:
        return ""
    parts = []
    for tc in tool_calls:
        name = tc.get('name', 'tool')
        args = json.dumps(tc.get('arguments', {}), ensure_ascii=False)
        res = json.dumps(tc.get('result', {}), ensure_ascii=False)
        # Keep concise but preserve all IDs, amounts, and status fields
        if len(res) > 1200:
            res = res[:1200] + "..."
        parts.append(f"[tool_call {name}({args}) -> {res}]")
    return "\n".join(parts)


def trajectory_to_session(traj_path, domain, session_id, strip_last_qa=False):
    with open(traj_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    conv = data.get('conversation', [])
    # Drop system prompt and trailing [TASK_DONE]
    filtered = [m for m in conv if m.get('role') != 'system' and m.get('content', '').strip() != '[TASK_DONE]']

    query_text = None
    if strip_last_qa and len(filtered) >= 3:
        # Find the last user message to serve as the state-verification query
        last_user_idx = None
        for i in range(len(filtered) - 1, -1, -1):
            if filtered[i].get('role') == 'user' and len(filtered[i].get('content', '').strip()) > 20:
                last_user_idx = i
                break
        if last_user_idx is not None and last_user_idx >= 2:
            query_text = filtered[last_user_idx]['content'].strip()
            filtered = filtered[:last_user_idx]

    turns = []
    tool_turn_ids = []
    for idx, msg in enumerate(filtered):
        role = msg.get('role', 'user')
        content = (msg.get('content') or '').strip()
        tc_str = format_tool_calls(msg.get('tool_calls'))
        full_content = f"{content}\n{tc_str}".strip() if tc_str else content
        if not full_content:
            continue
        tid = f"{session_id}_t{idx}"
        if msg.get('tool_calls'):
            tool_turn_ids.append(tid)
        turns.append({
            'id': tid,
            'role': role,
            'content': full_content,
        })

    return {
        'id': session_id,
        'date': '',
        'turns': turns,
    }, query_text, tool_turn_ids


def build_eval_episodes(domains=('customer_support', 'shopping_assistant', 'travel'), distractors_per_case=9, max_per_domain=30):
    rng = random.Random(42)
    all_trajs = []
    for dom in domains:
        dom_dir = STATEBENCH_DATA / dom
        if not dom_dir.exists():
            continue
        files = sorted(dom_dir.glob('*.json'))
        for p in files:
            all_trajs.append((dom, p))

    by_dom = {d: [x for x in all_trajs if x[0] == d] for d in domains}
    episodes = []

    for dom in domains:
        dom_trajs = by_dom.get(dom, [])
        if max_per_domain > 0:
            dom_trajs = dom_trajs[:max_per_domain]
        for idx, (_, target_path) in enumerate(dom_trajs):
            target_sid = f"{dom}_{target_path.stem}"
            target_sess, query_text, tool_turn_ids = trajectory_to_session(
                target_path, dom, target_sid, strip_last_qa=True
            )
            if not query_text or not tool_turn_ids or not target_sess['turns']:
                continue

            # Sample distractors from all domains (excluding target)
            pool = [x for x in all_trajs if x[1] != target_path]
            sampled = rng.sample(pool, min(distractors_per_case, len(pool)))
            sessions = []
            for d_dom, d_path in sampled:
                d_sid = f"{d_dom}_{d_path.stem}"
                d_sess, _, _ = trajectory_to_session(d_path, d_dom, d_sid, strip_last_qa=False)
                if d_sess['turns']:
                    sessions.append(d_sess)

            # Insert target session at deterministic pseudo-random position
            pos = idx % (len(sessions) + 1)
            sessions.insert(pos, target_sess)

            episodes.append({
                'id': target_sid,
                'domain': dom,
                'sessions': sessions,
                'query': query_text,
                'gold_session_ids': [target_sid],
                'gold_turn_ids': tool_turn_ids,
            })

    return episodes


def run_eval(episodes, bin_path):
    print(f"[*] Starting STATE-Bench Native Retrieval Worker: {bin_path}")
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
    by_domain = {}

    for idx, ep in enumerate(episodes, 1):
        total_q += 1
        gold_t_ids = set(ep['gold_turn_ids'])
        gold_s_ids = set(ep['gold_session_ids'])
        dom = ep['domain']

        payload = {
            'sessions': ep['sessions'],
            'queries': [{'text': ep['query'], 'date': ''}],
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
        pred_t = [t['id'] for t in res0.get('turns', [])]
        pred_s = [s['id'] for s in res0.get('sessions', [])]

        h1 = any(t in gold_t_ids for t in pred_t[:1])
        h5 = any(t in gold_t_ids for t in pred_t[:5])
        h10 = any(t in gold_t_ids for t in pred_t[:10])
        hs1 = any(s in gold_s_ids for s in pred_s[:1])
        hs5 = any(s in gold_s_ids for s in pred_s[:5])

        if h1: t_r1 += 1
        if h5: t_r5 += 1
        if h10: t_r10 += 1
        if hs1: s_r1 += 1
        if hs5: s_r5 += 1

        rr = 0.0
        for rank, tid in enumerate(pred_t, 1):
            if tid in gold_t_ids:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        dcg = sum(1.0 / math.log2(i + 2) for i, tid in enumerate(pred_t[:10]) if tid in gold_t_ids)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_t_ids), 10)))
        ndcg_sum += (dcg / idcg) if idcg else 0.0

        if dom not in by_domain:
            by_domain[dom] = {'n': 0, 't_r1': 0, 't_r5': 0, 's_r1': 0, 's_r5': 0}
        by_domain[dom]['n'] += 1
        if h1: by_domain[dom]['t_r1'] += 1
        if h5: by_domain[dom]['t_r5'] += 1
        if hs1: by_domain[dom]['s_r1'] += 1
        if hs5: by_domain[dom]['s_r5'] += 1

        if idx % 30 == 0 or idx == len(episodes):
            print(f"  [{idx}/{len(episodes)}] Turn R@1={t_r1/total_q*100:.1f}% R@5={t_r5/total_q*100:.1f}% | Sess R@1={s_r1/total_q*100:.1f}% R@5={s_r5/total_q*100:.1f}%", flush=True)

    proc.stdin.close()
    proc.wait()

    return {
        'benchmark': 'STATE-Bench',
        'total_questions': total_q,
        'turn_exact_r1': round(t_r1 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r5': round(t_r5 / total_q * 100, 2) if total_q else 0,
        'turn_exact_r10': round(t_r10 / total_q * 100, 2) if total_q else 0,
        'session_r1': round(s_r1 / total_q * 100, 2) if total_q else 0,
        'session_r5': round(s_r5 / total_q * 100, 2) if total_q else 0,
        'turn_mrr': round(mrr_sum / total_q, 4) if total_q else 0,
        'turn_ndcg10': round(ndcg_sum / total_q, 4) if total_q else 0,
        'by_domain': by_domain,
    }


def main():
    parser = argparse.ArgumentParser(description="STATE-Bench Evaluator for Vestige Native Kernel")
    parser.add_argument('--max-per-domain', type=int, default=30, help="Max tasks per domain (0 = all 100)")
    parser.add_argument('--distractors', type=int, default=9, help="Distractor trajectories per episode")
    parser.add_argument('--out', default=os.path.join('benchmarks', 'results', 'statebench_recall.json'))
    args = parser.parse_args()

    bin_path = find_binary()
    episodes = build_eval_episodes(
        distractors_per_case=args.distractors,
        max_per_domain=args.max_per_domain,
    )
    print(f"[*] Built {len(episodes)} multi-session STATE-Bench episodes across 3 enterprise domains.")
    res = run_eval(episodes, bin_path)

    print("\n" + "=" * 62)
    print("=== STATE-BENCH (MUTABLE AGENT STATE) RESULTS ===")
    print("=" * 62)
    print(f"Episodes Evaluated:  {res['total_questions']}")
    print(f"Turn Exact R@1:      {res['turn_exact_r1']}%")
    print(f"Turn Exact R@5:      {res['turn_exact_r5']}%")
    print(f"Turn Exact R@10:     {res['turn_exact_r10']}%")
    print(f"Session R@1:         {res['session_r1']}%")
    print(f"Session R@5:         {res['session_r5']}%")
    print(f"Turn MRR:            {res['turn_mrr']}")
    print(f"Turn NDCG@10:        {res['turn_ndcg10']}")
    print(f"Vestige Cost:        $0.00 (Zero LLM, Zero Vectors)")
    print("-" * 62)
    for dom, st in res['by_domain'].items():
        n = st['n']
        print(f"  {dom:22s} (n={n:2d}): Turn R@1={st['t_r1']/n*100:5.1f}% R@5={st['t_r5']/n*100:5.1f}% | Sess R@1={st['s_r1']/n*100:5.1f}% R@5={st['s_r5']/n*100:5.1f}%")
    print("=" * 62)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print(f"[+] Results saved to {args.out}")


if __name__ == '__main__':
    main()

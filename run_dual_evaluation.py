"""
Dual Evaluation: Keyword Matching vs LLM-as-Judge
===================================================
Runs BOTH evaluation methods on the same held-out benchmark data to
quantify exactly how much keyword matching undercounts factual recall.

Usage:
    python run_dual_evaluation.py
    python run_dual_evaluation.py --benchmark insurance_claim.json
    python run_dual_evaluation.py --judge-mode per_fact
"""

import json
import time
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from statistics import mean
from datetime import datetime

from llm_client import LLMClient
from memory_policies import (
    Policy0_Stateless,
    Policy1_NaiveVector,
    Policy2_BufferedWindow,
    Policy3_Summarization,
    Policy4_Hybrid,
)
from policy5_adaptive import Policy5_Adaptive
from llm_judge import LLMJudge, evaluate_turn_keyword
import config


def load_benchmark(path: str) -> List[Dict]:
    with open(path, 'r') as f:
        return json.load(f)


def get_all_policies() -> List[Tuple]:
    """Return (factory_fn, name) for P0-P5."""
    policies = [
        (lambda: Policy0_Stateless(), "P0: Stateless"),
        (lambda: Policy1_NaiveVector(top_k=config.RETRIEVAL_K), "P1: NaiveVector"),
        (lambda: Policy2_BufferedWindow(window_size=config.BUFFER_K), "P2: BufferedWindow"),
        (lambda: Policy3_Summarization(recent_window=config.SUMMARY_RECENT_WINDOW), "P3: Summarization"),
        (lambda: Policy4_Hybrid(
            buffer_size=config.HYBRID_BUFFER_SIZE,
            summarize_threshold=config.HYBRID_SUMMARIZE_THRESHOLD), "P4: Hybrid"),
        (lambda: Policy5_Adaptive(mode='rule'), "P5: Adaptive (Rule)"),
    ]
    # Try adding P5 ML
    try:
        p5_ml = Policy5_Adaptive(mode='ml')
        if p5_ml.model is not None:
            policies.append((lambda: Policy5_Adaptive(mode='ml'), "P5: Adaptive (ML)"))
    except Exception:
        pass
    return policies


def run_dual_eval(benchmark_path: str = "insurance_claim.json",
                  judge_mode: str = "batch",
                  verbose: bool = True):
    """
    Run every policy on the held-out benchmark, scoring each turn with
    BOTH keyword matching and LLM-as-Judge, then compare the two.
    """
    print("\n" + "█" * 60)
    print("DUAL EVALUATION: Keyword Matching vs LLM-as-Judge")
    print("█" * 60)

    benchmark = load_benchmark(benchmark_path)
    scenario_name = Path(benchmark_path).stem
    print(f"Benchmark: {benchmark_path} ({len(benchmark)} turns)")
    print(f"Judge mode: {judge_mode}\n")

    llm = LLMClient()
    judge = LLMJudge()

    policies = get_all_policies()
    all_rows: List[Dict] = []

    for factory, policy_name in policies:
        policy = factory()
        if hasattr(policy, 'reset'):
            policy.reset()
        if hasattr(policy, 'set_scenario'):
            policy.set_scenario(scenario_name)

        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Policy: {policy_name}")
            print('=' * 60)

        for turn in benchmark:
            turn_id = turn['turn_id']
            user_input = turn['user_input']
            expected = turn.get('expected_facts', [])
            eval_q = turn.get('eval_question')

            # --- Run the agent ---
            start = time.time()
            context = policy.retrieve(user_input)
            prompt = f"Context from conversation:\n{context}\n\nUser: {user_input}" if context else user_input
            response = llm.chat(prompt)
            policy.add(user_input, response)
            latency = (time.time() - start) * 1000

            if not expected:
                continue

            # --- Keyword evaluation ---
            kw_acc, kw_recalled, kw_missing = evaluate_turn_keyword(response, expected)

            # --- LLM-as-Judge evaluation ---
            judge_acc, judge_recalled, judge_missing, judge_meta = judge.evaluate_turn(
                response, expected, mode=judge_mode
            )

            # --- Record ---
            if judge_acc > kw_acc:
                higher_method = 'judge'
            elif judge_acc < kw_acc:
                higher_method = 'keyword'
            else:
                higher_method = 'equal'

            row = {
                'policy': policy_name,
                'turn_id': turn_id,
                'n_expected_facts': len(expected),
                'keyword_accuracy': kw_acc,
                'keyword_recalled': len(kw_recalled),
                'keyword_missing': len(kw_missing),
                'judge_accuracy': judge_acc,
                'judge_recalled': len(judge_recalled),
                'judge_missing': len(judge_missing),
                'accuracy_delta': judge_acc - kw_acc,
                'higher_method': higher_method,
                'agreement': set(judge_recalled) == set(kw_recalled),
                'is_critical': eval_q is not None,
                'latency_ms': latency,
            }
            all_rows.append(row)

            if verbose:
                delta_str = f"{row['accuracy_delta']:+.0%}" if row['accuracy_delta'] != 0 else "  =="
                agree_str = "✓" if row['agreement'] else "✗"
                print(f"  Turn {turn_id:2d}: KW={kw_acc*100:5.1f}%  Judge={judge_acc*100:5.1f}%  "
                      f"Δ={delta_str}  Agree={agree_str}")

    # ---- Summary ----
    print("\n" + "█" * 60)
    print("DUAL EVALUATION SUMMARY")
    print("█" * 60)

    # Per-policy summary
    print(f"\n{'Policy':<25} {'KW Acc':>8} {'Judge Acc':>10} {'Δ (J-KW)':>10} {'Disagree%':>10}")
    print("-" * 65)

    policies_seen = []
    for policy_name in dict.fromkeys(r['policy'] for r in all_rows):
        policy_rows = [r for r in all_rows if r['policy'] == policy_name]
        kw_mean = mean(r['keyword_accuracy'] for r in policy_rows)
        judge_mean = mean(r['judge_accuracy'] for r in policy_rows)
        delta_mean = mean(r['accuracy_delta'] for r in policy_rows)
        disagree_rate = 1 - mean(r['agreement'] for r in policy_rows)
        judge_higher = sum(1 for r in policy_rows if r['higher_method'] == 'judge')
        kw_higher = sum(1 for r in policy_rows if r['higher_method'] == 'keyword')
        ties = sum(1 for r in policy_rows if r['higher_method'] == 'equal')

        print(f"{policy_name:<25} {kw_mean*100:>7.1f}% {judge_mean*100:>9.1f}% "
              f"{delta_mean*100:>+9.1f}% {disagree_rate*100:>9.1f}%")
        print(f"  Higher-counts: judge={judge_higher}, keyword={kw_higher}, equal={ties}")
        policies_seen.append(policy_name)

    # Overall summary
    overall_kw = mean(r['keyword_accuracy'] for r in all_rows)
    overall_judge = mean(r['judge_accuracy'] for r in all_rows)
    overall_delta = mean(r['accuracy_delta'] for r in all_rows)
    overall_disagree = 1 - mean(r['agreement'] for r in all_rows)

    print("-" * 65)
    print(f"{'OVERALL':<25} {overall_kw*100:>7.1f}% {overall_judge*100:>9.1f}% "
          f"{overall_delta*100:>+9.1f}% {overall_disagree*100:>9.1f}%")

    # Interpretation
    print(f"\n{'─' * 60}")
    if overall_delta > 0:
        print(f"  → LLM-as-Judge scores {overall_delta*100:.1f}pp HIGHER than keyword matching.")
        print(f"  → Keyword matching undercounts factual recall by ~{overall_delta*100:.1f}pp on average.")
    elif overall_delta < 0:
        print(f"  → LLM-as-Judge scores {abs(overall_delta)*100:.1f}pp LOWER than keyword matching.")
        print(f"  → Judge is stricter than keyword matching.")
    else:
        print(f"  → Both methods agree perfectly.")
    print(f"  → Disagreement rate: {overall_disagree*100:.1f}% of evaluated turns")

    # Save CSV
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = f"dual_eval_results_{ts}.csv"
    if all_rows:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n[Results] Saved {len(all_rows)} rows to {csv_path}")

    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Dual Evaluation: Keyword vs LLM-as-Judge')
    parser.add_argument('--benchmark', type=str, default='insurance_claim.json',
                        help='Path to held-out benchmark JSON')
    parser.add_argument('--judge-mode', choices=['batch', 'per_fact'], default='batch',
                        help='LLM judge mode')
    parser.add_argument('--quiet', action='store_true', help='Less verbose output')

    args = parser.parse_args()
    run_dual_eval(args.benchmark, judge_mode=args.judge_mode, verbose=not args.quiet)

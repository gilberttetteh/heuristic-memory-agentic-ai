"""
Replicated Held-Out Benchmark Runner
======================================
Runs all policies (P0-P5) on the held-out insurance_claim.json benchmark
for N=20 runs to produce confidence intervals, effect sizes, and paired
t-tests — matching the statistical rigour of the training scenarios.

Usage:
    python run_heldout_benchmark.py                  # 20 runs (thesis)
    python run_heldout_benchmark.py --runs 5          # quick validation
    python run_heldout_benchmark.py --runs 20 --judge # with LLM-as-Judge
"""

import json
import time
import csv
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from statistics import mean, stdev
from datetime import datetime
from scipy.stats import t as t_dist, ttest_rel, mannwhitneyu

from llm_client import LLMClient
from memory_policies import (
    Policy0_Stateless,
    Policy1_NaiveVector,
    Policy2_BufferedWindow,
    Policy3_Summarization,
    Policy4_Hybrid,
)
from policy5_adaptive import Policy5_Adaptive
from data_logger import DataLogger, MemoryAnalyzer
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
        p5_ml_test = Policy5_Adaptive(mode='ml')
        if p5_ml_test.model is not None:
            policies.append((lambda: Policy5_Adaptive(mode='ml'), "P5: Adaptive (ML)"))
    except Exception:
        pass
    return policies


def run_single(policy, policy_name: str, benchmark: List[Dict],
               llm: LLMClient, run_number: int,
               logger: Optional[DataLogger] = None,
               judge: Optional[LLMJudge] = None,
               judge_mode: str = 'batch',
               verbose: bool = False) -> Dict:
    """Run one policy through the benchmark once."""

    scenario_name = "insurance_claim"
    if hasattr(policy, 'set_scenario'):
        policy.set_scenario(scenario_name)

    results = {
        'policy': policy_name,
        'scenario': scenario_name,
        'run_number': run_number,
        'turns': [],
        'total_latency': 0,
        'critical_failures': 0,
        'total_critical_tests': 0,
    }

    for turn in benchmark:
        turn_id = turn['turn_id']
        user_input = turn['user_input']
        expected = turn.get('expected_facts', [])
        eval_q = turn.get('eval_question')

        start = time.time()
        context = policy.retrieve(user_input)
        prompt = f"Context from conversation:\n{context}\n\nUser: {user_input}" if context else user_input
        response = llm.chat(prompt)
        token_counts = llm.get_last_token_counts()
        policy.add(user_input, response)
        latency = (time.time() - start) * 1000

        # Evaluate
        if judge is not None and expected:
            judge_acc, judge_recalled, judge_missing, judge_meta = judge.evaluate_turn(
                response, expected, mode=judge_mode
            )
            kw_acc, kw_recalled, kw_missing = evaluate_turn_keyword(response, expected)
            judge_meta['keyword_accuracy'] = kw_acc
            accuracy, recalled, missing = judge_acc, judge_recalled, judge_missing
        elif expected:
            accuracy, recalled, missing = evaluate_turn_keyword(response, expected)
            judge_meta = None
        else:
            accuracy, recalled, missing = 1.0, [], []
            judge_meta = None

        mem_meta = MemoryAnalyzer.analyze_retrieval(context, expected, turn_id)
        if judge_meta:
            mem_meta['judge_metadata'] = judge_meta

        is_critical = eval_q is not None
        critical_pass = None
        if is_critical:
            results['total_critical_tests'] += 1
            critical_pass = accuracy > 0
            if not critical_pass:
                results['critical_failures'] += 1

        if logger:
            logger.log_inference(
                policy=policy_name, scenario=scenario_name,
                turn_id=turn_id, run_number=run_number,
                user_input=user_input, agent_output=response,
                retrieved_context=context, latency_ms=latency,
                expected_facts=expected, recalled_facts=recalled,
                missing_facts=missing, accuracy=accuracy,
                is_critical=is_critical,
                critical_pass=critical_pass if is_critical else True,
                eval_question=eval_q, memory_metadata=mem_meta,
                token_counts=token_counts,
            )

        results['turns'].append({
            'turn_id': turn_id,
            'latency_ms': latency,
            'accuracy': accuracy,
            'is_critical': is_critical,
            'critical_pass': critical_pass,
        })
        results['total_latency'] += latency

    acc_list = [t['accuracy'] for t in results['turns']]
    results['total_accuracy'] = mean(acc_list) if acc_list else 0
    results['avg_latency'] = results['total_latency'] / len(benchmark)
    results['critical_pass_rate'] = (
        (results['total_critical_tests'] - results['critical_failures'])
        / results['total_critical_tests']
        if results['total_critical_tests'] > 0 else 1.0
    )

    return results


# ── Statistics helpers ──────────────────────────────────────────
def cohens_d(g1, g2):
    n1, n2 = len(g1), len(g2)
    v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    pooled = np.sqrt(((n1-1)*v1 + (n2-1)*v2) / (n1+n2-2))
    return (np.mean(g1) - np.mean(g2)) / pooled if pooled > 0 else 0.0

def ci_95(arr):
    n = len(arr)
    m = np.mean(arr)
    s = np.std(arr, ddof=1)
    se = s / np.sqrt(n)
    t_crit = t_dist.ppf(0.975, df=n-1)
    return m, m - t_crit*se, m + t_crit*se, s, se


# ── Main runner ─────────────────────────────────────────────────
def run_replicated_benchmark(benchmark_path: str = "insurance_claim.json",
                             n_runs: int = 20,
                             use_judge: bool = False,
                             judge_mode: str = 'batch',
                             verbose: bool = True):
    """Run full replicated benchmark with statistical analysis."""

    print("\n" + "█" * 60)
    print("REPLICATED HELD-OUT BENCHMARK")
    print("█" * 60)
    print(f"Benchmark: {benchmark_path}")
    print(f"Runs per policy: {n_runs}")
    eval_label = "LLM-as-Judge" if use_judge else "Keyword Matching"
    print(f"Evaluation: {eval_label}")

    benchmark = load_benchmark(benchmark_path)
    print(f"Turns: {len(benchmark)}, Critical: {sum(1 for t in benchmark if t.get('eval_question'))}\n")

    llm = LLMClient()
    judge = LLMJudge() if use_judge else None
    logger = DataLogger(experiment_name=f"heldout_insurance")
    policies = get_all_policies()

    total_tests = len(policies) * n_runs
    current = 0
    all_results: List[Dict] = []

    for factory, name in policies:
        run_results = []
        for run_num in range(1, n_runs + 1):
            current += 1
            print(f"[{current}/{total_tests}] {name} | Run {run_num}/{n_runs}")

            policy = factory()
            if hasattr(policy, 'reset'):
                policy.reset()

            result = run_single(
                policy, name, benchmark, llm, run_num,
                logger=logger, judge=judge, judge_mode=judge_mode,
                verbose=False,
            )
            run_results.append(result)
            all_results.append(result)
            time.sleep(0.3)

        # Per-policy running summary
        accs = [r['total_accuracy'] for r in run_results]
        lats = [r['avg_latency'] for r in run_results]
        if n_runs > 1:
            print(f"  → Acc: {mean(accs)*100:.1f}% ±{stdev(accs)*100:.1f}%  "
                  f"Lat: {mean(lats):.0f}ms ±{stdev(lats):.0f}ms\n")

    # Save logs
    logger.save_logs()

    # ── Statistical analysis ────────────────────────────────────
    print("\n" + "█" * 60)
    print("STATISTICAL ANALYSIS")
    print("█" * 60)

    # Group results by policy
    by_policy: Dict[str, List[Dict]] = {}
    for r in all_results:
        by_policy.setdefault(r['policy'], []).append(r)

    # 1. Confidence intervals
    print(f"\n{'Policy':<25} {'Mean Acc':>10} {'95% CI':>20} {'SD':>8} {'Crit%':>8}")
    print("-" * 75)

    policy_accs: Dict[str, np.ndarray] = {}
    for policy_name in by_policy:
        runs = by_policy[policy_name]
        accs = np.array([r['total_accuracy'] for r in runs])
        policy_accs[policy_name] = accs
        m, lo, hi, sd, se = ci_95(accs)
        crit = mean(r['critical_pass_rate'] for r in runs)
        print(f"{policy_name:<25} {m*100:>9.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] {sd*100:>7.1f}% {crit*100:>7.0f}%")

    # 2. Pairwise effect sizes
    policy_names = sorted(by_policy.keys())
    print(f"\n{'Pair':<45} {'Cohen d':>9} {'Magnitude':>12} {'p-value':>10}")
    print("-" * 80)

    for i, p1 in enumerate(policy_names):
        for p2 in policy_names[i+1:]:
            g1 = policy_accs[p1]
            g2 = policy_accs[p2]
            d = cohens_d(g1, g2)
            stat, p = mannwhitneyu(g1, g2, alternative='two-sided')
            mag = 'large' if abs(d) >= 0.8 else 'medium' if abs(d) >= 0.5 else 'small' if abs(d) >= 0.2 else 'negligible'
            sig = '*' if p < 0.05 else ''
            favours = p1 if d > 0 else p2
            print(f"{p1} vs {p2:<20} {d:>+8.3f}  {mag:>12} {p:>9.4f}{sig}  → {favours}")

    # 3. Paired t-tests (match by turn across runs)
    print(f"\nPAIRED T-TESTS (matched by turn, averaged across runs)")
    print("-" * 80)

    for i, p1 in enumerate(policy_names):
        for p2 in policy_names[i+1:]:
            # Build paired arrays: average accuracy per turn across all runs
            turns_p1: Dict[int, List[float]] = {}
            turns_p2: Dict[int, List[float]] = {}

            for r in by_policy[p1]:
                for t in r['turns']:
                    turns_p1.setdefault(t['turn_id'], []).append(t['accuracy'])
            for r in by_policy[p2]:
                for t in r['turns']:
                    turns_p2.setdefault(t['turn_id'], []).append(t['accuracy'])

            common_turns = sorted(set(turns_p1.keys()) & set(turns_p2.keys()))
            if len(common_turns) < 3:
                continue

            a1 = np.array([mean(turns_p1[t]) for t in common_turns])
            a2 = np.array([mean(turns_p2[t]) for t in common_turns])

            t_stat, p_val = ttest_rel(a1, a2)
            diff = a1 - a2
            d_paired = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0

            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            if p_val < 0.05:
                favours = p1 if diff.mean() > 0 else p2
                print(f"  {p1} vs {p2}: t={t_stat:.3f}, p={p_val:.4f}{sig}, d={d_paired:.3f} → {favours}")

    # Save CSV summary
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = logger.exp_dir / f"heldout_results_{ts}.csv"
    rows = []
    for r in all_results:
        rows.append({
            'policy': r['policy'],
            'run_number': r['run_number'],
            'accuracy': r['total_accuracy'],
            'avg_latency_ms': r['avg_latency'],
            'critical_pass_rate': r['critical_pass_rate'],
            'critical_failures': r['critical_failures'],
            'total_critical_tests': r['total_critical_tests'],
        })
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report_path = logger.exp_dir / f"heldout_statistics_{ts}.json"
    report_payload = {
        'benchmark_path': benchmark_path,
        'n_runs': n_runs,
        'evaluation_mode': eval_label,
        'generated_at': datetime.now().isoformat(),
        'policy_summary': {
            policy_name: {
                'mean_accuracy': float(np.mean(policy_accs[policy_name])),
                'std_accuracy': float(np.std(policy_accs[policy_name], ddof=1)) if len(policy_accs[policy_name]) > 1 else 0.0,
                'ci95_low': float(ci_95(policy_accs[policy_name])[1]),
                'ci95_high': float(ci_95(policy_accs[policy_name])[2]),
                'n': int(len(policy_accs[policy_name])),
            }
            for policy_name in policy_names
        },
    }
    with open(report_path, 'w') as f:
        json.dump(report_payload, f, indent=2)

    print(f"\n[Results] Saved {len(rows)} rows to {csv_path}")
    print(f"[Results] Saved statistics report to {report_path}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Replicated Held-Out Benchmark')
    parser.add_argument('--benchmark', type=str, default='insurance_claim.json',
                        help='Path to held-out benchmark JSON')
    parser.add_argument('--runs', '-n', type=int, default=20,
                        help='Number of repeated runs (default: 20)')
    parser.add_argument('--judge', action='store_true',
                        help='Use LLM-as-Judge evaluation')
    parser.add_argument('--judge-mode', choices=['batch', 'per_fact'], default='batch')
    parser.add_argument('--quiet', action='store_true')

    args = parser.parse_args()
    run_replicated_benchmark(
        benchmark_path=args.benchmark,
        n_runs=args.runs,
        use_judge=args.judge,
        judge_mode=args.judge_mode,
        verbose=not args.quiet,
    )

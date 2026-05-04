"""
Confidence Threshold Ablation Study
=====================================
Tests P5-Rule at multiple confidence thresholds on the held-out benchmark
to formally validate (or replace) the informally calibrated 0.45 default.

Thresholds tested: 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60

Usage:
    python run_threshold_ablation.py                # 5 runs per threshold
    python run_threshold_ablation.py --runs 10      # 10 runs per threshold
    python run_threshold_ablation.py --runs 1       # quick validation
"""

import json
import time
import csv
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from statistics import mean, stdev
from datetime import datetime
from scipy.stats import t as t_dist, ttest_ind

from llm_client import LLMClient
from memory_policies import (
    Policy1_NaiveVector,
    Policy4_Hybrid,
)
from policy5_adaptive import Policy5_Adaptive
from llm_judge import evaluate_turn_keyword
import config


THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def load_benchmark(path: str) -> List[Dict]:
    with open(path, 'r') as f:
        return json.load(f)


def ci_95(arr):
    n = len(arr)
    if n < 2:
        m = np.mean(arr)
        return m, m, m, 0, 0
    m = np.mean(arr)
    s = np.std(arr, ddof=1)
    se = s / np.sqrt(n)
    t_crit = t_dist.ppf(0.975, df=n-1)
    return m, m - t_crit*se, m + t_crit*se, s
, se


def run_p5_at_threshold(threshold: float, benchmark: List[Dict],
                        llm: LLMClient, run_number: int) -> Dict:
    """Run P5-Rule at a specific confidence threshold and return metrics."""

    policy = Policy5_Adaptive(mode='rule', confidence_threshold=threshold)
    policy.set_scenario('insurance_claim')

    total_accuracy = 0
    total_latency = 0
    total_turns = 0
    critical_tests = 0
    critical_passes = 0
    escalations = 0
    total_queries = 0

    for turn in benchmark:
        turn_id = turn['turn_id']
        user_input = turn['user_input']
        expected = turn.get('expected_facts', [])
        eval_q = turn.get('eval_question')

        start = time.time()
        context = policy.retrieve(user_input)
        prompt = f"Context from conversation:\n{context}\n\nUser: {user_input}" if context else user_input
        response = llm.chat(prompt)
        policy.add(user_input, response)
        latency = (time.time() - start) * 1000

        total_latency += latency
        total_turns += 1

        if expected:
            accuracy, recalled, missing = evaluate_turn_keyword(response, expected)
            total_accuracy += accuracy
        else:
            accuracy = 1.0
            total_accuracy += 1.0

        if eval_q is not None:
            critical_tests += 1
            if accuracy > 0:
                critical_passes += 1

    # Get escalation stats
    p5_stats = policy.get_stats()
    escalation_rate = p5_stats.get('escalation_rate', 0)
    avg_max_sim = p5_stats.get('avg_max_sim', 0)

    return {
        'threshold': threshold,
        'run_number': run_number,
        'mean_accuracy': total_accuracy / total_turns,
        'avg_latency_ms': total_latency / total_turns,
        'critical_pass_rate': critical_passes / critical_tests if critical_tests > 0 else 1.0,
        'critical_passes': critical_passes,
        'critical_tests': critical_tests,
        'escalation_rate': escalation_rate,
        'avg_max_sim': avg_max_sim,
        'p1_selections': p5_stats.get('selections', {}).get('P1', 0),
        'p4_selections': p5_stats.get('selections', {}).get('P4', 0),
    }


def run_ablation(benchmark_path: str = "insurance_claim.json",
                 n_runs: int = 5,
                 verbose: bool = True):
    """Run threshold ablation study."""

    print("\n" + "█" * 60)
    print("CONFIDENCE THRESHOLD ABLATION STUDY")
    print("█" * 60)
    print(f"Benchmark: {benchmark_path}")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Runs per threshold: {n_runs}")

    benchmark = load_benchmark(benchmark_path)
    llm = LLMClient()

    total_tests = len(THRESHOLDS) * n_runs
    current = 0
    all_rows: List[Dict] = []

    threshold_results: Dict[float, List[Dict]] = {}

    for threshold in THRESHOLDS:
        run_results = []
        for run_num in range(1, n_runs + 1):
            current += 1
            print(f"[{current}/{total_tests}] Threshold={threshold:.2f} | Run {run_num}/{n_runs}")

            result = run_p5_at_threshold(threshold, benchmark, llm, run_num)
            run_results.append(result)
            all_rows.append(result)
            time.sleep(0.3)

        threshold_results[threshold] = run_results

        if n_runs > 1:
            accs = [r['mean_accuracy'] for r in run_results]
            esc = [r['escalation_rate'] for r in run_results]
            print(f"  → Acc: {mean(accs)*100:.1f}% ±{stdev(accs)*100:.1f}%  "
                  f"Esc: {mean(esc)*100:.0f}%\n")

    # ── Summary ─────────────────────────────────────────────────
    print("\n" + "█" * 60)
    print("ABLATION RESULTS")
    print("█" * 60)

    print(f"\n{'Threshold':>10} {'Accuracy':>12} {'95% CI':>22} "
          f"{'Latency':>10} {'Esc%':>8} {'Crit%':>8}")
    print("-" * 80)

    best_threshold = None
    best_accuracy = -1

    for threshold in THRESHOLDS:
        runs = threshold_results[threshold]
        accs = np.array([r['mean_accuracy'] for r in runs])
        lats = np.array([r['avg_latency_ms'] for r in runs])
        esc = np.array([r['escalation_rate'] for r in runs])
        crit = np.array([r['critical_pass_rate'] for r in runs])

        m, lo, hi, sd, se = ci_95(accs)
        lat_m = np.mean(lats)
        esc_m = np.mean(esc)
        crit_m = np.mean(crit)

        marker = " ◄── DEFAULT" if threshold == 0.45 else ""
        if m > best_accuracy:
            best_accuracy = m
            best_threshold = threshold

        print(f"{threshold:>10.2f} {m*100:>11.1f}% [{lo*100:.1f}%, {hi*100:.1f}%] "
              f"{lat_m:>9.0f}ms {esc_m*100:>7.0f}% {crit_m*100:>7.0f}%{marker}")

    print("-" * 80)
    opt_label = "(= default)" if best_threshold == 0.45 else f"(!= default 0.45)"
    print(f"\nOptimal threshold: {best_threshold:.2f} {opt_label}")
    print(f"Best accuracy: {best_accuracy*100:.1f}%")

    # Statistical justification against the default threshold 0.45
    default_thr = 0.45
    default_accs = np.array([r['mean_accuracy'] for r in threshold_results[default_thr]])
    print(f"\n{'─' * 60}")
    print("Significance vs Default (0.45):")
    for threshold in THRESHOLDS:
        if threshold == default_thr:
            continue
        candidate_accs = np.array([r['mean_accuracy'] for r in threshold_results[threshold]])

        # Welch's t-test: robust to unequal variances for repeated stochastic runs.
        t_stat, p_val = ttest_ind(candidate_accs, default_accs, equal_var=False)
        mean_delta = float(np.mean(candidate_accs) - np.mean(default_accs))

        if p_val < 0.05:
            direction = "higher" if mean_delta > 0 else "lower"
            verdict = f"significant ({direction})"
        else:
            verdict = "not significant"

        print(
            f"  {threshold:.2f} vs 0.45: "
            f"Δ={mean_delta*100:+.2f}pp, t={t_stat:.3f}, p={p_val:.4f} -> {verdict}"
        )

    if best_threshold == default_thr:
        print("  Conclusion: 0.45 remains the empirically best threshold in this run.")
    else:
        best_accs = np.array([r['mean_accuracy'] for r in threshold_results[best_threshold]])
        t_best, p_best = ttest_ind(best_accs, default_accs, equal_var=False)
        if p_best < 0.05 and np.mean(best_accs) > np.mean(default_accs):
            print(f"  Conclusion: {best_threshold:.2f} is statistically better than 0.45 (p={p_best:.4f}).")
        else:
            print("  Conclusion: best mean differs from 0.45, but statistical evidence is insufficient.")

    # Show accuracy vs escalation trade-off
    print(f"\n{'─' * 60}")
    print("Accuracy vs Escalation Trade-off:")
    for threshold in THRESHOLDS:
        runs = threshold_results[threshold]
        acc_m = mean(r['mean_accuracy'] for r in runs)
        esc_m = mean(r['escalation_rate'] for r in runs)
        lat_m = mean(r['avg_latency_ms'] for r in runs)
        bar = "█" * int(acc_m * 40)
        print(f"  {threshold:.2f}: {bar} {acc_m*100:.1f}% (esc={esc_m*100:.0f}%, lat={lat_m:.0f}ms)")

    # Save CSV
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = f"threshold_ablation_{ts}.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n[Results] Saved {len(all_rows)} rows to {csv_path}")

    return threshold_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Confidence Threshold Ablation')
    parser.add_argument('--benchmark', type=str, default='insurance_claim.json',
                        help='Path to held-out benchmark JSON')
    parser.add_argument('--runs', '-n', type=int, default=5,
                        help='Runs per threshold (default: 5)')
    parser.add_argument('--quiet', action='store_true')

    args = parser.parse_args()
    run_ablation(
        benchmark_path=args.benchmark,
        n_runs=args.runs,
        verbose=not args.quiet,
    )

"""
Memory Policy Benchmark Runner
Tests 5 memory policies across adversarial scenarios.
"""
import time
import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from statistics import mean, stdev

from llm_client import LLMClient
from memory_policies import (
    BaseMemoryPolicy,
    Policy0_Stateless,
    Policy1_NaiveVector,
    Policy2_BufferedWindow,
    Policy3_Summarization,
    Policy4_Hybrid
)
from data_logger import DataLogger, MemoryAnalyzer
from llm_judge import LLMJudge, evaluate_turn_keyword
import config


class Agent:
    """Main agent that works with any memory policy."""
    
    def __init__(self, llm_client: LLMClient, memory_policy: BaseMemoryPolicy):
        self.llm = llm_client
        self.memory = memory_policy

    def run_turn(self, user_input: str) -> Tuple[str, float, Optional[str], Dict]:
        """Run a single turn. Returns (response, latency_ms, retrieved_context, token_counts)."""
        start = time.time()

        # Retrieve context
        context = self.memory.retrieve(user_input)

        # Build prompt
        if context:
            prompt = f"Context from conversation:\n{context}\n\nUser: {user_input}"
        else:
            prompt = user_input

        # Generate response
        response = self.llm.chat(prompt)

        # Capture actual token counts from the Ollama API response
        token_counts = self.llm.get_last_token_counts()

        # Store turn
        self.memory.add(user_input, response)

        latency = (time.time() - start) * 1000
        return response, latency, context, token_counts


def load_scenario(path: str) -> List[Dict]:
    """Load test scenario from JSON."""
    with open(path, 'r') as f:
        return json.load(f)


def evaluate_turn(response: str, expected_facts: List[str],
                  judge: Optional[LLMJudge] = None,
                  judge_mode: str = 'batch') -> Tuple[float, List[str], List[str], Optional[Dict]]:
    """
    Check if expected facts appear in response.

    Supports two evaluation modes:
    1. Keyword matching (original, fast, used when judge=None)
    2. LLM-as-judge (thorough, detects paraphrases, used when judge is provided)

    Both modes are run when judge is provided, allowing comparison.

    Returns:
        (accuracy, recalled, missing, judge_metadata)
        judge_metadata is None when only keyword matching is used.
    """
    if not expected_facts:
        return 1.0, [], [], None

    # Always run keyword matching for baseline comparison
    kw_accuracy, kw_recalled, kw_missing = evaluate_turn_keyword(response, expected_facts)

    # If LLM judge is available, use it as the primary evaluator
    if judge is not None:
        judge_accuracy, judge_recalled, judge_missing, judge_meta = judge.evaluate_turn(
            response, expected_facts, mode=judge_mode
        )
        # Store both evaluations in metadata for comparison analysis
        judge_meta['keyword_accuracy'] = kw_accuracy
        judge_meta['keyword_recalled'] = kw_recalled
        judge_meta['keyword_missing'] = kw_missing
        judge_meta['agreement'] = (set(judge_recalled) == set(kw_recalled))

        return judge_accuracy, judge_recalled, judge_missing, judge_meta

    return kw_accuracy, kw_recalled, kw_missing, None


def run_scenario(policy: BaseMemoryPolicy, policy_name: str, scenario_path: str,
                run_number: int = 1, verbose: bool = True,
                logger: Optional[DataLogger] = None,
                judge: Optional[LLMJudge] = None,
                judge_mode: str = 'batch') -> Dict:
    """Run one scenario test and return results."""
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Testing: {policy_name}")
        print(f"Scenario: {Path(scenario_path).name} | Run #{run_number}")
        print('='*60)
    
    scenario = load_scenario(scenario_path)
    llm = LLMClient()
    # Let adaptive policies know which scenario is running
    if hasattr(policy, "set_scenario"):
        policy.set_scenario(Path(scenario_path).stem)
    agent = Agent(llm, policy)
    
    results = {
        'policy': policy_name,
        'scenario': Path(scenario_path).stem,
        'run_number': run_number,
        'turns': [],
        'total_latency': 0,
        'avg_latency': 0,
        'total_accuracy': 0,
        'critical_failures': 0,
        'total_critical_tests': 0
    }
    
    for turn in scenario:
        turn_id = turn['turn_id']
        user_input = turn['user_input']
        expected = turn.get('expected_facts', [])
        eval_q = turn.get('eval_question')
        
        if verbose:
            print(f"\n--- Turn {turn_id} ---")
            print(f"User: {user_input[:70]}{'...' if len(user_input) > 70 else ''}")
        
        response, latency, context, token_counts = agent.run_turn(user_input)

        if verbose:
            print(f"Agent: {response[:80]}{'...' if len(response) > 80 else ''}")
            print(f"Latency: {latency:.0f} ms | Tokens: {token_counts.get('total_tokens', 0)}")
        
        accuracy, recalled, missing, judge_meta = evaluate_turn(
            response, expected, judge=judge, judge_mode=judge_mode
        )

        # Analyze memory
        mem_meta = MemoryAnalyzer.analyze_retrieval(context, expected, turn_id)

        # Merge judge metadata into memory metadata for logging
        if judge_meta:
            mem_meta['judge_metadata'] = judge_meta

        if verbose and expected:
            eval_label = "LLM-Judge" if judge else "Keyword"
            print(f"Accuracy ({eval_label}): {accuracy*100:.0f}% ({len(recalled)}/{len(expected)})")
            if judge_meta and not judge_meta.get('agreement', True):
                print(f"  [Judge vs Keyword disagreement] "
                      f"Judge={accuracy*100:.0f}% vs Keyword={judge_meta['keyword_accuracy']*100:.0f}%")
            if missing:
                print(f"  Missing: {missing}")
        
        # Check critical test
        is_critical = eval_q is not None
        critical_pass = None
        
        if is_critical:
            results['total_critical_tests'] += 1
            critical_pass = accuracy > 0
            if not critical_pass:
                results['critical_failures'] += 1
                if verbose:
                    print(f"  [CRITICAL FAIL] {eval_q}")
            elif verbose:
                print(f"  [CRITICAL PASS] {eval_q}")
        
        # Log
        if logger:
            logger.log_inference(
                policy=policy_name,
                scenario=Path(scenario_path).stem,
                turn_id=turn_id,
                run_number=run_number,
                user_input=user_input,
                agent_output=response,
                retrieved_context=context,
                latency_ms=latency,
                expected_facts=expected,
                recalled_facts=recalled,
                missing_facts=missing,
                accuracy=accuracy,
                is_critical=is_critical,
                critical_pass=critical_pass if is_critical else True,
                eval_question=eval_q,
                memory_metadata=mem_meta,
                token_counts=token_counts
            )
        
        results['turns'].append({
            'turn_id': turn_id,
            'latency_ms': latency,
            'accuracy': accuracy,
            'missing_facts': missing,
            'is_critical': is_critical,
            'critical_pass': critical_pass
        })
        results['total_latency'] += latency
    
    # Summaries
    results['avg_latency'] = results['total_latency'] / len(scenario)
    acc_turns = [t['accuracy'] for t in results['turns']]
    results['total_accuracy'] = sum(acc_turns) / len(acc_turns) if acc_turns else 0
    
    if verbose:
        print(f"\n{'-'*60}")
        print(f"Run #{run_number}: Avg Latency={results['avg_latency']:.0f}ms, "
              f"Accuracy={results['total_accuracy']*100:.1f}%, "
              f"Critical={results['total_critical_tests']-results['critical_failures']}/{results['total_critical_tests']}")
    
    return results


def calc_stats(results: List[Dict]) -> Dict:
    """Calculate mean, std, min, max for multiple runs."""
    if len(results) == 1:
        r = results[0]
        return {
            'mean_accuracy': r['total_accuracy'],
            'std_accuracy': 0,
            'min_accuracy': r['total_accuracy'],
            'max_accuracy': r['total_accuracy'],
            'mean_latency': r['avg_latency'],
            'std_latency': 0,
            'min_latency': r['avg_latency'],
            'max_latency': r['avg_latency'],
            'total_critical_failures': r['critical_failures'],
            'total_critical_tests': r['total_critical_tests']
        }
    
    accs = [r['total_accuracy'] for r in results]
    lats = [r['avg_latency'] for r in results]
    
    return {
        'mean_accuracy': mean(accs),
        'std_accuracy': stdev(accs),
        'min_accuracy': min(accs),
        'max_accuracy': max(accs),
        'mean_latency': mean(lats),
        'std_latency': stdev(lats),
        'min_latency': min(lats),
        'max_latency': max(lats),
        'total_critical_failures': sum(r['critical_failures'] for r in results),
        'total_critical_tests': results[0]['total_critical_tests'] * len(results)
    }


def save_csv(results: List[Dict], path: str = "results.csv"):
    """Save results to CSV."""
    if not results:
        return
    
    rows = []
    for r in results:
        rows.append({
            'policy': r['policy'],
            'scenario': r['scenario'],
            'run_number': r['run_number'],
            'avg_latency_ms': r['avg_latency'],
            'total_accuracy': r['total_accuracy'],
            'critical_failures': r['critical_failures'],
            'total_critical_tests': r['total_critical_tests'],
            'critical_pass_rate': (r['total_critical_tests'] - r['critical_failures']) / r['total_critical_tests']
                                  if r['total_critical_tests'] > 0 else 1.0
        })
    
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"\n[Results] Saved to {path}")


def get_policies(include_variants: bool = False) -> List[Tuple]:
    """Return list of (factory_fn, name) for all policies."""
    policies = [
        (lambda: Policy0_Stateless(), "P0: Stateless"),
        (lambda: Policy1_NaiveVector(top_k=config.RETRIEVAL_K), "P1: NaiveVector"),
        (lambda: Policy2_BufferedWindow(window_size=config.BUFFER_K), "P2: BufferedWindow"),
        (lambda: Policy3_Summarization(recent_window=config.SUMMARY_RECENT_WINDOW), "P3: Summarization"),
        (lambda: Policy4_Hybrid(buffer_size=config.HYBRID_BUFFER_SIZE, 
                                summarize_threshold=config.HYBRID_SUMMARIZE_THRESHOLD), "P4: Hybrid"),
    ]
    
    # Add window size variants for ablation study
    if include_variants:
        policies.extend([
            (lambda: Policy2_BufferedWindow(window_size=3), "P2v: Window=3"),
            (lambda: Policy2_BufferedWindow(window_size=5), "P2v: Window=5"),
            (lambda: Policy2_BufferedWindow(window_size=12), "P2v: Window=12"),
        ])
    
    return policies


def run_full_benchmark(scenarios: List[str], n_runs: int = 1, exp_name: str = None,
                       include_ablation: bool = False, use_judge: bool = False,
                       judge_mode: str = 'batch'):
    """Run all policies on all scenarios with N iterations.

    Args:
        scenarios: List of scenario JSON file paths.
        n_runs: Number of repeated runs per policy-scenario pair.
        exp_name: Experiment name for logging.
        include_ablation: Include P2 window size variants.
        use_judge: Use LLM-as-judge for evaluation (default: keyword matching).
        judge_mode: 'batch' (one LLM call per turn) or 'per_fact' (one call per fact).
    """

    logger = DataLogger(experiment_name=exp_name)
    policies = get_policies(include_variants=include_ablation)

    # Initialize LLM judge if requested
    judge = None
    if use_judge:
        try:
            judge = LLMJudge()
            print("[Judge] LLM-as-judge evaluation ENABLED")
        except Exception as e:
            print(f"[Judge] Failed to initialize, falling back to keyword matching: {e}")
            judge = None

    print("\n" + "="*60)
    print(f"MEMORY POLICY BENCHMARK")
    eval_method = "LLM-as-Judge" if judge else "Keyword Matching"
    print(f"Scenarios: {len(scenarios)} | Policies: {len(policies)} | Runs: {n_runs}")
    print(f"Evaluation: {eval_method}" + (f" ({judge_mode})" if judge else ""))
    print("="*60)
    
    all_results = []
    total_tests = len(scenarios) * len(policies) * n_runs
    current = 0
    
    for scenario_path in scenarios:
        if not Path(scenario_path).exists():
            print(f"\n[Warning] Scenario not found: {scenario_path}")
            continue
        
        for factory, name in policies:
            run_results = []
            
            for run_num in range(1, n_runs + 1):
                current += 1
                print(f"\n[{current}/{total_tests}] {name} | {Path(scenario_path).stem} | Run {run_num}")
                
                policy = factory()
                result = run_scenario(
                    policy, name, scenario_path,
                    run_number=run_num,
                    verbose=(n_runs == 1),
                    logger=logger,
                    judge=judge,
                    judge_mode=judge_mode
                )
                run_results.append(result)
                all_results.append(result)
                
                time.sleep(0.3)  # Small delay between runs
            
            # Print stats for multiple runs
            if n_runs > 1:
                stats = calc_stats(run_results)
                print(f"\n  Stats ({n_runs} runs): "
                      f"Acc={stats['mean_accuracy']*100:.1f}% +/-{stats['std_accuracy']*100:.1f}%, "
                      f"Lat={stats['mean_latency']:.0f}ms +/-{stats['std_latency']:.0f}ms")
    
    # Save logs
    logger.save_logs()
    
    # Print final report
    print_report(all_results, n_runs)
    
    # Save CSV
    save_csv(all_results)
    
    return all_results


def print_report(results: List[Dict], n_runs: int):
    """Print formatted comparison report."""
    
    print("\n" + "="*70)
    print("FINAL COMPARISON REPORT")
    print("="*70)
    
    # Group by policy
    by_policy = {}
    for r in results:
        p = r['policy']
        if p not in by_policy:
            by_policy[p] = []
        by_policy[p].append(r)
    
    # Header
    if n_runs == 1:
        print(f"\n{'Policy':<20} {'Accuracy':<12} {'Latency':<12} {'Critical':<12}")
    else:
        print(f"\n{'Policy':<20} {'Accuracy (M+/-SD)':<20} {'Latency (M+/-SD)':<20} {'Critical':<12}")
    print("-"*70)
    
    # Rows
    for policy, policy_results in by_policy.items():
        stats = calc_stats(policy_results)
        
        if n_runs == 1:
            acc = f"{stats['mean_accuracy']*100:.1f}%"
            lat = f"{stats['mean_latency']:.0f}ms"
        else:
            acc = f"{stats['mean_accuracy']*100:.1f}% +/-{stats['std_accuracy']*100:.1f}%"
            lat = f"{stats['mean_latency']:.0f} +/-{stats['std_latency']:.0f}ms"
        
        crit = f"{stats['total_critical_tests']-stats['total_critical_failures']}/{stats['total_critical_tests']}"
        if stats['total_critical_failures'] > 0:
            crit += " !"
        
        print(f"{policy:<20} {acc:<20} {lat:<20} {crit:<12}")
    
    print("\n" + "="*70)


def main():
    """CLI entry point."""
    
    SCENARIOS = {
        'trip': 'benchmark_tripplanner.json',
        'medical': 'medical_history.json',
        'support': 'customer_support.json',
        'conflict': 'conflicting_facts.json',
        'long': 'long_conversation.json',
        'all': ['benchmark_tripplanner.json', 'medical_history.json', 'customer_support.json'],
        'extended': ['benchmark_tripplanner.json', 'medical_history.json',
                     'customer_support.json', 'conflicting_facts.json',
                     'long_conversation.json'],
    }
    
    parser = argparse.ArgumentParser(description='Memory Policy Benchmark')
    parser.add_argument('scenario', choices=['trip', 'medical', 'support', 'conflict',
                                              'long', 'all', 'extended'],
                       nargs='?', default='all',
                       help='Scenario to run (extended = all + conflict + long)')
    parser.add_argument('--runs', '-n', type=int, default=1,
                       help='Number of runs per test (default: 1, thesis: 20)')
    parser.add_argument('--name', type=str, default=None,
                       help='Experiment name for logging')
    parser.add_argument('--policy', '-p', type=int, choices=[0,1,2,3,4], default=None,
                       help='Run only specific policy (0-4)')
    parser.add_argument('--ablation', action='store_true',
                       help='Include P2 window size variants (3, 5, 12) for ablation study')
    parser.add_argument('--judge', action='store_true',
                       help='Use LLM-as-judge evaluation instead of keyword matching')
    parser.add_argument('--judge-mode', choices=['batch', 'per_fact'], default='batch',
                       help='LLM judge mode: batch (1 call/turn) or per_fact (1 call/fact)')

    args = parser.parse_args()
    
    # Get scenarios
    if args.scenario in ('all', 'extended'):
        scenario_list = SCENARIOS[args.scenario]
    else:
        scenario_list = [SCENARIOS[args.scenario]]
    
    # Run benchmark
    run_full_benchmark(
        scenarios=scenario_list,
        n_runs=args.runs,
        exp_name=args.name or f"benchmark_{args.scenario}",
        include_ablation=args.ablation,
        use_judge=args.judge,
        judge_mode=args.judge_mode
    )


if __name__ == "__main__":
    main()

"""
Test policy P5 (Adaptive) on held-out insurance claim benchmark.
This scenario was not used to train P5, providing fair evaluation.
"""

import json
import time
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Add src to path if needed
sys.path.insert(0, str(Path(__file__).parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent))

try:
    from llm_client import LLMClient
    from memory_policies import (
        Policy0_Stateless,
        Policy1_NaiveVector,
        Policy2_BufferedWindow,
        Policy3_Summarization,
        Policy4_Hybrid
    )
    from policy5_adaptive import Policy5_Adaptive
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're running from the project directory")
    sys.exit(1)


def load_benchmark(path: str) -> List[Dict]:
    """Load benchmark scenario from JSON."""
    with open(path, 'r') as f:
        return json.load(f)


def evaluate_response(response: str, expected_facts: List[str]) -> Tuple[float, List[str], List[str]]:
    """
    Evaluate if expected facts are present in response.
    Returns: (accuracy, recalled_facts, missing_facts)
    """
    if not expected_facts:
        return 1.0, [], []
    
    response_lower = response.lower()
    recalled = []
    missing = []
    
    for fact in expected_facts:
        # Extract key term after colon
        if ':' in fact:
            key_term = fact.split(':', 1)[1].strip()
        else:
            key_term = fact
        
        # Check if key term is in response
        if key_term.lower() in response_lower:
            recalled.append(fact)
        else:
            missing.append(fact)
    
    accuracy = len(recalled) / len(expected_facts)
    return accuracy, recalled, missing


def run_policy_on_benchmark(policy, policy_name: str, benchmark: List[Dict], 
                            llm: LLMClient, verbose: bool = True,
                            scenario_name: str = None) -> Dict:
    """
    Run a single policy through the entire benchmark.
    Returns results dictionary.
    """
    results = {
        'policy': policy_name,
        'turns': [],
        'total_accuracy': 0,
        'total_latency': 0,
        'critical_tests': 0,
        'critical_passes': 0,
        'selections': []  # For P5 tracking
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Testing: {policy_name}")
        print('='*60)
    
    # Let adaptive policies know which scenario is running
    if scenario_name and hasattr(policy, "set_scenario"):
        policy.set_scenario(scenario_name)
    
    for turn in benchmark:
        turn_id = turn['turn_id']
        user_input = turn['user_input']
        expected_facts = turn.get('expected_facts', [])
        eval_question = turn.get('eval_question', None)
        
        # Start timing
        start = time.time()
        
        # Retrieve context
        context = policy.retrieve(user_input)
        
        # Build prompt
        if context:
            prompt = f"Context from conversation:\n{context}\n\nUser: {user_input}"
        else:
            prompt = f"User: {user_input}"
        
        # Get LLM response
        response = llm.chat(prompt)
        
        # Add to memory
        policy.add(user_input, response)
        
        # End timing
        latency = (time.time() - start) * 1000
        
        # Evaluate
        accuracy, recalled, missing = evaluate_response(response, expected_facts)
        
        # Track P5 selections
        if hasattr(policy, 'selection_history') and policy.selection_history:
            latest = policy.selection_history[-1]
            results['selections'].append(latest.get('selected', 'unknown'))
        
        # Check critical test
        is_critical = eval_question is not None
        critical_pass = False
        if is_critical:
            results['critical_tests'] += 1
            critical_pass = accuracy >= 0.5  # At least half facts recalled
            if critical_pass:
                results['critical_passes'] += 1
        
        # Store turn results
        turn_result = {
            'turn_id': turn_id,
            'accuracy': accuracy,
            'latency_ms': latency,
            'recalled': recalled,
            'missing': missing,
            'is_critical': is_critical,
            'critical_pass': critical_pass
        }
        results['turns'].append(turn_result)
        results['total_latency'] += latency
        
        # Print progress
        if verbose:
            status = "✓" if accuracy == 1.0 else "○" if accuracy > 0 else "✗"
            crit = " [CRITICAL]" if is_critical else ""
            crit_status = " ✓" if critical_pass else " ✗" if is_critical else ""
            print(f"  Turn {turn_id:2d}: {status} {accuracy*100:5.1f}% | {latency:6.0f}ms{crit}{crit_status}")
            if missing and verbose:
                print(f"           Missing: {missing[:2]}{'...' if len(missing) > 2 else ''}")
    
    # Calculate totals
    results['total_accuracy'] = sum(t['accuracy'] for t in results['turns']) / len(results['turns'])
    results['avg_latency'] = results['total_latency'] / len(results['turns'])
    results['critical_pass_rate'] = (
        results['critical_passes'] / results['critical_tests'] 
        if results['critical_tests'] > 0 else 1.0
    )
    
    if verbose:
        print(f"\n{'-'*60}")
        print(f"Results for {policy_name}:")
        print(f"  Accuracy:     {results['total_accuracy']*100:.1f}%")
        print(f"  Avg Latency:  {results['avg_latency']:.0f}ms")
        print(f"  Critical:     {results['critical_passes']}/{results['critical_tests']} ({results['critical_pass_rate']*100:.0f}%)")
        
        if results['selections']:
            from collections import Counter
            sel_counts = Counter(results['selections'])
            print(f"  P5 Routing:   {dict(sel_counts)}")

        # Print P5-specific escalation stats if available
        if hasattr(policy, 'get_stats') and 'P5' in policy_name:
            p5_stats = policy.get_stats()
            if p5_stats:
                esc_rate = p5_stats.get('escalation_rate', 0)
                avg_sim = p5_stats.get('avg_max_sim', 0)
                print(f"  Escalation:   {esc_rate*100:.0f}% of turns")
                print(f"  Avg Max Sim:  {avg_sim:.3f}")
    
    return results


def run_full_validation(benchmark_path: str, verbose: bool = True):
    """
    Run all policies (P0-P5) on the held-out benchmark.
    """
    print("\n" + "█"*60)
    print("P5 VALIDATION ON HELD-OUT BENCHMARK")
    print("█"*60)
    print(f"\nBenchmark: {benchmark_path}")
    
    # Load benchmark
    benchmark = load_benchmark(benchmark_path)
    print(f"Turns: {len(benchmark)}")
    print(f"Critical tests: {sum(1 for t in benchmark if t.get('eval_question'))}")
    
    # Initialize LLM
    print("\nInitializing LLM...")
    llm = LLMClient()
    
    # Define policies to test
    policies = [
        (Policy0_Stateless(), "P0: Stateless"),
        (Policy1_NaiveVector(top_k=3), "P1: NaiveVector"),
        (Policy2_BufferedWindow(window_size=8), "P2: BufferedWindow"),
        (Policy3_Summarization(recent_window=3), "P3: Summarization"),
        (Policy4_Hybrid(buffer_size=5, summarize_threshold=6), "P4: Hybrid"),
        (Policy5_Adaptive(mode='rule'), "P5: Adaptive (Rule)"),
    ]
    
    # Try to load ML model for P5
    try:
        p5_ml = Policy5_Adaptive(mode='ml')
        if p5_ml.model is not None:
            policies.append((p5_ml, "P5: Adaptive (ML)"))
    except Exception as e:
        print(f"Note: Could not load P5 ML model: {e}")
    
    all_results = []
    
    scenario_name = Path(benchmark_path).stem
    for policy, name in policies:
        # Reset policy if possible
        if hasattr(policy, 'reset'):
            policy.reset()
        
        results = run_policy_on_benchmark(
            policy, name, benchmark, llm,
            verbose=verbose,
            scenario_name=scenario_name
        )
        all_results.append(results)
        
        # Small delay between policies
        time.sleep(1)
    
    # Print comparison table
    print("\n" + "█"*60)
    print("FINAL COMPARISON")
    print("█"*60)
    print(f"\n{'Policy':<25} {'Accuracy':>10} {'Latency':>10} {'Critical':>12}")
    print("-"*60)
    
    for r in sorted(all_results, key=lambda x: x['total_accuracy'], reverse=True):
        crit = f"{r['critical_passes']}/{r['critical_tests']}"
        print(f"{r['policy']:<25} {r['total_accuracy']*100:>9.1f}% {r['avg_latency']:>9.0f}ms {crit:>12}")
    
    # Determine winner
    best = max(all_results, key=lambda x: (x['critical_pass_rate'], x['total_accuracy']))
    print(f"\nBest performing policy: {best['policy']} with {best['total_accuracy']*100:.1f}% accuracy and {best['critical_pass_rate']*100:.0f}% critical pass rate.")
    
    # P5 specific analysis
    p5_results = [r for r in all_results if 'P5' in r['policy']]
    p1_result = next((r for r in all_results if r['policy'] == 'P1: NaiveVector'), None)
    p4_result = next((r for r in all_results if 'P4' in r['policy']), None)

    if p5_results:
        print("\n" + "-"*60)
        print("P5 Confidence-Gated Analysis:")
        for p5 in p5_results:
            if p1_result:
                acc_vs_p1 = p5['total_accuracy'] - p1_result['total_accuracy']
                lat_vs_p1 = p5['avg_latency'] - p1_result['avg_latency']
                print(f"  {p5['policy']} vs P1:")
                print(f"    Accuracy: {acc_vs_p1*100:+.1f}%  |  Latency: {lat_vs_p1:+.0f}ms")
            if p4_result:
                acc_vs_p4 = p5['total_accuracy'] - p4_result['total_accuracy']
                lat_vs_p4 = p5['avg_latency'] - p4_result['avg_latency']
                print(f"  {p5['policy']} vs P4:")
                print(f"    Accuracy: {acc_vs_p4*100:+.1f}%  |  Latency: {lat_vs_p4:+.0f}ms")

    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Validate P5 on held-out benchmark')
    parser.add_argument('--benchmark', type=str, default='insurance_claim.json',
                       help='Path to benchmark JSON file')
    parser.add_argument('--quiet', action='store_true', help='Less verbose output')
    
    args = parser.parse_args()
    
    run_full_validation(args.benchmark, verbose=not args.quiet)

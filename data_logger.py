"""
Data science logging layer for memory policy experiments.
"""
import csv
import json
import time
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict


@dataclass
class InferenceLog:
    """Complete log entry for a single inference run."""
    run_id: str
    experiment_id: str
    timestamp: str
    policy: str
    scenario: str
    turn_id: int
    run_number: int
    input_text: str
    output_text: str
    retrieved_memories: str
    num_memories: int
    memory_precision: float
    memory_recall: float
    memory_age: float
    memory_category: str
    latency_ms: float
    tokens_used: int
    cost_estimate: float
    expected_facts: str
    recalled_facts: str
    missing_facts: str
    accuracy: float
    success: bool
    critical_failure: bool
    eval_question: Optional[str] = None
    model_name: str = "phi3:mini"
    temperature: float = 0.1


class DataLogger:
    """Logs every inference run with comprehensive metrics."""
    
    def __init__(self, output_dir: str = "experiment_logs", experiment_name: str = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        if experiment_name:
            self.experiment_id = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        else:
            self.experiment_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.exp_dir = self.output_dir / self.experiment_id
        self.exp_dir.mkdir(exist_ok=True)
        
        self.csv_path = self.exp_dir / "inference_logs.csv"
        self.metadata_path = self.exp_dir / "experiment_metadata.json"
        
        self.logs: List[InferenceLog] = []
        self.metadata = {
            'experiment_id': self.experiment_id,
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'total_runs': 0,
            'policies_tested': [],
            'scenarios_tested': []
        }
        
        print(f"\n[Logger] Initialized: {self.experiment_id}")
        print(f"         Output: {self.exp_dir}")
    
    def log_inference(self,
                     policy: str,
                     scenario: str,
                     turn_id: int,
                     run_number: int,
                     user_input: str,
                     agent_output: str,
                     retrieved_context: Optional[str],
                     latency_ms: float,
                     expected_facts: List[str],
                     recalled_facts: List[str],
                     missing_facts: List[str],
                     accuracy: float,
                     is_critical: bool,
                     critical_pass: bool,
                     eval_question: Optional[str] = None,
                     memory_metadata: Optional[Dict] = None,
                     token_counts: Optional[Dict] = None) -> str:
        """Log a single inference run with all metrics.

        Args:
            token_counts: Actual token counts from Ollama API
                          {'prompt_tokens': int, 'completion_tokens': int, 'total_tokens': int}
                          Falls back to character-based estimation if None.
        """
        run_id = self._generate_run_id(policy, scenario, turn_id, run_number)

        if memory_metadata is None:
            memory_metadata = {}

        num_memories = memory_metadata.get('num_memories', 0)
        memory_age = memory_metadata.get('avg_memory_age', 0.0)
        memory_precision = memory_metadata.get('precision', 0.0)

        if memory_age == 0:
            memory_category = "none"
        elif memory_age <= 3:
            memory_category = "recent"
        elif memory_age <= 7:
            memory_category = "mid-term"
        else:
            memory_category = "long-term"

        # Use actual token counts from Ollama API when available
        if token_counts and token_counts.get('total_tokens', 0) > 0:
            tokens_used = token_counts['total_tokens']
        else:
            # Fallback to character-based estimation
            tokens_used = self._estimate_tokens(user_input, agent_output, retrieved_context or "")

        cost_estimate = self._estimate_cost(tokens_used)
        
        log_entry = InferenceLog(
            run_id=run_id,
            experiment_id=self.experiment_id,
            timestamp=datetime.now().isoformat(),
            policy=policy,
            scenario=scenario,
            turn_id=turn_id,
            run_number=run_number,
            input_text=user_input,
            output_text=agent_output,
            retrieved_memories=retrieved_context or "",
            num_memories=num_memories,
            memory_precision=memory_precision,
            memory_recall=accuracy,
            memory_age=memory_age,
            memory_category=memory_category,
            latency_ms=latency_ms,
            tokens_used=tokens_used,
            cost_estimate=cost_estimate,
            expected_facts=json.dumps(expected_facts),
            recalled_facts=json.dumps(recalled_facts),
            missing_facts=json.dumps(missing_facts),
            accuracy=accuracy,
            success=(accuracy == 1.0),
            critical_failure=(is_critical and not critical_pass),
            eval_question=eval_question
        )
        
        self.logs.append(log_entry)
        
        self.metadata['total_runs'] += 1
        if policy not in self.metadata['policies_tested']:
            self.metadata['policies_tested'].append(policy)
        if scenario not in self.metadata['scenarios_tested']:
            self.metadata['scenarios_tested'].append(scenario)
        
        return run_id
    
    def save_logs(self):
        """Save all logs to CSV and metadata to JSON."""
        if not self.logs:
            print("[Logger] No logs to save.")
            return
        
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = list(asdict(self.logs[0]).keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for log in self.logs:
                writer.writerow(asdict(log))
        
        self.metadata['end_time'] = datetime.now().isoformat()
        with open(self.metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        print(f"\n[Logger] Saved {len(self.logs)} entries to {self.csv_path}")
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Calculate summary statistics across all logs."""
        if not self.logs:
            return {}
        
        policy_stats = {}
        for log in self.logs:
            policy = log.policy
            if policy not in policy_stats:
                policy_stats[policy] = {
                    'runs': 0,
                    'total_latency': 0,
                    'total_accuracy': 0,
                    'total_tokens': 0,
                    'total_cost': 0,
                    'critical_failures': 0,
                    'critical_tests': 0
                }
            
            stats = policy_stats[policy]
            stats['runs'] += 1
            stats['total_latency'] += log.latency_ms
            stats['total_accuracy'] += log.accuracy
            stats['total_tokens'] += log.tokens_used
            stats['total_cost'] += log.cost_estimate
            
            if log.critical_failure:
                stats['critical_failures'] += 1
            if log.eval_question:
                stats['critical_tests'] += 1
        
        summary = {}
        for policy, stats in policy_stats.items():
            n = stats['runs']
            summary[policy] = {
                'total_runs': n,
                'avg_latency_ms': stats['total_latency'] / n,
                'avg_accuracy': stats['total_accuracy'] / n,
                'avg_tokens_per_run': stats['total_tokens'] / n,
                'total_estimated_cost': stats['total_cost'],
                'critical_pass_rate': (stats['critical_tests'] - stats['critical_failures']) / stats['critical_tests']
                                      if stats['critical_tests'] > 0 else 1.0
            }
        
        return summary
    
    def _generate_run_id(self, policy: str, scenario: str, turn_id: int, run_number: int) -> str:
        timestamp = str(time.time())
        combined = f"{policy}_{scenario}_{turn_id}_{run_number}_{timestamp}"
        return f"run_{hashlib.md5(combined.encode()).hexdigest()[:12]}"
    
    def _estimate_tokens(self, user_input: str, agent_output: str, context: str) -> int:
        return (len(user_input) + len(agent_output) + len(context)) // 4
    
    def _estimate_cost(self, tokens: int) -> float:
        return (tokens / 1_000_000) * 0.50


class MemoryAnalyzer:
    """Analyzes retrieved memories to calculate precision metrics."""
    
    @staticmethod
    def analyze_retrieval(retrieved_context: Optional[str], 
                         expected_facts: List[str],
                         turn_id: int) -> Dict[str, Any]:
        if not retrieved_context or not expected_facts:
            return {
                'num_memories': 0,
                'avg_memory_age': 0.0,
                'precision': 0.0,
                'recall': 0.0
            }
        
        memory_entries = [m.strip() for m in retrieved_context.split('\n\n') if m.strip()]
        num_memories = len(memory_entries)
        
        memory_ages = []
        for i in range(num_memories):
            estimated_age = turn_id - (num_memories - i)
            memory_ages.append(max(1, estimated_age))
        
        avg_memory_age = sum(memory_ages) / len(memory_ages) if memory_ages else 0.0
        
        retrieved_lower = retrieved_context.lower()
        relevant_memories = 0
        
        for entry in memory_entries:
            entry_lower = entry.lower()
            for fact in expected_facts:
                key_term = fact.split(':', 1)[1].strip() if ':' in fact else fact
                if key_term.lower() in entry_lower:
                    relevant_memories += 1
                    break
        
        precision = relevant_memories / num_memories if num_memories > 0 else 0.0
        
        facts_found = 0
        for fact in expected_facts:
            key_term = fact.split(':', 1)[1].strip() if ':' in fact else fact
            if key_term.lower() in retrieved_lower:
                facts_found += 1
        
        recall = facts_found / len(expected_facts) if expected_facts else 0.0
        
        return {
            'num_memories': num_memories,
            'avg_memory_age': avg_memory_age,
            'precision': precision,
            'recall': recall
        }
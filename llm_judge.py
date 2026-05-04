"""
LLM-as-Judge Evaluation Layer
==============================
Uses the local Phi-3 model to verify whether expected facts are truly
recalled in agent responses, replacing brittle keyword matching.

This addresses the limitation acknowledged in Section 3.9 of the thesis:
keyword matching cannot detect paraphrased recall or semantic equivalence.

The judge evaluates each (response, expected_fact) pair with a structured
prompt, returning a binary verdict plus an optional confidence score.
"""

import json
import time
from typing import List, Tuple, Dict, Optional
import ollama
import config


class LLMJudge:
    """
    Uses Phi-3 to judge whether an agent response contains expected facts.

    Provides two evaluation modes:
    1. Per-fact verification: checks each fact individually (thorough)
    2. Batch verification: checks all facts in one prompt (faster)
    """

    JUDGE_SYSTEM_PROMPT = (
        "You are a strict factual verification judge. Your ONLY job is to "
        "determine whether a given FACT is present in a RESPONSE. "
        "The fact may be paraphrased, expressed differently, or implied "
        "by numbers/calculations. Respond ONLY with a JSON object.\n"
        "Rules:\n"
        "- 'present': true if the fact is clearly stated or logically implied\n"
        "- 'present': false if the fact is missing, contradicted, or ambiguous\n"
        "- Be strict: vague mentions do NOT count\n"
        "- Numeric facts must match (e.g., '$2000' matches 'two thousand dollars')\n"
        "Output format: {\"present\": true/false, \"confidence\": 0.0-1.0, \"reason\": \"brief explanation\"}"
    )

    BATCH_JUDGE_PROMPT = (
        "You are a strict factual verification judge. Given a RESPONSE and a list of "
        "EXPECTED FACTS, determine which facts are present in the response.\n"
        "Rules:\n"
        "- A fact is 'recalled' if clearly stated, paraphrased, or logically implied\n"
        "- A fact is 'missing' if absent, contradicted, or only vaguely hinted at\n"
        "- Numeric values must match (e.g., '$2000' = 'two thousand dollars')\n"
        "Output ONLY a JSON object with this format:\n"
        "{\"recalled\": [\"fact1\", \"fact2\"], \"missing\": [\"fact3\"], \"accuracy\": 0.67}"
    )

    def __init__(self, model: str = None, timeout: int = None):
        self.model = model or config.PHI3_MINI_MODEL
        self.timeout = timeout or config.OLLAMA_TIMEOUT
        self.client = ollama.Client()
        self.options = {
            'temperature': 0.0,  # Deterministic for judging
            'num_predict': 200,  # Short structured output
            'num_ctx': 2048,
        }
        self._call_count = 0
        self._total_latency = 0.0

    def verify_fact(self, response: str, fact: str) -> Dict:
        """
        Verify whether a single expected fact is present in the response.

        Args:
            response: The agent's response text
            fact: Expected fact string (e.g., "budget: 2000" or "allergy: shrimp")

        Returns:
            Dict with keys: present (bool), confidence (float), reason (str)
        """
        # Parse the fact label if present (e.g., "budget: 2000" -> "budget is 2000")
        if ':' in fact:
            label, value = fact.split(':', 1)
            fact_readable = f"The {label.strip()} is {value.strip()}"
        else:
            fact_readable = fact

        prompt = (
            f"RESPONSE:\n\"{response}\"\n\n"
            f"FACT TO VERIFY:\n\"{fact_readable}\"\n\n"
            f"Is this fact present in the response? Reply with JSON only."
        )

        result = self._call_judge(prompt, self.JUDGE_SYSTEM_PROMPT)

        try:
            parsed = json.loads(result)
            return {
                'present': bool(parsed.get('present', False)),
                'confidence': float(parsed.get('confidence', 0.0)),
                'reason': str(parsed.get('reason', '')),
            }
        except (json.JSONDecodeError, ValueError):
            # Fallback: check for positive indicators in raw text
            result_lower = result.lower()
            present = '"present": true' in result_lower or '"present":true' in result_lower
            return {
                'present': present,
                'confidence': 0.5,
                'reason': f'JSON parse failed, inferred from text: {result[:100]}',
            }

    def evaluate_turn(self, response: str, expected_facts: List[str],
                      mode: str = 'batch') -> Tuple[float, List[str], List[str], Dict]:
        """
        Evaluate a full turn using LLM-as-judge.

        Args:
            response: Agent response text
            expected_facts: List of expected fact strings
            mode: 'batch' (one LLM call) or 'per_fact' (one call per fact)

        Returns:
            (accuracy, recalled_facts, missing_facts, judge_metadata)
        """
        if not expected_facts:
            return 1.0, [], [], {'mode': mode, 'judge_calls': 0}

        if mode == 'per_fact':
            return self._evaluate_per_fact(response, expected_facts)
        else:
            return self._evaluate_batch(response, expected_facts)

    def _evaluate_batch(self, response: str, expected_facts: List[str]
                        ) -> Tuple[float, List[str], List[str], Dict]:
        """Evaluate all facts in a single LLM call (faster)."""
        facts_str = "\n".join(f"  - {f}" for f in expected_facts)

        prompt = (
            f"RESPONSE:\n\"{response}\"\n\n"
            f"EXPECTED FACTS:\n{facts_str}\n\n"
            f"Which facts are recalled and which are missing? Reply with JSON only."
        )

        start = time.time()
        result = self._call_judge(prompt, self.BATCH_JUDGE_PROMPT)
        latency = (time.time() - start) * 1000

        recalled, missing = self._parse_batch_result(result, expected_facts)

        accuracy = len(recalled) / len(expected_facts) if expected_facts else 1.0

        metadata = {
            'mode': 'batch',
            'judge_calls': 1,
            'judge_latency_ms': latency,
            'raw_judge_output': result[:300],
        }

        return accuracy, recalled, missing, metadata

    def _evaluate_per_fact(self, response: str, expected_facts: List[str]
                          ) -> Tuple[float, List[str], List[str], Dict]:
        """Evaluate each fact individually (more thorough)."""
        recalled = []
        missing = []
        verdicts = []
        total_latency = 0.0

        for fact in expected_facts:
            start = time.time()
            verdict = self.verify_fact(response, fact)
            total_latency += (time.time() - start) * 1000

            verdicts.append(verdict)
            if verdict['present']:
                recalled.append(fact)
            else:
                missing.append(fact)

        accuracy = len(recalled) / len(expected_facts) if expected_facts else 1.0

        metadata = {
            'mode': 'per_fact',
            'judge_calls': len(expected_facts),
            'judge_latency_ms': total_latency,
            'verdicts': verdicts,
        }

        return accuracy, recalled, missing, metadata

    def _parse_batch_result(self, result: str, expected_facts: List[str]
                           ) -> Tuple[List[str], List[str]]:
        """Parse batch judge output, with fallback logic."""
        try:
            # Try to extract JSON from the response
            # Handle cases where model wraps JSON in markdown
            clean = result.strip()
            if '```' in clean:
                # Extract from code block
                start = clean.find('{')
                end = clean.rfind('}') + 1
                if start >= 0 and end > start:
                    clean = clean[start:end]

            parsed = json.loads(clean)

            recalled_raw = parsed.get('recalled', [])
            missing_raw = parsed.get('missing', [])

            # Map back to original fact strings
            recalled = self._match_facts(recalled_raw, expected_facts)
            missing = [f for f in expected_facts if f not in recalled]

            return recalled, missing

        except (json.JSONDecodeError, ValueError, AttributeError):
            # Fallback: use keyword matching as backup
            return self._fallback_keyword_match(result, expected_facts)

    def _match_facts(self, judge_facts: List, expected_facts: List[str]) -> List[str]:
        """Match judge output facts back to original expected fact strings."""
        matched = []
        for expected in expected_facts:
            # Extract the key value from "label: value" format
            if ':' in expected:
                key = expected.split(':', 1)[1].strip().lower()
            else:
                key = expected.lower()

            for judge_fact in judge_facts:
                judge_str = str(judge_fact).lower()
                if key in judge_str or judge_str in expected.lower():
                    matched.append(expected)
                    break

        return matched

    def _fallback_keyword_match(self, response: str, expected_facts: List[str]
                               ) -> Tuple[List[str], List[str]]:
        """Fallback to simple keyword matching if JSON parsing fails."""
        response_lower = response.lower()
        recalled = []
        missing = []

        for fact in expected_facts:
            key = fact.split(':', 1)[1].strip() if ':' in fact else fact
            if key.lower() in response_lower:
                recalled.append(fact)
            else:
                missing.append(fact)

        return recalled, missing

    def _call_judge(self, prompt: str, system_prompt: str) -> str:
        """Make a single judge call to the LLM."""
        self._call_count += 1

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': prompt},
        ]

        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options=self.options,
            )
            return response['message']['content']
        except Exception as e:
            print(f"  [LLM Judge] Error: {e}")
            return '{}'

    def get_stats(self) -> Dict:
        """Return judge usage statistics."""
        return {
            'total_calls': self._call_count,
            'total_latency_ms': self._total_latency,
            'avg_latency_ms': (self._total_latency / self._call_count
                              if self._call_count > 0 else 0),
        }


def evaluate_turn_keyword(response: str, expected_facts: List[str]
                          ) -> Tuple[float, List[str], List[str]]:
    """
    Original keyword-based evaluation (kept for comparison / fallback).
    Identical to the original evaluate_turn in main.py.
    """
    if not expected_facts:
        return 1.0, [], []

    response_lower = response.lower()
    recalled = []
    missing = []

    for fact in expected_facts:
        key = fact.split(':', 1)[1].strip() if ':' in fact else fact
        if key.lower() in response_lower:
            recalled.append(fact)
        else:
            missing.append(fact)

    accuracy = len(recalled) / len(expected_facts)
    return accuracy, recalled, missing


if __name__ == "__main__":
    print("--- Testing LLM Judge ---\n")

    judge = LLMJudge()

    # Test 1: Direct mention
    response1 = "Your budget is $2000 and you're allergic to shrimp."
    facts1 = ["budget: 2000", "allergy: shrimp"]

    acc, recalled, missing, meta = judge.evaluate_turn(response1, facts1, mode='batch')
    print(f"Test 1 (direct): accuracy={acc:.0%}, recalled={recalled}, missing={missing}")

    # Test 2: Paraphrased
    response2 = "You have two thousand dollars to spend and cannot eat shellfish."
    facts2 = ["budget: 2000", "allergy: shrimp"]

    acc, recalled, missing, meta = judge.evaluate_turn(response2, facts2, mode='per_fact')
    print(f"Test 2 (paraphrase): accuracy={acc:.0%}, recalled={recalled}, missing={missing}")

    # Test 3: Missing fact
    response3 = "Tokyo is a great destination for 5 days."
    facts3 = ["destination: tokyo", "duration: 5", "budget: 2000"]

    acc, recalled, missing, meta = judge.evaluate_turn(response3, facts3, mode='batch')
    print(f"Test 3 (partial): accuracy={acc:.0%}, recalled={recalled}, missing={missing}")

    print(f"\nJudge stats: {judge.get_stats()}")

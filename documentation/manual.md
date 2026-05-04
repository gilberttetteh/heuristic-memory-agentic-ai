# Heuristic Memory Management for Agentic AI — Software Manual

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Module Reference](#2-module-reference)
3. [API & CLI Reference](#3-api--cli-reference)
4. [Benchmark Scenarios](#4-benchmark-scenarios)
5. [Evaluation Methods](#5-evaluation-methods)
6. [Analysis Pipeline](#6-analysis-pipeline)
7. [Policy 5 (P5) — The Adaptive Policy](#7-policy-5-p5--the-adaptive-policy)
8. [Extending the System](#8-extending-the-system)
9. [Data Formats](#9-data-formats)
10. [FAQ](#10-faq)

---

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     main.py (CLI Runner)                     │
│         Orchestrates benchmark runs across policies          │
├──────────────┬──────────────┬──────────────┬────────────────┤
│ memory_      │ llm_client   │ llm_judge    │ data_logger    │
│ policies.py  │ .py          │ .py          │ .py            │
│ P0-P4        │ Ollama API   │ LLM-as-Judge │ CSV/JSON       │
├──────────────┤              │ evaluation   │ logging        │
│ policy5_     │              │              │                │
│ adaptive.py  │              │              │                │
│ P5 Adaptive  │              │              │                │
└──────────────┴──────┬───────┴──────────────┴────────────────┘
                      │
          ┌───────────┴───────────┐
          │    Ollama Server      │
          │    (phi3:mini)        │
          └───────────────────────┘

Post-Processing:
  analysis.py → EDA, statistics, ML routing analysis
  thesis_figures.py → Publication-quality figures
```

### Data Flow

1. **Input**: JSON scenario files define multi-turn conversations with expected facts.
2. **Execution**: Each policy processes turns sequentially, storing/retrieving memory.
3. **LLM Call**: The agent sends retrieved context + user query to Phi-3 via Ollama.
4. **Evaluation**: Responses are scored against expected facts (keyword or LLM-judge).
5. **Logging**: Every turn is logged with accuracy, latency, token counts, and memory metadata.
6. **Analysis**: Statistical tests and visualisations are generated from the logged data.

---

## 2. Module Reference

### `config.py`
Central configuration for all tuneable parameters. Modify this file to adjust
LLM settings, policy parameters, or experiment defaults. No command-line
override is needed — all scripts import from `config.py`.

### `llm_client.py` — `LLMClient`
Wrapper around the Ollama Python client with:
- **Retry logic**: Up to 2 retries with exponential backoff on failure.
- **Prompt truncation**: Automatically truncates prompts exceeding `MAX_CONTEXT_CHARS`.
- **Token tracking**: Records actual `prompt_eval_count` and `eval_count` from Ollama API.
- **Slow-response warnings**: Logs a warning if any call exceeds 30 seconds.

Key methods:
| Method | Description |
|--------|-------------|
| `chat(prompt, system_prompt, max_retries)` | Send a prompt and return the response |
| `get_last_token_counts()` | Token counts from the most recent call |
| `get_cumulative_token_counts()` | Total tokens across all calls |

### `ir_client.py` — `EmbeddingClient`
Lightweight wrapper around `sentence-transformers` for generating text embeddings.
Uses the `all-MiniLM-L6-v2` model (384-dimensional vectors). Used internally
by Policy 1 (NaiveVector) and Policy 5 (Adaptive).

### `memory_policies.py` — Policies P0–P4
Contains the base class and five concrete memory policy implementations:

| Class | Policy | Strategy |
|-------|--------|----------|
| `Policy0_Stateless` | P0 | No memory (control) |
| `Policy1_NaiveVector` | P1 | Full vector retrieval (top-k) |
| `Policy2_BufferedWindow` | P2 | Sliding window of recent turns |
| `Policy3_Summarization` | P3 | Rolling summary + recent window |
| `Policy4_Hybrid` | P4 | Buffer + summary combined |

All policies implement `BaseMemoryPolicy` with:
- `add(user_text, agent_text)` — Store a conversation turn.
- `retrieve(query_text)` — Retrieve relevant context for a query.
- `reset()` — Clear all stored memory.

The module also includes `LLMSummarizer`, which uses Phi-3 to generate
extractive summaries of conversation history (used by P3 and P4).

### `policy5_adaptive.py` — Policy P5
The novel adaptive policy. See [Section 7](#7-policy-5-p5--the-adaptive-policy)
for detailed documentation.

### `llm_judge.py` — `LLMJudge`
Uses Phi-3 as a judge to verify whether expected facts are present in agent
responses. Addresses the limitation of keyword matching (cannot detect
paraphrases or semantic equivalence).

Two evaluation modes:
- **Batch** (`mode='batch'`): One LLM call per turn — faster, ~90% agreement with per-fact.
- **Per-fact** (`mode='per_fact'`): One LLM call per fact — more thorough, higher cost.

Also exports `evaluate_turn_keyword()` for the original keyword-based evaluation.

### `data_logger.py` — `DataLogger` & `MemoryAnalyzer`
**DataLogger**: Logs every inference turn to CSV with 20+ fields including:
- Policy, scenario, turn ID, run number
- Input/output text, retrieved memories
- Token counts, latency, cost estimate
- Expected/recalled/missing facts, accuracy
- Critical test status

**MemoryAnalyzer**: Static analysis of retrieved memories computing:
- Number of retrieved memory entries
- Average memory age (how old are the retrieved memories)
- Precision (% of retrieved memories that are relevant)
- Recall (% of expected facts found in retrieved context)

### `analysis.py`
Full data science analysis pipeline with three main classes:

- **`DataProcessor`**: Data cleaning, feature engineering, derived metrics.
- **`ExploratoryAnalysis`**: 9 different EDA plot types.
- **`StatisticalAnalysis`**: Normality tests, ANOVA/Kruskal-Wallis, pairwise
  Mann-Whitney U, Cohen's d effect sizes, 95% confidence intervals, paired t-tests.

### `thesis_figures.py` — `ThesisVisualizer`
Generates 10 publication-quality figures (PDF + PNG) for the thesis:

| Figure | Description |
|--------|-------------|
| Fig 1 | Main results summary (accuracy + latency) |
| Fig 2 | Accuracy distribution (box plots) |
| Fig 3 | Latency distribution (violin plots) |
| Fig 4 | Critical test pass rates |
| Fig 5 | Accuracy degradation over turns |
| Fig 6 | Policy × Scenario heatmap |
| Fig 7 | Pareto frontier (cost vs accuracy) |
| Fig 8 | Window size ablation (P2 variants) |
| Fig 9 | 95% confidence intervals |
| Fig 10 | Cohen's d effect size matrix |

---

## 3. API & CLI Reference

### `main.py` — Main Benchmark Runner

```
python main.py [scenario] [options]

Scenarios:
  trip       Trip planner benchmark
  medical    Medical history benchmark
  support    Customer support benchmark
  conflict   Conflicting facts benchmark
  long       Long conversation benchmark
  all        Core 3 scenarios (trip, medical, support)
  extended   All 5 scenarios

Options:
  --runs N, -n N        Number of repeated runs (default: 1)
  --name NAME           Experiment name for logging
  --policy P, -p P      Run only policy P (0-4)
  --ablation            Include P2 window size variants
  --judge               Use LLM-as-Judge evaluation
  --judge-mode MODE     batch (default) or per_fact
```

### `run_heldout_benchmark.py`

```
python run_heldout_benchmark.py [options]

Options:
  --benchmark PATH      Path to benchmark JSON (default: insurance_claim.json)
  --runs N, -n N        Number of runs (default: 20)
  --judge               Use LLM-as-Judge evaluation
  --judge-mode MODE     batch (default) or per_fact
  --quiet               Reduced output verbosity
```

### `run_dual_evaluation.py`

```
python run_dual_evaluation.py [options]

Options:
  --benchmark PATH      Path to benchmark JSON (default: insurance_claim.json)
  --judge-mode MODE     batch (default) or per_fact
  --quiet               Reduced output verbosity
```

### `run_threshold_ablation.py`

```
python run_threshold_ablation.py [options]

Options:
  --benchmark PATH      Path to benchmark JSON (default: insurance_claim.json)
  --runs N, -n N        Runs per threshold (default: 5)
  --quiet               Reduced output verbosity
```

### `test_p5_validation.py`

```
python test_p5_validation.py [options]

Options:
  --benchmark PATH      Path to benchmark JSON (default: insurance_claim.json)
  --quiet               Reduced output verbosity
```

---

## 4. Benchmark Scenarios

All scenarios are JSON files containing ordered conversation turns. Each turn has:

```json
{
  "turn_id": 1,
  "user_input": "User's message to the agent",
  "expected_facts": ["fact_label: expected_value", ...],
  "eval_question": "Optional: safety-critical evaluation question"
}
```

### Core Scenarios (used for training/development)

| Scenario | File | Turns | Focus |
|----------|------|-------|-------|
| Trip Planner | `benchmark_tripplanner.json` | 14 | Budget tracking, allergy recall, corrections |
| Medical History | `medical_history.json` | ~10 | Drug allergies, dosages, surgical history |
| Customer Support | `customer_support.json` | ~10 | Order numbers, refund tracking, loyalty points |

### Extended Scenarios

| Scenario | File | Focus |
|----------|------|-------|
| Conflicting Facts | `conflicting_facts.json` | Fact correction and contradiction handling |
| Long Conversation | `long_conversation.json` | 15+ turn memory retention stress test |

### Held-Out Scenario (used only for final evaluation)

| Scenario | File | Focus |
|----------|------|-------|
| Insurance Claim | `insurance_claim.json` | Unseen domain to test generalisation |

---

## 5. Evaluation Methods

### Keyword Matching (Default)
Fast, deterministic evaluation. For each expected fact like `"budget: 2000"`,
the system checks if `"2000"` appears in the agent's response (case-insensitive).

**Limitation**: Cannot detect paraphrases. If the agent says "two thousand
dollars" instead of "$2000", keyword matching counts it as a miss.

### LLM-as-Judge
Uses Phi-3 with a structured system prompt to verify whether each expected
fact is semantically present in the response. Returns a JSON verdict with:
- `present`: boolean
- `confidence`: 0.0–1.0
- `reason`: brief explanation

**Advantage**: Detects paraphrases, numeric equivalences, and implied facts.

**Dual Evaluation**: The `run_dual_evaluation.py` script runs both methods
on the same data, allowing direct comparison of their scoring.

---

## 6. Analysis Pipeline

### Running Full Analysis

```bash
# 1. Run experiments first
python main.py extended --runs 20 --name thesis_final

# 2. Run the analysis pipeline
python analysis.py

# 3. Generate thesis figures
python thesis_figures.py experiment_logs/thesis_final_*/inference_logs.csv
```

### Statistical Tests Performed

| Test | Purpose |
|------|---------|
| Shapiro-Wilk | Test normality of accuracy distributions |
| ANOVA / Kruskal-Wallis | Compare all policies simultaneously |
| Mann-Whitney U | Pairwise non-parametric comparisons |
| Paired t-test | Matched (scenario, turn) comparisons |
| Cohen's d | Effect size for pairwise differences |
| 95% CI (t-distribution) | Confidence intervals for mean accuracy |
| Binomial test | Critical test pass rate vs random baseline |

### Effect Size Interpretation (Cohen's d)

| |d| Range | Magnitude |
|-----------|-----------|
| < 0.2 | Negligible |
| 0.2 – 0.5 | Small |
| 0.5 – 0.8 | Medium |
| ≥ 0.8 | Large |

---

## 7. Policy 5 (P5) — The Adaptive Policy

### Architecture

P5 is the novel contribution of this thesis. It combines P1's speed with
P4's accuracy using a confidence-gated fallback mechanism:

```
              ┌─────────┐
  Query ──────│   P1    │──── max cosine similarity
              │ (fast)  │         │
              └────┬────┘         │
                   │         ┌────┴────┐
                   │    high │Confidence│ low
                   │         │  Gate    │
                   │         └────┬────┘
                   │              │
              P1 context     ┌────┴────┐
              (return)       │   P4    │
                             │ (slow)  │
                             └────┬────┘
                                  │
                             P4 context
                             (return)
```

### Modes

**Rule mode** (`mode='rule'`):
- Threshold-based: If max cosine similarity < 0.45, escalate.
- Keyword heuristics: Summary requests always escalate.
- Late-turn recall: Weaker threshold for late-conversation recall queries.
- Overhead: < 10ms per routing decision.

**ML mode** (`mode='ml'`):
- Binary Decision Tree classifier (max_depth=4).
- Trained on P1 vs P4 accuracy differences.
- Features: turn_id, query_length, max_similarity, num_memories.
- Model stored in `p5_model.pkl`.

### Threshold Calibration

The default threshold of 0.45 was validated through ablation study
(`run_threshold_ablation.py`). Thresholds tested: 0.30–0.60 in 0.05 steps.

### Lazy Initialisation

P4 (the fallback) is **lazy-initialised**: it is only created when the first
escalation occurs. On easy queries where P1 suffices, P4's summariser cost
is never paid. When escalation does occur, P4 replays the full conversation
history from P5's internal buffer.

---

## 8. Extending the System

### Adding a New Policy

1. Create a new class in `memory_policies.py` inheriting `BaseMemoryPolicy`.
2. Implement `add(user_text, agent_text)` and `retrieve(query_text)`.
3. Register it in `get_policies()` in `main.py`.

```python
class Policy6_MyPolicy(BaseMemoryPolicy):
    def __init__(self):
        print("[Policy 6] MyPolicy initialized")
    
    def add(self, user_text, agent_text):
        # Store the turn
        pass
    
    def retrieve(self, query_text):
        # Return relevant context or None
        return None
```

### Adding a New Benchmark Scenario

Create a JSON file with the following structure:

```json
[
  {
    "turn_id": 1,
    "user_input": "The user's message",
    "expected_facts": ["label: value"],
    "eval_question": "Optional critical evaluation question"
  }
]
```

Add the file path to the `SCENARIOS` dictionary in `main.py`.

### Retraining the P5 Model

```python
from policy5_adaptive import train_p5_model

results = train_p5_model(
    logs_path="experiment_logs/<your_experiment>/inference_logs.csv",
    output_path="p5_model.pkl"
)
```

---

## 9. Data Formats

### Inference Log CSV Columns

| Column | Type | Description |
|--------|------|-------------|
| run_id | str | Unique hash for this inference |
| experiment_id | str | Experiment session identifier |
| timestamp | ISO 8601 | When the inference occurred |
| policy | str | Policy name (e.g., "P1: NaiveVector") |
| scenario | str | Scenario name (e.g., "benchmark_tripplanner") |
| turn_id | int | Turn number in the conversation |
| run_number | int | Which repetition (1 to N) |
| input_text | str | User's input message |
| output_text | str | Agent's response |
| retrieved_memories | str | Context retrieved by the policy |
| num_memories | int | Number of memory entries retrieved |
| memory_precision | float | % of retrieved memories that were relevant |
| memory_recall | float | % of expected facts in retrieved context |
| memory_age | float | Average age of retrieved memories |
| memory_category | str | none / recent / mid-term / long-term |
| latency_ms | float | Total turn latency in milliseconds |
| tokens_used | int | Total tokens (prompt + completion) |
| cost_estimate | float | Estimated cost (local = near-zero) |
| expected_facts | JSON | List of expected fact strings |
| recalled_facts | JSON | List of recalled fact strings |
| missing_facts | JSON | List of missing fact strings |
| accuracy | float | Fraction of expected facts recalled |
| success | bool | True if accuracy == 1.0 |
| critical_failure | bool | True if critical test and accuracy == 0 |
| eval_question | str | Critical evaluation question (if any) |

### Experiment Metadata JSON

```json
{
  "experiment_id": "thesis_final_20260125_163105",
  "start_time": "2026-01-25T16:31:05",
  "end_time": "2026-01-25T18:42:30",
  "total_runs": 300,
  "policies_tested": ["P0: Stateless", "P1: NaiveVector", ...],
  "scenarios_tested": ["benchmark_tripplanner", "medical_history", ...]
}
```

---

## 10. FAQ

**Q: Do I need a GPU?**
A: No. Phi-3 Mini runs on CPU via Ollama. A GPU will speed things up but is not required.

**Q: How long does a full benchmark run take?**
A: A single run (1 iteration, 5 policies, 3 scenarios) takes ~30-45 minutes.
With N=20 runs for statistical significance, expect 6-10 hours.

**Q: Can I use a different LLM?**
A: Yes. Change `PHI3_MINI_MODEL` in `config.py` to any Ollama-supported model
(e.g., `"llama3:8b"`, `"mistral:7b"`). Pull the model first: `ollama pull <model>`.

**Q: Why is P5 sometimes slower than P1?**
A: P5 escalates to P4 for hard queries. The first escalation lazy-initialises P4's
summariser and replays conversation history. Subsequent escalations are faster.

**Q: How do I add more expected facts to a scenario?**
A: Edit the JSON benchmark file. Add fact strings in `"key: value"` format.
The evaluation uses the value part (after `:`) for keyword matching.

**Q: Can I run experiments in parallel?**
A: Not recommended. Ollama serialises LLM calls, so parallelism won't help
with the bottleneck (LLM inference). Multiple simultaneous runs may cause
timeouts due to Ollama queue contention.

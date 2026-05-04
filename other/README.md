# Additional Information for External Examiners

## Project Summary

This capstone project investigates **heuristic memory management strategies for
agentic AI systems** built on Small Language Models (SLMs). The work addresses a
fundamental challenge: how should a resource-constrained conversational AI agent
manage its memory to maximise factual recall while operating within tight latency
and computational budgets?

---

## Key Contributions

1. **Benchmarking Framework**: A reproducible benchmark system that evaluates
   6 memory policies (P0–P5) across 6 adversarial conversation scenarios,
   measuring accuracy, latency, token usage, and safety-critical test pass rates.

2. **Policy 5 (P5) — Adaptive Memory**: A novel confidence-gated memory policy
   that uses the primary retrieval system's cosine similarity scores to decide
   whether to escalate from a fast (P1-NaiveVector) to a thorough (P4-Hybrid)
   memory strategy. This achieves near-P1 latency for easy queries with P4-level
   accuracy for hard ones.

3. **Dual Evaluation Methodology**: A comparison framework showing that
   keyword-based evaluation systematically undercounts factual recall compared
   to an LLM-as-Judge approach, quantifying the bias.

4. **Statistical Rigour**: All experiments are replicated N=20 times with
   95% confidence intervals, Cohen's d effect sizes, and paired t-tests to
   ensure reliable conclusions.

---

## Technical Design Decisions

### Why Phi-3 Mini?
- Runs locally on commodity hardware (no GPU required).
- 3.8B parameters — representative of edge-deployable SLMs.
- Supports the thesis argument about resource-constrained agents.

### Why Ollama?
- Simple local inference server with a clean API.
- No cloud dependencies or API keys needed for reproduction.
- Cross-platform (macOS, Linux, Windows).

### Why not RAG with a full vector database?
- The project deliberately uses in-memory vector storage (numpy + cosine similarity)
  to simulate the constraints of edge deployment.
- FAISS is listed in requirements for potential future extension but the current
  implementation uses raw numpy for transparency and simplicity.

### Evaluation: Keyword Matching vs LLM-as-Judge
- Keyword matching is used as the primary evaluation for reproducibility
  (deterministic, fast, no LLM cost).
- The LLM-as-Judge is used to validate and quantify the keyword method's limitations.
- The dual evaluation script (`run_dual_evaluation.py`) runs both side-by-side.

---

## Experiment Execution Times

| Experiment | Configuration | Approximate Time |
|-----------|---------------|-----------------|
| Single benchmark run | 5 policies × 3 scenarios × 1 run | ~30–45 min |
| Full thesis benchmark | 5 policies × 5 scenarios × 20 runs | ~6–10 hours |
| Held-out benchmark | 7 policies × 1 scenario × 20 runs | ~3–5 hours |
| Dual evaluation | 7 policies × 1 scenario × 1 run | ~1–2 hours |
| Threshold ablation | 7 thresholds × 1 scenario × 5 runs | ~2–3 hours |

Times measured on Apple M1 Pro (10-core CPU, 16 GB RAM).

---

## Repository Structure for Examination

```
gilberttetteh_capstone/
├── documentation/
│   ├── readme.txt              ← How to compile/install/deploy
│   └── manual.md               ← Detailed software manual
│
├── resources/
│   └── README.md               ← Runtime resource documentation
│
├── other/
│   └── README.md               ← This file (examiner notes)
│
├── Source Code:
│   ├── main.py                 ← Main entry point
│   ├── config.py               ← Configuration
│   ├── llm_client.py           ← LLM wrapper
│   ├── ir_client.py            ← Embedding client
│   ├── memory_policies.py      ← Policies P0–P4
│   ├── policy5_adaptive.py     ← Policy P5 (novel contribution)
│   ├── llm_judge.py            ← LLM-as-Judge evaluation
│   ├── data_logger.py          ← Experiment logging
│   ├── analysis.py             ← Statistical analysis pipeline
│   └── thesis_figures.py       ← Figure generation
│
├── Experiment Scripts:
│   ├── run_heldout_benchmark.py
│   ├── run_dual_evaluation.py
│   ├── run_threshold_ablation.py
│   └── test_p5_validation.py
│
├── Benchmark Data:
│   ├── benchmark_tripplanner.json
│   ├── medical_history.json
│   ├── customer_support.json
│   ├── conflicting_facts.json
│   ├── long_conversation.json
│   └── insurance_claim.json
│
├── Pre-trained Model:
│   └── p5_model.pkl
│
├── Results & Outputs:
│   ├── experiment_logs/        ← Raw experiment data
│   ├── analysis_outputs/       ← EDA plots and statistics
│   ├── thesis_figures/         ← Publication figures
│   └── results.csv             ← Aggregate results
│
└── requirements.txt            ← Python dependencies
```

---

## Code Quality Notes

- **Type Hints**: All functions use Python type annotations for clarity.
- **Docstrings**: Every class and public method has a docstring.
- **Modularity**: Each concern (LLM, memory, evaluation, logging, analysis) is
  in its own module with clear interfaces.
- **Configurability**: All tuneable parameters are centralised in `config.py`.
- **Reproducibility**: Random seeds are set where applicable (e.g., `random_state=42`
  for the P5 Decision Tree).

---

## Known Limitations

1. **LLM Stochasticity**: Even with `temperature=0.1`, Phi-3 outputs vary between
   runs. This is why N=20 repetitions with statistical analysis are essential.

2. **Keyword Evaluation Bias**: Keyword matching undercounts recall by ~5–10pp
   on average compared to LLM-as-Judge. The thesis acknowledges this limitation.

3. **Local-Only Execution**: The system requires Ollama running locally. It does
   not support cloud-hosted LLM APIs (though `llm_client.py` could be adapted).

4. **Single LLM**: All experiments use Phi-3 Mini. Results may differ with other
   models. The architecture is model-agnostic but experiments are not.

5. **Sequential Execution**: Benchmarks run one turn at a time, one policy at a
   time. There is no parallelism due to Ollama's serial inference queue.

---

## Contact

For questions about this project, please contact the author through the
university's capstone project coordination system.

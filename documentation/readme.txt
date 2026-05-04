================================================================================
  HEURISTIC MEMORY MANAGEMENT FOR AGENTIC AI
  Memory Policy Benchmark System
  
  Author:  Gilbert Tetteh
  Course:  Undergraduate Capstone Project
  Date:    2026
================================================================================

TABLE OF CONTENTS
-----------------
  1. Project Overview
  2. System Requirements
  3. Installation Guide
  4. Configuration
  5. Running the System
  6. Project Structure
  7. Understanding the Policies
  8. Experiment Reproduction
  9. Output & Results
  10. Troubleshooting
  11. License & Acknowledgments

================================================================================
1. PROJECT OVERVIEW
================================================================================

This project implements and benchmarks six memory management policies for
Small Language Model (SLM) conversational agents. The system evaluates how
different memory strategies affect an AI agent's ability to retain and recall
facts over multi-turn conversations.

The core research question: "How should a resource-constrained AI agent
manage its conversation memory to maximise factual recall while minimising
latency and computational cost?"

Policies implemented:
  P0 - Stateless (control, no memory)
  P1 - Naive Vector (stores all turns as embeddings, retrieves top-k)
  P2 - Buffered Window (sliding window of recent turns)
  P3 - Summarization (rolling summary of older context)
  P4 - Hybrid (buffer + summary combined)
  P5 - Adaptive (P1 with confidence-gated fallback to P4)

The system uses Phi-3 Mini as the local LLM via Ollama, and evaluates
agent responses using both keyword matching and an LLM-as-Judge approach.

================================================================================
2. SYSTEM REQUIREMENTS
================================================================================

Hardware (Minimum):
  - CPU:  Modern multi-core processor (Intel i5/AMD Ryzen 5 or better)
  - RAM:  8 GB minimum (16 GB recommended for comfortable operation)
  - Disk: 5 GB free (for Ollama model + Python dependencies)
  - GPU:  Not required (runs on CPU via Ollama)

Software:
  - Operating System:  macOS 12+, Ubuntu 20.04+, or Windows 10+ (with WSL2)
  - Python:            3.10 or later
  - Ollama:            Latest version (https://ollama.ai)
  - Git:               For cloning the repository

================================================================================
3. INSTALLATION GUIDE
================================================================================

STEP 1: Install Ollama
-----------------------
Ollama is used to run the Phi-3 Mini language model locally.

  macOS:
    $ brew install ollama
    -- OR --
    Download from https://ollama.ai/download

  Linux:
    $ curl -fsSL https://ollama.ai/install.sh | sh

  Windows:
    Download the installer from https://ollama.ai/download

After installation, start the Ollama service:
    $ ollama serve

Then pull the Phi-3 Mini model:
    $ ollama pull phi3:mini

Verify the model is available:
    $ ollama list
    (You should see "phi3:mini" in the output)

STEP 2: Clone the Repository
-----------------------------
    $ git clone https://github.com/gilberttetteh/heuristic-memory-agentic-ai.git
    $ cd heuristic-memory-agentic-ai

STEP 3: Create a Python Virtual Environment
--------------------------------------------
    $ python3 -m venv .venv

Activate the virtual environment:
  macOS/Linux:
    $ source .venv/bin/activate

  Windows:
    $ .venv\Scripts\activate

STEP 4: Install Python Dependencies
------------------------------------
    $ pip install -r requirements.txt

This installs:
  - ollama           (client for Phi-3 communication)
  - faiss-cpu        (vector database for embedding storage)
  - sentence-transformers  (for generating text embeddings)
  - pandas           (data analysis)
  - numpy            (numerical computing)
  - matplotlib       (visualisation)
  - scipy            (statistical testing)
  - scikit-learn     (used by analysis.py and P5 model training)
  - seaborn          (used by analysis.py and thesis_figures.py)

Note: The sentence-transformers library will automatically download the
"all-MiniLM-L6-v2" embedding model (~80 MB) on first run.

STEP 5: Verify Installation
-----------------------------
Ensure Ollama is running in a separate terminal:
    $ ollama serve

Test the LLM client:
    $ python llm_client.py

Expected output:
    LLM Client initialized: phi3:mini
    Response: Four (or similar)
    Latency: XXX ms

Test the embedding client:
    $ python ir_client.py

Expected output:
    Loading embedding model: all-MiniLM-L6-v2...
    Embedding model loaded successfully.
    Vector dimensions: 384

================================================================================
4. CONFIGURATION
================================================================================

All configurable parameters are centralised in config.py:

  ML Component Config:
    PHI3_MINI_MODEL        = "phi3:mini"       Model identifier
    OLLAMA_TIMEOUT         = 60                Max seconds per LLM call
    OLLAMA_TEMPERATURE     = 0.1               Low for consistency
    OLLAMA_NUM_PREDICT     = 256               Max output tokens
    OLLAMA_NUM_CTX         = 2048              Context window limit

  IR Component Config:
    EMBEDDING_MODEL_NAME   = "all-MiniLM-L6-v2"   Sentence embedding model

  Policy Parameters:
    RETRIEVAL_K            = 3      P1: number of top-k retrievals
    BUFFER_K               = 8      P2: sliding window size
    SUMMARY_RECENT_WINDOW  = 3      P3: recent turns kept verbatim
    SUMMARY_TRIGGER_TURNS  = 5      P3: turns before summarisation begins
    HYBRID_BUFFER_SIZE     = 5      P4: buffer size
    HYBRID_SUMMARIZE_THRESHOLD = 6  P4: when to start summarising

  Experiment Config:
    DEFAULT_N_RUNS         = 1      Default repetitions
    MAX_CONTEXT_CHARS      = 3000   Truncate context if exceeded

These defaults were empirically validated through ablation studies.

================================================================================
5. RUNNING THE SYSTEM
================================================================================

IMPORTANT: Ensure Ollama is running before any command:
    $ ollama serve   (in a separate terminal)

--- 5.1 Main Benchmark ---

Run all policies on the core 3 scenarios:
    $ python main.py

Run a specific scenario:
    $ python main.py trip        (Trip Planner)
    $ python main.py medical     (Medical History)
    $ python main.py support     (Customer Support)
    $ python main.py conflict    (Conflicting Facts)
    $ python main.py long        (Long Conversation)

Run with multiple repetitions (thesis used N=20):
    $ python main.py all --runs 20 --name thesis_run

Run extended scenarios (all 5):
    $ python main.py extended --runs 5

Run with LLM-as-Judge evaluation:
    $ python main.py all --judge --judge-mode batch

Include P2 ablation variants:
    $ python main.py all --ablation

--- 5.2 Held-Out Benchmark (Insurance Claim) ---

Replicated benchmark with confidence intervals (N=20):
    $ python run_heldout_benchmark.py --runs 20

Quick validation (N=5):
    $ python run_heldout_benchmark.py --runs 5

With LLM-as-Judge:
    $ python run_heldout_benchmark.py --runs 20 --judge

--- 5.3 Dual Evaluation (Keyword vs LLM-as-Judge) ---

Compare keyword matching and LLM-as-Judge on the same data:
    $ python run_dual_evaluation.py
    $ python run_dual_evaluation.py --judge-mode per_fact

--- 5.4 Threshold Ablation Study ---

Test P5 at different confidence thresholds:
    $ python run_threshold_ablation.py --runs 5

--- 5.5 P5 Validation ---

Run all policies including P5 on the held-out benchmark:
    $ python test_p5_validation.py

--- 5.6 Analysis & Figures ---

Generate analysis outputs (requires experiment logs):
    $ python analysis.py

Generate thesis-quality figures:
    $ python thesis_figures.py experiment_logs/<experiment_folder>/inference_logs.csv

================================================================================
6. PROJECT STRUCTURE
================================================================================

gilberttetteh_capstone/
|
|-- main.py                    Main benchmark runner (CLI entry point)
|-- config.py                  Central configuration file
|-- llm_client.py              Ollama LLM wrapper with retry/timeout logic
|-- ir_client.py               Embedding client (sentence-transformers)
|-- memory_policies.py         Policies P0-P4 implementations
|-- policy5_adaptive.py        Policy P5 (Adaptive: P1 + confidence-gated P4)
|-- llm_judge.py               LLM-as-Judge evaluation layer
|-- data_logger.py             Experiment logging and memory analysis
|-- analysis.py                Full data science analysis pipeline
|-- thesis_figures.py          Publication-quality figure generator
|
|-- run_heldout_benchmark.py   Replicated held-out benchmark (N=20)
|-- run_dual_evaluation.py     Keyword vs LLM-as-Judge comparison
|-- run_threshold_ablation.py  Confidence threshold ablation study
|-- test_p5_validation.py      P5 validation on held-out data
|
|-- requirements.txt           Python dependencies
|-- p5_model.pkl               Pre-trained P5 binary escalation classifier
|
|-- Benchmark Scenarios (JSON):
|   |-- benchmark_tripplanner.json    Trip planning (core)
|   |-- medical_history.json          Medical history (core)
|   |-- customer_support.json         Customer support (core)
|   |-- conflicting_facts.json        Contradicting information
|   |-- long_conversation.json        Extended 15+ turn conversations
|   |-- insurance_claim.json          Held-out evaluation benchmark
|
|-- experiment_logs/           Raw experiment output (CSV + JSON)
|-- analysis_outputs/          Generated analysis plots and data
|-- thesis_figures/            Publication-quality figures (PDF + PNG)
|-- results.csv                Aggregate results from benchmark runs
|
|-- documentation/             Project documentation
|   |-- readme.txt             This file
|   |-- manual.md              User and developer manual
|
|-- resources/                 Runtime resources and assets
|-- other/                     Additional information for examiners

================================================================================
7. UNDERSTANDING THE POLICIES
================================================================================

P0: Stateless (Control)
  - No memory at all. Each turn is independent.
  - Serves as a baseline for comparison.
  - Always achieves lowest accuracy on later turns.

P1: Naive Vector (The Hoarder)
  - Stores every turn as a vector embedding (all-MiniLM-L6-v2).
  - On each query, retrieves the top-k most similar past turns.
  - Pros: Never forgets. Good for semantically similar recall.
  - Cons: Cannot handle corrections or contradictions well.

P2: Buffered Window (The Amnesiac)
  - Keeps only the last N turns in a sliding window.
  - Simple and fast, with minimal computational overhead.
  - Pros: Always has recent context. Low latency.
  - Cons: Catastrophic forgetting of early conversation facts.

P3: Summarization (The Professor)
  - Keeps recent turns verbatim + progressively summarises older turns.
  - Uses Phi-3 to generate extractive summaries.
  - Pros: Compact context. Captures key facts from entire conversation.
  - Cons: Summarisation latency. Risk of losing details.

P4: Hybrid (The Strategist)
  - Combines a recent buffer with a rolling summary of older turns.
  - Best of both worlds: recent detail + compressed history.
  - Pros: Highest accuracy. Handles corrections well.
  - Cons: Highest latency due to summarisation overhead.

P5: Adaptive (Confidence-Gated)
  - Defaults to P1 for every query (fast path).
  - Escalates to P4 only when retrieval confidence is low.
  - Confidence = max cosine similarity from P1's embeddings.
  - Uses either rule-based heuristics or a trained ML classifier.
  - Pros: P1-level latency for easy queries, P4 accuracy for hard ones.
  - The novel contribution of this thesis.

================================================================================
8. EXPERIMENT REPRODUCTION
================================================================================

To fully reproduce the thesis results:

  1. Follow installation steps 1-5 above.
  
  2. Run the main benchmark (20 runs):
     $ python main.py extended --runs 20 --name thesis_final

  3. Run the held-out benchmark:
     $ python run_heldout_benchmark.py --runs 20

  4. Run dual evaluation:
     $ python run_dual_evaluation.py

  5. Run threshold ablation:
     $ python run_threshold_ablation.py --runs 5

  6. Generate figures:
     $ python thesis_figures.py experiment_logs/thesis_final_*/inference_logs.csv

NOTE: Due to the stochastic nature of LLM inference (even with temperature=0.1),
exact numerical results may vary slightly between runs. The statistical analysis
(confidence intervals, effect sizes) accounts for this variance.

Full reproduction with N=20 runs across all policies and scenarios takes
approximately 6-10 hours depending on hardware.

================================================================================
9. OUTPUT & RESULTS
================================================================================

After running experiments, outputs are saved to:

  experiment_logs/<experiment_name>/
    inference_logs.csv         Per-turn inference data
    experiment_metadata.json   Experiment configuration

  results.csv                  Aggregate policy-level results
  
  analysis_outputs/            EDA plots and processed data
  thesis_figures/              Publication figures (PDF + PNG)

Key metrics reported:
  - Mean Accuracy (% of expected facts recalled)
  - Average Latency (ms per turn)
  - Critical Test Pass Rate (safety-critical scenarios)
  - Token Usage (actual Ollama API token counts)
  - Cohen's d effect sizes (pairwise policy comparisons)
  - 95% Confidence Intervals

================================================================================
10. TROUBLESHOOTING
================================================================================

Issue: "ollama: command not found"
  Solution: Install Ollama from https://ollama.ai/download

Issue: "Error: phi3:mini model not found"
  Solution: Run `ollama pull phi3:mini`

Issue: "Connection refused" or "Failed to connect to Ollama"
  Solution: Start the Ollama service with `ollama serve` in a separate terminal

Issue: Slow first run
  Reason: The sentence-transformers library downloads the embedding model
          on first use (~80 MB). Subsequent runs will be faster.

Issue: Memory errors with large experiments
  Solution: Reduce OLLAMA_NUM_CTX in config.py from 2048 to 1024

Issue: "ModuleNotFoundError" for any dependency
  Solution: Ensure virtual environment is activated and run:
            $ pip install -r requirements.txt

Issue: Different results across runs
  Expected: LLM inference is inherently stochastic. Use --runs 20 for
            statistical significance. The analysis tools compute confidence
            intervals to account for this.

Issue: Very slow latency (>30s per turn)
  Solution: Reduce OLLAMA_NUM_PREDICT in config.py to 128.
            Ensure no other heavy processes are using CPU.

================================================================================
11. LICENSE & ACKNOWLEDGMENTS
================================================================================

This project was developed as part of an undergraduate capstone project.

Technologies used:
  - Ollama (https://ollama.ai) - Local LLM inference
  - Phi-3 Mini (Microsoft) - Small Language Model
  - Sentence Transformers (Hugging Face) - Text embeddings
  - FAISS (Meta) - Vector similarity search
  - scikit-learn - Machine learning (P5 classifier)

================================================================================
  End of README
================================================================================

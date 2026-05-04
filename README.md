# Heuristic Memory Management for Agentic AI

A benchmarking framework for evaluating memory management policies in Small Language Model (SLM) conversational agents.

## Overview

This project implements and benchmarks **6 memory policies** (P0–P5) that control how an AI agent stores, summarises, and retrieves conversation history. The system uses **Phi-3 Mini** running locally via **Ollama** and evaluates agent performance across adversarial multi-turn conversation scenarios.

### Policies

| Policy | Name | Strategy |
|--------|------|----------|
| P0 | Stateless | No memory (control) |
| P1 | NaiveVector | Full embedding store, top-k retrieval |
| P2 | BufferedWindow | Sliding window of recent turns |
| P3 | Summarization | Rolling LLM summary + recent window |
| P4 | Hybrid | Buffer + summary combined |
| **P5** | **Adaptive** | **P1 + confidence-gated P4 fallback** *(novel)* |

## Quick Start

```bash
# 1. Install Ollama and pull Phi-3
ollama pull phi3:mini

# 2. Clone and set up
git clone https://github.com/gilberttetteh/heuristic-memory-agentic-ai.git
cd heuristic-memory-agentic-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Start Ollama (separate terminal)
ollama serve

# 4. Run the benchmark
python main.py all --runs 1
```

## Key Features

- **6 memory policies** with clean, extensible architecture
- **6 benchmark scenarios** testing budget tracking, medical recall, corrections, and more
- **Dual evaluation**: keyword matching + LLM-as-Judge
- **Statistical analysis**: N=20 runs, confidence intervals, Cohen's d, paired t-tests
- **Publication-quality figures** generated automatically
- **P5 Adaptive Policy**: Novel confidence-gated fallback achieving P1 latency with P4 accuracy

## Documentation

- [`documentation/readme.txt`](documentation/readme.txt) — Full installation and deployment guide
- [`documentation/manual.md`](documentation/manual.md) — Software manual and API reference
- [`resources/README.md`](resources/README.md) — Runtime resources documentation
- [`other/README.md`](other/README.md) — Additional notes for examiners

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) with `phi3:mini` model
- See [`requirements.txt`](requirements.txt) for Python dependencies

## License

Undergraduate Capstone Project — Ashesi University

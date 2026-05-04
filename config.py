"""
Central configuration file for memory policy benchmark.
"""

# --- 1. ML Component Config ---
PHI3_MINI_MODEL = "phi3:mini"

AGENT_SYSTEM_PROMPT = """You are a helpful assistant. 
Keep responses concise (2-3 sentences max unless asked for detail).
Use provided context to answer accurately.
Always acknowledge key facts from context (allergies, budgets, order numbers)."""

# LLM performance tuning - critical for fixing Policy 2 latency
OLLAMA_TIMEOUT = 60          # Max seconds per LLM call
OLLAMA_TEMPERATURE = 0.1     # Low for consistency across N runs
OLLAMA_NUM_PREDICT = 256     # Max output tokens (shorter = faster)
OLLAMA_NUM_CTX = 2048        # Context window limit

# --- 2. Information Retrieval Component Config ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- 3. Policy Parameters ---
# Policy 1 (Naive Vector)
RETRIEVAL_K = 3

# Policy 2 (Buffered Window)
BUFFER_K = 8  

# Policy 3 (Summarization)
SUMMARY_RECENT_WINDOW = 3
SUMMARY_TRIGGER_TURNS = 5

# Policy 4 (Hybrid)
HYBRID_BUFFER_SIZE = 5
HYBRID_SUMMARIZE_THRESHOLD = 6

# --- 4. Experiment Config ---
DEFAULT_N_RUNS = 1
MAX_CONTEXT_CHARS = 3000  # truncate context if it exceeds this
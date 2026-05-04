"""
LLM client wrapper with timeout, retry logic, and performance optimizations.

Token tracking uses the actual counts returned by the Ollama API
(prompt_eval_count, eval_count) rather than character-based estimation.
"""
import time
from typing import Tuple, Optional
import ollama
import config


class LLMClient:
    """Wrapper for Ollama client with performance optimizations and token tracking."""

    def __init__(self, model: str = None):
        self.model = model or config.PHI3_MINI_MODEL
        self.timeout = config.OLLAMA_TIMEOUT
        self.options = {
            'temperature': config.OLLAMA_TEMPERATURE,
            'num_predict': config.OLLAMA_NUM_PREDICT,
            'num_ctx': config.OLLAMA_NUM_CTX,
        }

        # Cumulative token tracking
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

        # Last-call token counts (available after each chat call)
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0

        try:
            self.client = ollama.Client()
            self.client.show(self.model)
            print(f"LLM Client initialized: {self.model}")
        except Exception as e:
            print(f"Error: {e}")
            print(f"Run: ollama pull {self.model}")
            raise SystemExit(1)

    def chat(self, prompt: str, system_prompt: str = None,
             max_retries: int = 2) -> str:
        """
        Send prompt to LLM with retry logic.
        Automatically truncates overly long prompts.

        After each successful call, token counts are available via:
            self.last_prompt_tokens
            self.last_completion_tokens
            self.last_total_tokens
        """
        system_prompt = system_prompt or config.AGENT_SYSTEM_PROMPT

        # truncate prompt if too long
        prompt = self._truncate_prompt(prompt)

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': prompt}
        ]

        for attempt in range(max_retries + 1):
            try:
                start = time.time()
                response = self.client.chat(
                    model=self.model,
                    messages=messages,
                    options=self.options
                )
                elapsed = time.time() - start

                # Extract actual token counts from Ollama response
                self.last_prompt_tokens = response.get('prompt_eval_count', 0)
                self.last_completion_tokens = response.get('eval_count', 0)
                self.last_total_tokens = (self.last_prompt_tokens
                                          + self.last_completion_tokens)

                # Update cumulative counters
                self.total_prompt_tokens += self.last_prompt_tokens
                self.total_completion_tokens += self.last_completion_tokens
                self.total_calls += 1

                # Warn if slow
                if elapsed > 30:
                    print(f"  [LLM] Slow response: {elapsed:.1f}s")

                return response['message']['content']

            except Exception as e:
                if attempt < max_retries:
                    wait = 2 ** attempt
                    print(f"  [LLM] Retry {attempt + 1}/{max_retries} after {wait}s: {e}")
                    time.sleep(wait)
                else:
                    print(f"  [LLM] Failed after {max_retries + 1} attempts: {e}")
                    # Reset last-call counters on failure
                    self.last_prompt_tokens = 0
                    self.last_completion_tokens = 0
                    self.last_total_tokens = 0
                    return "[Error: LLM request failed]"

    def get_last_token_counts(self) -> dict:
        """Return token counts from the most recent chat call."""
        return {
            'prompt_tokens': self.last_prompt_tokens,
            'completion_tokens': self.last_completion_tokens,
            'total_tokens': self.last_total_tokens,
        }

    def get_cumulative_token_counts(self) -> dict:
        """Return cumulative token counts across all calls."""
        return {
            'total_prompt_tokens': self.total_prompt_tokens,
            'total_completion_tokens': self.total_completion_tokens,
            'total_tokens': self.total_prompt_tokens + self.total_completion_tokens,
            'total_calls': self.total_calls,
        }

    def _truncate_prompt(self, prompt: str) -> str:
        """Truncate prompt to prevent context overflow."""
        max_chars = config.MAX_CONTEXT_CHARS
        if len(prompt) <= max_chars:
            return prompt

        # Keep beginning and end, truncate middle
        keep = max_chars // 2
        truncated = (prompt[:keep]
                     + "\n\n[...context truncated...]\n\n"
                     + prompt[-keep:])
        return truncated


if __name__ == "__main__":
    print("--- Testing LLMClient ---")
    client = LLMClient()

    start = time.time()
    response = client.chat("What is 2+2? Answer in one word.")
    elapsed = (time.time() - start) * 1000

    print(f"Response: {response}")
    print(f"Latency: {elapsed:.0f} ms")
    print(f"Token counts: {client.get_last_token_counts()}")
    print(f"Cumulative: {client.get_cumulative_token_counts()}")
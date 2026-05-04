"""
Memory policies for SLM conversation agents.

Policies:
0. Stateless (control)
1. Naive Vector (full retrieval)
2. Buffered Window (sliding window)
3. Summarization (rolling summary)
4. Hybrid (buffer + summary)
"""
from abc import ABC, abstractmethod
from collections import deque
from typing import List, Optional, Callable
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama
import config


# ---------------------------------------------------------------------------
# LLM-based summarizer (shared by Policy 3 and Policy 4)
# ---------------------------------------------------------------------------
class LLMSummarizer:
    """
    Uses the local Phi-3 model to produce extractive summaries of
    conversation history, replacing the keyword-based fallback.

    Designed to be passed as `summarizer_fn` to Policy3 / Policy4.
    The instance is callable: `summary = summarizer(text)`
    """

    SUMMARIZE_PROMPT = (
        "You are a memory summarizer for a conversational assistant.\n"
        "Given the conversation excerpt below, extract ALL key facts as a "
        "compact bullet list. Preserve:\n"
        "- Names, numbers, dates, amounts (exact values)\n"
        "- Allergies, medical conditions, dietary restrictions\n"
        "- Preferences, decisions, corrections/updates\n"
        "- Order IDs, claim numbers, reference codes\n\n"
        "Rules:\n"
        "- If a fact was CORRECTED later, keep ONLY the latest value\n"
        "- Use '|' to separate facts on one line\n"
        "- Maximum 400 characters total\n"
        "- Do NOT include pleasantries or filler\n\n"
        "Conversation excerpt:\n{text}\n\n"
        "Key facts summary:"
    )

    def __init__(self, model: str = None):
        self.model = model or config.PHI3_MINI_MODEL
        self.client = ollama.Client()
        self.options = {
            'temperature': 0.0,
            'num_predict': 150,
            'num_ctx': 2048,
        }

    def __call__(self, text: str) -> str:
        """Summarize text using the LLM. Falls back to keyword extraction on error."""
        try:
            prompt = self.SUMMARIZE_PROMPT.format(text=text[:2000])  # cap input
            response = self.client.chat(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                options=self.options,
            )
            summary = response['message']['content'].strip()
            # Enforce length cap
            return summary[:400] if len(summary) > 400 else summary
        except Exception as e:
            # Fallback to keyword extraction if LLM fails
            print(f"  [LLMSummarizer] Fallback to keywords: {e}")
            return _extract_key_facts_static(text)


def _extract_key_facts_static(text: str) -> str:
    """Standalone keyword extractor used as fallback for the LLM summarizer."""
    keywords = [
        'allergy', 'allergic', 'medication', 'surgery', 'condition', 'symptom',
        'penicillin', 'amoxicillin', 'latex', 'lisinopril', 'blood pressure',
        'appendectomy', 'dosage', 'mg', 'nickel',
        'budget', 'destination', 'tokyo', 'brazil', 'shrimp', 'vegetarian',
        'spicy', 'hotel', 'ryokan', 'duration', 'day',
        'order', '#', '$', 'refund', 'replacement', 'exchange', 'damaged',
        'shipping', 'keyboard', 'laptop', 'loyalty', 'points',
        'deadline', 'client', 'developer', 'designer', 'react', 'vue',
        'wedding', 'guest', 'photographer', 'peanut', 'deposit', 'venue',
    ]
    lines = text.split('\n')
    key_facts = []
    for line in lines:
        line_lower = line.lower()
        if any(kw in line_lower for kw in keywords):
            clean = line.strip()
            if clean and clean not in key_facts:
                key_facts.append(clean)
    summary = " | ".join(key_facts[:12])
    return summary[:400] if len(summary) > 400 else summary


class BaseMemoryPolicy(ABC):
    """Base interface for all memory policies."""
    
    @abstractmethod
    def add(self, user_text: str, agent_text: str):
        """Store a conversation turn."""
        pass

    @abstractmethod
    def retrieve(self, query_text: str) -> Optional[str]:
        """Retrieve relevant context for a query."""
        pass
    
    def reset(self):
        """Reset memory state. Override in subclasses."""
        pass


class Policy0_Stateless(BaseMemoryPolicy):
    """Policy 0: No memory (control group)."""
    
    def __init__(self):
        print("[Policy 0] Stateless initialized")
    
    def add(self, user_text: str, agent_text: str):
        pass
    
    def retrieve(self, query_text: str) -> Optional[str]:
        return None


class Policy1_NaiveVector(BaseMemoryPolicy):
    """
    Policy 1: The Hoarder
    Stores all turns as embeddings, retrieves top-k by similarity.
    """
    
    def __init__(self, model_name: str = None, top_k: int = None):
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.top_k = top_k or config.RETRIEVAL_K
        self.model = SentenceTransformer(self.model_name)
        self.memories: List[str] = []
        self.embeddings: List[np.ndarray] = []
        print(f"[Policy 1] NaiveVector initialized (top_k={self.top_k})")
    
    def add(self, user_text: str, agent_text: str):
        memory = f"User: {user_text}\nAgent: {agent_text}"
        self.memories.append(memory)
        embedding = self.model.encode(memory, convert_to_numpy=True)
        self.embeddings.append(embedding)
    
    def retrieve(self, query_text: str) -> Optional[str]:
        if not self.memories:
            return None
        
        query_emb = self.model.encode(query_text, convert_to_numpy=True)
        
        # Compute similarities
        similarities = []
        for emb in self.embeddings:
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
            similarities.append(sim)
        
        # Get top-k indices
        k = min(self.top_k, len(self.memories))
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        return "\n\n".join(self.memories[i] for i in top_indices)
    
    def reset(self):
        self.memories = []
        self.embeddings = []


class Policy2_BufferedWindow(BaseMemoryPolicy):
    """
    Policy 2: The Amnesiac
    Keeps only the last N turns in a sliding window.
    """
    
    def __init__(self, window_size: int = None):
        self.window_size = window_size or config.BUFFER_K
        self.buffer = deque(maxlen=self.window_size)
        print(f"[Policy 2] BufferedWindow initialized (size={self.window_size})")
    
    def add(self, user_text: str, agent_text: str):
        turn = f"User: {user_text}\nAgent: {agent_text}"
        self.buffer.append(turn)
    
    def retrieve(self, query_text: str) -> Optional[str]:
        if not self.buffer:
            return None
        return "\n\n".join(self.buffer)
    
    def reset(self):
        self.buffer.clear()


class Policy3_Summarization(BaseMemoryPolicy):
    """
    Policy 3: The Professor
    Keeps recent turns verbatim, progressively summarizes older context.

    By default uses the LLM-based summarizer (LLMSummarizer) which calls
    Phi-3 to produce extractive summaries. Falls back to keyword extraction
    if the LLM is unavailable. Pass use_llm_summarizer=False to force the
    keyword-based fallback.
    """

    def __init__(self, recent_window: int = None, summarize_after: int = None,
                 summarizer_fn: Callable[[str], str] = None,
                 use_llm_summarizer: bool = True):
        self.recent_window = recent_window or config.SUMMARY_RECENT_WINDOW
        self.summarize_after = summarize_after or config.SUMMARY_TRIGGER_TURNS

        # Determine summarizer: explicit fn > LLM > keyword fallback
        if summarizer_fn is not None:
            self.summarizer_fn = summarizer_fn
            summarizer_label = "custom"
        elif use_llm_summarizer:
            try:
                self.summarizer_fn = LLMSummarizer()
                summarizer_label = "LLM"
            except Exception:
                self.summarizer_fn = self._extract_key_facts
                summarizer_label = "keyword (LLM init failed)"
        else:
            self.summarizer_fn = self._extract_key_facts
            summarizer_label = "keyword"

        self.recent_turns = deque(maxlen=self.recent_window)
        self.summary: Optional[str] = None
        self.turn_count = 0
        print(f"[Policy 3] Summarization initialized (recent={self.recent_window}, summarizer={summarizer_label})")
    
    def add(self, user_text: str, agent_text: str):
        turn = f"User: {user_text}\nAgent: {agent_text}"
        self.turn_count += 1
        
        # After threshold, summarize oldest turn before adding new one
        if self.turn_count > self.summarize_after and len(self.recent_turns) == self.recent_window:
            oldest = self.recent_turns[0]  # Will be dropped
            self._update_summary(oldest)
        
        self.recent_turns.append(turn)
    
    def _update_summary(self, turn_to_add: str):
        """Add turn to rolling summary."""
        if self.summary:
            combined = f"{self.summary}\n{turn_to_add}"
        else:
            combined = turn_to_add
        self.summary = self.summarizer_fn(combined)
    
    def retrieve(self, query_text: str) -> Optional[str]:
        parts = []
        if self.summary:
            parts.append(f"[Summary]\n{self.summary}")
        if self.recent_turns:
            parts.append(f"[Recent]\n" + "\n\n".join(self.recent_turns))
        return "\n\n---\n\n".join(parts) if parts else None
    
    def reset(self):
        self.recent_turns.clear()
        self.summary = None
        self.turn_count = 0
    
    @staticmethod
    def _extract_key_facts(text: str) -> str:
        """Extract key facts based on keywords."""
        keywords = [
            # Medical
            'allergy', 'allergic', 'medication', 'surgery', 'condition', 'symptom',
            'penicillin', 'amoxicillin', 'latex', 'lisinopril', 'blood pressure',
            'appendectomy', 'dosage', 'mg', 'nickel',
            # Travel
            'budget', 'destination', 'tokyo', 'brazil', 'shrimp', 'vegetarian',
            'spicy', 'hotel', 'ryokan', 'duration', 'day',
            # Support
            'order', '#', '$', 'refund', 'replacement', 'exchange', 'damaged',
            'shipping', 'keyboard', 'laptop', 'loyalty', 'points',
        ]
        
        lines = text.split('\n')
        key_facts = []
        
        for line in lines:
            line_lower = line.lower()
            if any(kw in line_lower for kw in keywords):
                clean = line.strip()
                if clean and clean not in key_facts:
                    key_facts.append(clean)
        
        # Limit summary length
        summary = " | ".join(key_facts[:12])
        return summary[:400] if len(summary) > 400 else summary


class Policy4_Hybrid(BaseMemoryPolicy):
    """
    Policy 4: The Strategist
    Combines buffer (recent detail) + summary (compressed history).

    Architecture:
    - Buffer: Last N turns with full detail
    - Summary: Key facts from all turns before buffer
    - Retrieval: Returns both for optimal context

    Uses the LLM-based summarizer by default. Pass use_llm_summarizer=False
    to fall back to keyword-based extraction.
    """

    def __init__(self, buffer_size: int = None, summarize_threshold: int = None,
                 summarizer_fn: Callable[[str], str] = None,
                 use_llm_summarizer: bool = True):
        self.buffer_size = buffer_size or config.HYBRID_BUFFER_SIZE
        self.summarize_threshold = summarize_threshold or config.HYBRID_SUMMARIZE_THRESHOLD

        if summarizer_fn is not None:
            self.summarizer_fn = summarizer_fn
            summarizer_label = "custom"
        elif use_llm_summarizer:
            try:
                self.summarizer_fn = LLMSummarizer()
                summarizer_label = "LLM"
            except Exception:
                self.summarizer_fn = self._smart_summarize
                summarizer_label = "keyword (LLM init failed)"
        else:
            self.summarizer_fn = self._smart_summarize
            summarizer_label = "keyword"

        self.buffer = deque(maxlen=self.buffer_size)
        self.all_turns: List[str] = []
        self.summary: Optional[str] = None
        self.turn_count = 0
        print(f"[Policy 4] Hybrid initialized (buffer={self.buffer_size}, threshold={self.summarize_threshold}, summarizer={summarizer_label})")
    
    def add(self, user_text: str, agent_text: str):
        turn = f"User: {user_text}\nAgent: {agent_text}"
        self.buffer.append(turn)
        self.all_turns.append(turn)
        self.turn_count += 1
        
        # Update summary after threshold
        if self.turn_count >= self.summarize_threshold:
            self._rebuild_summary()
    
    def _rebuild_summary(self):
        """Summarize all turns except those in buffer."""
        turns_to_summarize = self.all_turns[:-self.buffer_size] if len(self.all_turns) > self.buffer_size else []
        if turns_to_summarize:
            combined = "\n\n".join(turns_to_summarize)
            self.summary = self.summarizer_fn(combined)
    
    def retrieve(self, query_text: str) -> Optional[str]:
        parts = []
        if self.summary:
            parts.append(f"[Key Facts from Earlier]\n{self.summary}")
        if self.buffer:
            parts.append(f"[Recent Conversation]\n" + "\n\n".join(self.buffer))
        return "\n\n---\n\n".join(parts) if parts else None
    
    def reset(self):
        self.buffer.clear()
        self.all_turns = []
        self.summary = None
        self.turn_count = 0
    
    @staticmethod
    def _smart_summarize(text: str) -> str:
        """
        Smart extractive summarization:
        - Extracts key facts with keywords
        - Preserves numbers, names, and specific details
        """
        keywords = [
            # Medical
            'allergy', 'allergic', 'medication', 'surgery', 'condition', 'symptom',
            'penicillin', 'amoxicillin', 'latex', 'lisinopril', 'blood pressure',
            'appendectomy', 'dosage', 'mg', 'nickel',
            # Travel
            'budget', 'destination', 'tokyo', 'brazil', 'shrimp', 'vegetarian',
            'spicy', 'hotel', 'ryokan', 'duration', 'day',
            # Support
            'order', '#', '$', 'refund', 'replacement', 'exchange', 'damaged',
            'shipping', 'keyboard', 'laptop', 'usb', 'loyalty', 'points',
        ]
        
        lines = text.split('\n')
        facts = []
        seen = set()
        
        for line in lines:
            line_clean = line.strip()
            if not line_clean:
                continue
            
            line_lower = line_clean.lower()
            
            # Check for keywords or numbers
            has_keyword = any(kw in line_lower for kw in keywords)
            has_number = any(c.isdigit() for c in line_clean)
            has_dollar = '$' in line_clean
            
            if has_keyword or has_number or has_dollar:
                # Extract the key part
                if line_clean.startswith('User:'):
                    fact = line_clean[5:].strip()
                elif line_clean.startswith('Agent:'):
                    continue  # Skip agent responses in summary
                else:
                    fact = line_clean
                
                # Deduplicate
                fact_key = fact.lower()[:50]
                if fact_key not in seen and len(fact) > 5:
                    seen.add(fact_key)
                    facts.append(fact)
        
        # Build compact summary
        summary = " | ".join(facts[:15])
        return summary[:500] if len(summary) > 500 else summary


# Factory function for easy policy creation
def create_policy(policy_id: int, **kwargs) -> BaseMemoryPolicy:
    """Create a memory policy by ID."""
    policies = {
        0: Policy0_Stateless,
        1: Policy1_NaiveVector,
        2: Policy2_BufferedWindow,
        3: Policy3_Summarization,
        4: Policy4_Hybrid,
    }
    
    if policy_id not in policies:
        raise ValueError(f"Unknown policy ID: {policy_id}")
    
    return policies[policy_id](**kwargs)


if __name__ == "__main__":
    # Quick test of all policies
    print("\n--- Testing Memory Policies ---\n")
    
    test_turns = [
        ("My budget is $2000 and I'm allergic to shrimp", "Got it! Budget $2000, noted shrimp allergy."),
        ("I want to visit Tokyo", "Tokyo is a great choice!"),
        ("What was my budget again?", "Your budget is $2000."),
    ]
    
    def test_policy(policy, name):
        print(f"\n{name}")
        print("-" * 40)
        
        for user, agent in test_turns:
            policy.add(user, agent)
        
        context = policy.retrieve("What are my constraints?")
        if context:
            print(f"Retrieved ({len(context)} chars):")
            print(context[:200] + "..." if len(context) > 200 else context)
        else:
            print("No context retrieved")
    
    test_policy(Policy0_Stateless(), "Policy 0: Stateless")
    test_policy(Policy1_NaiveVector(top_k=2), "Policy 1: NaiveVector")
    test_policy(Policy2_BufferedWindow(window_size=3), "Policy 2: BufferedWindow")
    test_policy(Policy3_Summarization(recent_window=2), "Policy 3: Summarization")
    test_policy(Policy4_Hybrid(buffer_size=2, summarize_threshold=2), "Policy 4: Hybrid")
"""
Policy 5: P1 + Confidence-Gated Fallback
==========================================
Defaults to NaiveVector (P1) for every query.
Escalates to Hybrid (P4) ONLY when retrieval confidence is low.

Architecture:
  Fast path (~5s):  P1 vector retrieval for most queries
  Slow path (~15s): P4 hybrid fallback only for hard cases
  Confidence gate:  cosine similarity scores from P1's embeddings
  Optional ML gate: binary "escalate yes/no" decision tree

This replaces the upfront multi-class router with a confidence-
gated fallback, achieving P1 latency on easy cases with better
accuracy on hard ones.
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import numpy as np

from memory_policies import (
    BaseMemoryPolicy,
    Policy1_NaiveVector,
    Policy4_Hybrid
)


class Policy5_Adaptive(BaseMemoryPolicy):
    """
    Policy 5: P1 with Confidence-Gated Fallback

    Default path:  NaiveVector (P1) — runs on every query
    Escalation:    Hybrid (P4) — lazy-init, only when P1 confidence is low
    Confidence:    max cosine similarity from P1's retrieved embeddings

    Modes:
      'rule'  — threshold + lightweight heuristics (<10ms routing overhead)
      'ml'    — binary classifier: escalate yes/no (supports legacy multi-class)
    """

    # Below this cosine similarity, escalate to P4
    DEFAULT_CONFIDENCE_THRESHOLD = 0.45

    # Cache routing decisions for this many turns
    CACHE_TTL_TURNS = 3

    def __init__(self,
                 mode: str = 'rule',
                 model_path: Optional[str] = None,
                 confidence_threshold: Optional[float] = None,
                 optimization: str = 'balanced'):
        self.mode = mode
        self.optimization = optimization
        self.confidence_threshold = (
            confidence_threshold or self.DEFAULT_CONFIDENCE_THRESHOLD
        )

        # Primary strategy: always P1
        self._p1 = Policy1_NaiveVector(top_k=3)

        # Fallback: P4 (lazy-init to avoid paying summariser cost upfront)
        self._p4: Optional[Policy4_Hybrid] = None
        self._p4_synced_to: int = 0

        # Conversation state
        self._history: List[Tuple[str, str]] = []
        self.turn_count: int = 0
        self.current_scenario: Optional[str] = None

        # Routing cache: cache_key -> (turn_number, should_escalate)
        self._routing_cache: Dict[str, Tuple[int, bool]] = {}

        # Selection tracking (consumed by benchmarks / analysis)
        self.selection_history: List[Dict] = []

        # ML model (binary escalation or legacy multi-class)
        self.model = None
        self.scaler = None
        self.label_encoder = None          # only for legacy multi-class
        self.model_features: Optional[List[str]] = None
        self._model_is_binary: bool = False

        # Load model if available
        candidate = (
            Path(model_path) if model_path
            else Path(__file__).with_name("p5_model.pkl")
        )
        if candidate.exists():
            self._load_model(str(candidate))

        mode_label = f"mode={mode}"
        if self.model is not None:
            kind = "binary" if self._model_is_binary else "legacy-multiclass"
            mode_label += f", model={kind}"
        print(f"[Policy 5] Adaptive initialized ({mode_label})")

    # ------------------------------------------------------------------
    # Model loading (binary + legacy multi-class)
    # ------------------------------------------------------------------
    def _load_model(self, model_path: str):
        """Load trained ML model, detecting binary vs legacy format."""
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)

            self.model = data.get('model')
            self.scaler = data.get('scaler')
            self.model_features = data.get('features')

            if data.get('model_type') == 'binary_escalation':
                self._model_is_binary = True
                self.label_encoder = None
            else:
                self._model_is_binary = False
                self.label_encoder = data.get('label_encoder')

            print(f"[Policy 5] Loaded ML model")
        except Exception as e:
            print(f"[Policy 5] Model load failed: {e}")
            self.model = None

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------
    def set_scenario(self, scenario: str):
        """Set current scenario (used by benchmark runner)."""
        self.current_scenario = scenario

    def add(self, user_text: str, agent_text: str):
        """Store a conversation turn in P1 (always) and P4 (if active)."""
        self.turn_count += 1
        self._history.append((user_text, agent_text))

        # Always feed P1
        self._p1.add(user_text, agent_text)

        # Feed P4 only if already initialised
        if self._p4 is not None:
            self._p4.add(user_text, agent_text)
            self._p4_synced_to = len(self._history)

    def retrieve(self, query_text: str) -> Optional[str]:
        """
        Fast path: run P1, check confidence, return if good.
        Slow path: escalate to P4 only when confidence is low.
        """
        current_turn = self.turn_count + 1

        # Step 1: Always run P1 and extract confidence
        p1_context, max_sim, mean_sim = self._retrieve_with_confidence(
            query_text
        )

        # Step 2: Should we escalate?
        should_escalate = self._should_escalate(
            query_text, current_turn, max_sim, mean_sim
        )

        # Step 3: Return result
        if should_escalate:
            self._ensure_p4()
            context = self._p4.retrieve(query_text)
            selected = 'P4'
        else:
            context = p1_context
            selected = 'P1'

        self.selection_history.append({
            'turn': current_turn,
            'selected': selected,
            'max_sim': float(max_sim) if max_sim is not None else 0.0,
            'escalated': should_escalate,
        })

        return context

    # ------------------------------------------------------------------
    # P1 retrieval with confidence extraction
    # ------------------------------------------------------------------
    def _retrieve_with_confidence(
        self, query_text: str
    ) -> Tuple[Optional[str], float, float]:
        """
        Run P1's vector retrieval and extract similarity scores.

        Returns (context_string, max_similarity, mean_similarity).
        Reuses P1's embedding model — no extra model load.
        """
        if not self._p1.memories:
            return None, 0.0, 0.0

        # Encode query once (same model P1 uses internally)
        query_emb = self._p1.model.encode(
            query_text, convert_to_numpy=True
        )

        # Cosine similarities against all stored embeddings
        similarities = []
        for emb in self._p1.embeddings:
            sim = float(
                np.dot(query_emb, emb)
                / (np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-10)
            )
            similarities.append(sim)

        max_sim = max(similarities)
        mean_sim = float(np.mean(similarities))

        # Build P1's top-k context directly (avoids encoding query twice)
        k = min(self._p1.top_k, len(self._p1.memories))
        top_indices = np.argsort(similarities)[-k:][::-1]
        context = "\n\n".join(self._p1.memories[i] for i in top_indices)

        return context, max_sim, mean_sim

    # ------------------------------------------------------------------
    # Escalation decision
    # ------------------------------------------------------------------
    def _should_escalate(
        self, query_text: str, turn: int,
        max_sim: float, mean_sim: float
    ) -> bool:
        """
        Decide whether to escalate from P1 to P4.

        Rule mode:  confidence threshold + lightweight heuristics (<10ms)
        ML mode:    binary classifier or legacy multi-class prediction
        """
        # Early turns: P1 / buffer is always sufficient
        if turn <= 3:
            return False

        # Nothing stored yet — escalation can't help
        if not self._p1.memories:
            return False

        # ML mode
        if self.mode == 'ml' and self.model is not None:
            return self._ml_escalate(query_text, turn, max_sim)

        # Rule mode
        return self._rule_escalate(query_text, turn, max_sim)

    def _rule_escalate(
        self, query_text: str, turn: int, max_sim: float
    ) -> bool:
        """
        Rule-based escalation using lightweight heuristics.
        All checks are string ops + float comparisons (<10ms).
        """
        # Check cache first
        cache_key = self._cache_key(query_text, turn)
        if cache_key in self._routing_cache:
            cached_turn, decision = self._routing_cache[cache_key]
            if turn - cached_turn <= self.CACHE_TTL_TURNS:
                return decision

        should = False
        query_lower = query_text.lower()

        # 1. Low retrieval confidence
        if max_sim < self.confidence_threshold:
            should = True

        # 2. Summary / aggregation requests need full context
        summary_kws = [
            'summary', 'summarize', 'list all', 'everything', 'all my',
            'overview', 'recap',
        ]
        if any(kw in query_lower for kw in summary_kws):
            should = True

        # 3. Late-conversation recall with weak similarity
        if turn > 8 and max_sim < (self.confidence_threshold + 0.10):
            recall_kws = [
                'earlier', 'before', 'first', 'originally', 'initial',
                'mentioned', 'started',
            ]
            if any(kw in query_lower for kw in recall_kws):
                should = True

        # Cache
        self._routing_cache[cache_key] = (turn, should)
        return should

    # ------------------------------------------------------------------
    # ML escalation (binary + legacy multi-class)
    # ------------------------------------------------------------------
    def _ml_escalate(
        self, query_text: str, turn: int, max_sim: float
    ) -> bool:
        """Route to binary or legacy model based on what was loaded."""
        if self._model_is_binary:
            return self._binary_predict(query_text, turn, max_sim)
        return self._legacy_predict(query_text, turn, max_sim)

    def _binary_predict(
        self, query_text: str, turn: int, max_sim: float
    ) -> bool:
        """Binary model: 1 = escalate, 0 = stay with P1."""
        features = {
            'turn_id': turn,
            'query_len': len(query_text),
            'max_similarity': max_sim,
            'num_memories': len(self._history),
        }

        if self.model_features:
            X = np.array([[
                features.get(name, 0) for name in self.model_features
            ]])
        else:
            X = np.array([[
                turn, len(query_text), max_sim, len(self._history)
            ]])

        if self.scaler:
            X = self.scaler.transform(X)

        return bool(self.model.predict(X)[0])

    def _legacy_predict(
        self, query_text: str, turn: int, max_sim: float
    ) -> bool:
        """
        Legacy multi-class model: predict policy, escalate if not P1.

        Backward-compatible with the old multi-class RandomForest model.
        """
        features = {
            'turn_id': turn,
            'query_len': len(query_text),
            'num_memories': len(self._history),
            'memory_age': float(len(self._history)) if self._history else 0.0,
        }

        if self.model_features:
            X = np.array([[
                features.get(name, 0) for name in self.model_features
            ]])
        else:
            X = np.array([[
                turn, len(query_text), 0, len(self._history)
            ]])

        if self.scaler:
            X = self.scaler.transform(X)

        pred = self.model.predict(X)[0]

        # Decode prediction
        if self.label_encoder is not None:
            try:
                label = self.label_encoder.inverse_transform([pred])[0]
                if ':' in str(label):
                    label = str(label).split(':')[0].strip()
            except Exception:
                label = 'P4'
        else:
            policies = ['P0', 'P1', 'P2', 'P3', 'P4']
            label = policies[pred] if pred < len(policies) else 'P4'

        # Escalate when model thinks anything other than P1 is better
        return label != 'P1'

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _ensure_p4(self):
        """Lazy-init P4 and replay conversation history."""
        if self._p4 is None:
            self._p4 = Policy4_Hybrid(
                buffer_size=5, summarize_threshold=6
            )
            for u, a in self._history:
                self._p4.add(u, a)
            self._p4_synced_to = len(self._history)
        elif self._p4_synced_to < len(self._history):
            for u, a in self._history[self._p4_synced_to:]:
                self._p4.add(u, a)
            self._p4_synced_to = len(self._history)

    def _cache_key(self, query_text: str, turn: int) -> str:
        """Lightweight cache key from query type + turn bucket."""
        query_lower = query_text.lower()
        if any(kw in query_lower for kw in [
            'summary', 'summarize', 'list all', 'overview', 'recap'
        ]):
            q_type = 'summary'
        elif any(kw in query_lower for kw in [
            'earlier', 'before', 'mentioned', 'first', 'originally'
        ]):
            q_type = 'recall'
        else:
            q_type = 'general'

        turn_bucket = (
            'early' if turn <= 3
            else 'mid' if turn <= 10
            else 'late'
        )
        return f"{turn_bucket}:{q_type}"

    def get_stats(self) -> Dict:
        """Selection statistics for benchmarks / analysis."""
        if not self.selection_history:
            return {}

        counts: Dict[str, int] = {}
        escalation_count = 0
        for entry in self.selection_history:
            p = entry['selected']
            counts[p] = counts.get(p, 0) + 1
            if entry.get('escalated'):
                escalation_count += 1

        return {
            'selections': counts,
            'total': len(self.selection_history),
            'escalation_rate': (
                escalation_count / len(self.selection_history)
            ),
            'avg_max_sim': float(np.mean([
                e.get('max_sim', 0) for e in self.selection_history
            ])),
        }

    def reset(self):
        """Reset all state for a fresh benchmark run."""
        self.turn_count = 0
        self.current_scenario = None
        self.selection_history = []
        self._history = []
        self._routing_cache = {}

        self._p1.reset()

        if self._p4 is not None:
            self._p4.reset()
        self._p4 = None
        self._p4_synced_to = 0


# ======================================================================
# Training: Binary escalation classifier
# ======================================================================

def train_p5_model(logs_path: str, output_path: str = "p5_model.pkl") -> Dict:
    """
    Train a binary escalation classifier for Policy 5.

    Labels:
      1 = P1 failed on this turn AND P4 did better  -> should escalate
      0 = P1 was sufficient (or P4 wasn't better)   -> stay with P1

    Uses a shallow DecisionTree (max_depth=4) for negligible inference
    latency and easy interpretability.
    """
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score

    print(f"Training P5 binary escalation model from {logs_path}...")
    df = pd.read_csv(logs_path)

    # ---- Isolate P1 and P4 results per (scenario, turn_id) ----
    p1_mask = df['policy'].str.contains('P1', case=False)
    p4_mask = df['policy'].str.contains('P4', case=False)

    p1_df = (
        df[p1_mask][['scenario', 'turn_id', 'accuracy']]
        .rename(columns={'accuracy': 'p1_accuracy'})
        .groupby(['scenario', 'turn_id']).mean().reset_index()
    )
    p4_df = (
        df[p4_mask][['scenario', 'turn_id', 'accuracy']]
        .rename(columns={'accuracy': 'p4_accuracy'})
        .groupby(['scenario', 'turn_id']).mean().reset_index()
    )

    merged = pd.merge(p1_df, p4_df, on=['scenario', 'turn_id'], how='inner')

    # Label: escalate when P1 failed AND P4 did better
    P1_FAIL_THRESHOLD = 0.5
    merged['should_escalate'] = (
        (merged['p1_accuracy'] < P1_FAIL_THRESHOLD)
        & (merged['p4_accuracy'] > merged['p1_accuracy'])
    ).astype(int)

    print(f"  Samples: {len(merged)} turns")
    print(f"  Escalation rate: {merged['should_escalate'].mean():.1%}")

    # ---- Features from P1 rows ----
    p1_features = (
        df[p1_mask][['scenario', 'turn_id', 'input_text',
                      'num_memories', 'memory_age']]
        .groupby(['scenario', 'turn_id']).first().reset_index()
    )
    p1_features['query_len'] = p1_features['input_text'].apply(len)

    merged = pd.merge(
        merged,
        p1_features[['scenario', 'turn_id', 'query_len',
                      'num_memories', 'memory_age']],
        on=['scenario', 'turn_id'], how='left'
    )

    feature_cols = ['turn_id', 'query_len', 'num_memories', 'memory_age']
    X = merged[feature_cols].fillna(0).values
    y = merged['should_escalate'].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Shallow decision tree — fast, interpretable
    model = DecisionTreeClassifier(max_depth=4, random_state=42)

    # Cross-validation
    if len(np.unique(y)) > 1:
        n_folds = min(5, len(merged))
        scores = cross_val_score(model, X_scaled, y, cv=n_folds)
        print(f"  CV Accuracy: {scores.mean():.2%} (+/- {scores.std()*2:.2%})")
    else:
        label = 'escalate' if y[0] else 'no-escalate'
        print(f"  Warning: single class ({label}), skipping CV")
        scores = np.array([1.0])

    # Final fit
    model.fit(X_scaled, y)

    # Save with binary flag
    with open(output_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'scaler': scaler,
            'features': feature_cols,
            'model_type': 'binary_escalation',
            'label_encoder': None,
        }, f)

    print(f"  Model saved to {output_path}")

    # Feature importance
    importance = dict(zip(feature_cols, model.feature_importances_))
    print(f"  Feature importance: {importance}")

    return {
        'model': model,
        'accuracy': scores.mean(),
        'escalation_rate': float(merged['should_escalate'].mean()),
    }


# ======================================================================
# Quick smoke test
# ======================================================================

if __name__ == "__main__":
    print("\n--- Testing Policy 5 (Confidence-Gated) ---\n")

    p5 = Policy5_Adaptive(mode='rule')

    turns = [
        "Hi, my budget is $2000 and I'm allergic to shrimp",
        "What hotels do you recommend?",
        "Let's book the ryokan for $450/night",
        "Can you summarize my trip plan?",
    ]

    for i, query in enumerate(turns, 1):
        p5.set_scenario('tripplanner')
        context = p5.retrieve(query)
        entry = p5.selection_history[-1]
        print(f"Turn {i}: {query[:50]}...")
        print(f"  -> Selected: {entry['selected']} "
              f"(max_sim={entry['max_sim']:.3f}, "
              f"escalated={entry['escalated']})")
        print()
        p5.add(query, "[simulated response]")

    print("Stats:", p5.get_stats())

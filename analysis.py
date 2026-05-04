"""
Data Science Analysis Pipeline for Memory Policy Benchmark
===========================================================
- Data cleaning & preprocessing
- Exploratory Data Analysis (EDA)
- Statistical hypothesis testing
- Feature engineering
- ML-based policy routing (P5)
- Visualization generation
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Statistics
from scipy import stats
from scipy.stats import ttest_ind, ttest_rel, mannwhitneyu, kruskal, f_oneway, t as t_dist

# ML
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_recall_fscore_support,
                            roc_auc_score, roc_curve)
from sklearn.decomposition import PCA

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class DataProcessor:
    """Data cleaning and preprocessing."""
    
    def __init__(self, inference_logs_path: str, results_path: str = None):
        self.inference_df = pd.read_csv(inference_logs_path)
        self.results_df = pd.read_csv(results_path) if results_path else None
        self.processed_df = None
        
    def clean_and_preprocess(self) -> pd.DataFrame:
        """Full preprocessing pipeline."""
        df = self.inference_df.copy()
        
        # 1. Convert timestamps
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        
        # 2. Convert booleans
        bool_cols = ['success', 'critical_failure']
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].astype(bool)
        
        # 3. Parse JSON columns
        json_cols = ['expected_facts', 'recalled_facts', 'missing_facts']
        for col in json_cols:
            if col in df.columns:
                df[f'{col}_list'] = df[col].apply(self._safe_json_parse)
                df[f'{col}_count'] = df[f'{col}_list'].apply(len)
        
        # 4. Compute derived features
        df = self._compute_derived_features(df)
        
        # 5. Encode categorical variables
        df['policy_id'] = LabelEncoder().fit_transform(df['policy'])
        df['scenario_id'] = LabelEncoder().fit_transform(df['scenario'])
        
        # 6. Create memory age categories
        df['memory_age_bucket'] = pd.cut(
            df['memory_age'], 
            bins=[-1, 0, 3, 7, 15, 100],
            labels=['none', 'immediate', 'short', 'medium', 'long']
        )
        
        self.processed_df = df
        return df
    
    def _safe_json_parse(self, x):
        """Safely parse JSON strings."""
        if pd.isna(x) or x == '':
            return []
        try:
            return json.loads(x)
        except:
            return []
    
    def _compute_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived features for analysis."""
        
        # Token efficiency: success per token
        df['token_efficiency'] = df.apply(
            lambda r: 1.0 / max(r['tokens_used'], 1) if r['success'] else 0, axis=1
        )
        
        # Time efficiency: success per millisecond  
        df['time_efficiency'] = df.apply(
            lambda r: 1000.0 / max(r['latency_ms'], 1) if r['success'] else 0, axis=1
        )
        
        # Cost efficiency: success per cost unit
        df['cost_efficiency'] = df.apply(
            lambda r: 1.0 / max(r['cost_estimate'], 1e-10) if r['success'] else 0, axis=1
        )
        
        # Memory utilization (how much context was retrieved)
        df['memory_utilization'] = df['retrieved_memories'].apply(
            lambda x: len(str(x)) if pd.notna(x) else 0
        )
        
        # Normalized memory utilization
        max_mem = df['memory_utilization'].max()
        df['memory_utilization_norm'] = df['memory_utilization'] / max(max_mem, 1)
        
        # Facts retention rate
        df['facts_retention'] = df.apply(
            lambda r: r['recalled_facts_count'] / max(r['expected_facts_count'], 1) 
            if 'recalled_facts_count' in r and 'expected_facts_count' in r else r['accuracy'],
            axis=1
        )
        
        # Critical test indicator
        df['is_critical_test'] = df['eval_question'].notna()
        
        # Latency category
        df['latency_category'] = pd.cut(
            df['latency_ms'],
            bins=[0, 3000, 6000, 10000, float('inf')],
            labels=['fast', 'medium', 'slow', 'very_slow']
        )
        
        # Conversation progress (turn position normalized)
        df['conv_progress'] = df.groupby(['policy', 'scenario', 'run_number'])['turn_id'].transform(
            lambda x: x / x.max()
        )
        
        # Input complexity (proxy: input length)
        df['input_complexity'] = df['input_text'].apply(len)
        
        # Output length
        df['output_length'] = df['output_text'].apply(len)
        
        return df
    
    def get_summary_stats(self) -> pd.DataFrame:
        """Generate summary statistics by policy."""
        if self.processed_df is None:
            self.clean_and_preprocess()
        
        summary = self.processed_df.groupby('policy').agg({
            'accuracy': ['mean', 'std', 'min', 'max'],
            'latency_ms': ['mean', 'std', 'min', 'max'],
            'success': ['sum', 'mean'],
            'critical_failure': ['sum', 'mean'],
            'tokens_used': ['mean', 'sum'],
            'cost_estimate': ['mean', 'sum'],
            'token_efficiency': 'mean',
            'time_efficiency': 'mean',
        }).round(4)
        
        return summary


class ExploratoryAnalysis:
    """Exploratory Data Analysis with visualizations."""
    
    def __init__(self, df: pd.DataFrame, output_dir: str = "analysis_outputs"):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def generate_all_plots(self):
        """Generate all EDA plots."""
        print("Generating EDA plots...")
        self.plot_accuracy_by_policy()
        self.plot_latency_distribution()
        self.plot_critical_pass_rate()
        self.plot_accuracy_over_turns()
        self.plot_cost_performance_tradeoff()
        self.plot_memory_category_impact()
        self.plot_correlation_heatmap()
        self.plot_scenario_comparison()
        self.plot_efficiency_metrics()
        print(f"Plots saved to {self.output_dir}")
        
    def plot_accuracy_by_policy(self):
        """Bar plot of accuracy by policy."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        policy_acc = self.df.groupby('policy')['accuracy'].agg(['mean', 'std']).reset_index()
        
        bars = ax.bar(policy_acc['policy'], policy_acc['mean'], 
                     yerr=policy_acc['std'], capsize=5, 
                     color=sns.color_palette("husl", len(policy_acc)))
        
        ax.set_xlabel('Policy', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Mean Accuracy by Memory Policy', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.1)
        ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Baseline (50%)')
        
        # Add value labels
        for bar, val in zip(bars, policy_acc['mean']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                   f'{val:.1%}', ha='center', va='bottom', fontsize=10)
        
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'accuracy_by_policy.png', dpi=150)
        plt.close()
        
    def plot_latency_distribution(self):
        """Box plot of latency distribution."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        sns.boxplot(data=self.df, x='policy', y='latency_ms', ax=ax)
        
        ax.set_xlabel('Policy', fontsize=12)
        ax.set_ylabel('Latency (ms)', fontsize=12)
        ax.set_title('Latency Distribution by Memory Policy', fontsize=14, fontweight='bold')
        
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'latency_distribution.png', dpi=150)
        plt.close()
        
    def plot_critical_pass_rate(self):
        """Critical test pass rate by policy."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        critical_df = self.df[self.df['is_critical_test']]
        
        if len(critical_df) == 0:
            print("No critical tests found")
            return
            
        pass_rate = critical_df.groupby('policy').apply(
            lambda x: (x['accuracy'] > 0).mean()
        ).reset_index(name='pass_rate')
        
        bars = ax.bar(pass_rate['policy'], pass_rate['pass_rate'],
                     color=sns.color_palette("husl", len(pass_rate)))
        
        ax.set_xlabel('Policy', fontsize=12)
        ax.set_ylabel('Critical Test Pass Rate', fontsize=12)
        ax.set_title('Critical Test Performance by Policy', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.1)
        
        for bar, val in zip(bars, pass_rate['pass_rate']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{val:.0%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'critical_pass_rate.png', dpi=150)
        plt.close()
        
    def plot_accuracy_over_turns(self):
        """Line plot of accuracy degradation over conversation turns."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for policy in self.df['policy'].unique():
            policy_df = self.df[self.df['policy'] == policy]
            turn_acc = policy_df.groupby('turn_id')['accuracy'].mean()
            ax.plot(turn_acc.index, turn_acc.values, marker='o', label=policy, linewidth=2)
        
        ax.set_xlabel('Turn ID', fontsize=12)
        ax.set_ylabel('Mean Accuracy', fontsize=12)
        ax.set_title('Accuracy Degradation Over Conversation Turns', fontsize=14, fontweight='bold')
        ax.legend(loc='lower left')
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'accuracy_over_turns.png', dpi=150)
        plt.close()
        
    def plot_cost_performance_tradeoff(self):
        """Scatter plot of cost vs performance."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        policy_stats = self.df.groupby('policy').agg({
            'accuracy': 'mean',
            'latency_ms': 'mean',
            'tokens_used': 'mean'
        }).reset_index()
        
        scatter = ax.scatter(policy_stats['latency_ms'], policy_stats['accuracy'],
                           s=policy_stats['tokens_used'] / 2, alpha=0.7,
                           c=range(len(policy_stats)), cmap="tab10")
        
        for i, row in policy_stats.iterrows():
            ax.annotate(row['policy'], (row['latency_ms'], row['accuracy']),
                       xytext=(5, 5), textcoords='offset points', fontsize=10)
        
        ax.set_xlabel('Mean Latency (ms)', fontsize=12)
        ax.set_ylabel('Mean Accuracy', fontsize=12)
        ax.set_title('Cost-Performance Tradeoff\n(bubble size = tokens used)', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'cost_performance_tradeoff.png', dpi=150)
        plt.close()
        
    def plot_memory_category_impact(self):
        """Impact of memory age on accuracy."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        mem_acc = self.df.groupby(['policy', 'memory_category'])['accuracy'].mean().unstack()
        mem_acc.plot(kind='bar', ax=ax, width=0.8)
        
        ax.set_xlabel('Policy', fontsize=12)
        ax.set_ylabel('Mean Accuracy', fontsize=12)
        ax.set_title('Accuracy by Memory Age Category', fontsize=14, fontweight='bold')
        ax.legend(title='Memory Age', loc='lower right')
        ax.set_ylim(0, 1.1)
        
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'memory_category_impact.png', dpi=150)
        plt.close()
        
    def plot_correlation_heatmap(self):
        """Correlation matrix of numeric features."""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        numeric_cols = ['accuracy', 'latency_ms', 'tokens_used', 'memory_age',
                       'num_memories', 'token_efficiency', 'time_efficiency',
                       'input_complexity', 'conv_progress']
        
        available_cols = [c for c in numeric_cols if c in self.df.columns]
        corr_matrix = self.df[available_cols].corr()
        
        sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
                   fmt='.2f', ax=ax, square=True)
        
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'correlation_heatmap.png', dpi=150)
        plt.close()
        
    def plot_scenario_comparison(self):
        """Compare policy performance across scenarios."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        scenarios = self.df['scenario'].unique()
        
        for idx, scenario in enumerate(scenarios):
            scenario_df = self.df[self.df['scenario'] == scenario]
            policy_acc = scenario_df.groupby('policy')['accuracy'].mean().sort_values(ascending=False)
            
            axes[idx].barh(policy_acc.index, policy_acc.values, color=sns.color_palette("husl", len(policy_acc)))
            axes[idx].set_xlabel('Accuracy')
            axes[idx].set_title(f'{scenario}', fontsize=12, fontweight='bold')
            axes[idx].set_xlim(0, 1)
            
            for i, v in enumerate(policy_acc.values):
                axes[idx].text(v + 0.02, i, f'{v:.1%}', va='center', fontsize=9)
        
        plt.suptitle('Policy Performance by Scenario', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'scenario_comparison.png', dpi=150)
        plt.close()
        
    def plot_efficiency_metrics(self):
        """Radar chart of efficiency metrics."""
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        metrics = ['accuracy', 'time_efficiency', 'token_efficiency', 'cost_efficiency']
        available_metrics = [m for m in metrics if m in self.df.columns]
        
        policy_metrics = self.df.groupby('policy')[available_metrics].mean()
        
        # Normalize to 0-1 range
        policy_metrics_norm = (policy_metrics - policy_metrics.min()) / (policy_metrics.max() - policy_metrics.min() + 1e-10)
        
        angles = np.linspace(0, 2 * np.pi, len(available_metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        colors = sns.color_palette("husl", len(policy_metrics_norm))
        
        for idx, (policy, values) in enumerate(policy_metrics_norm.iterrows()):
            vals = values.tolist()
            vals += vals[:1]
            ax.plot(angles, vals, 'o-', linewidth=2, label=policy, color=colors[idx])
            ax.fill(angles, vals, alpha=0.1, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(available_metrics, fontsize=11)
        ax.set_title('Policy Efficiency Radar', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'efficiency_radar.png', dpi=150)
        plt.close()


class StatisticalAnalysis:
    """Statistical hypothesis testing."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.results = {}
        
    def run_all_tests(self) -> Dict:
        """Run all statistical tests including effect sizes and CIs."""
        print("Running statistical analysis...")

        self.results['normality'] = self.test_normality()
        self.results['policy_comparison'] = self.compare_policies()
        self.results['pairwise_tests'] = self.pairwise_policy_tests()
        self.results['scenario_effects'] = self.test_scenario_effects()
        self.results['critical_test_analysis'] = self.analyze_critical_tests()

        # New: Effect sizes, CIs, and paired t-tests (Section 3.7 requirements)
        self.results['effect_sizes'] = self.compute_effect_sizes()
        self.results['confidence_intervals'] = self.compute_confidence_intervals()
        self.results['paired_ttests'] = self.paired_t_tests()

        return self.results
    
    def test_normality(self) -> Dict:
        """Test normality of accuracy distribution per policy."""
        results = {}
        for policy in self.df['policy'].unique():
            policy_acc = self.df[self.df['policy'] == policy]['accuracy']
            if len(policy_acc) >= 8:  # Minimum for Shapiro-Wilk
                stat, p = stats.shapiro(policy_acc)
                results[policy] = {
                    'statistic': stat,
                    'p_value': p,
                    'is_normal': p > 0.05
                }
        return results
    
    def compare_policies(self) -> Dict:
        """ANOVA or Kruskal-Wallis test across all policies."""
        groups = [group['accuracy'].values for name, group in self.df.groupby('policy')]
        
        # Check if parametric test is appropriate
        all_normal = all(
            stats.shapiro(g)[1] > 0.05 if len(g) >= 8 else True 
            for g in groups
        )
        
        if all_normal and len(groups) >= 2:
            stat, p = f_oneway(*groups)
            test_name = 'ANOVA'
        else:
            stat, p = kruskal(*groups)
            test_name = 'Kruskal-Wallis'
        
        return {
            'test': test_name,
            'statistic': stat,
            'p_value': p,
            'significant': p < 0.05
        }
    
    def pairwise_policy_tests(self) -> pd.DataFrame:
        """Pairwise t-tests between all policies."""
        policies = self.df['policy'].unique()
        results = []
        
        for i, p1 in enumerate(policies):
            for p2 in policies[i+1:]:
                g1 = self.df[self.df['policy'] == p1]['accuracy']
                g2 = self.df[self.df['policy'] == p2]['accuracy']
                
                # Use Mann-Whitney U for non-parametric comparison
                stat, p = mannwhitneyu(g1, g2, alternative='two-sided')
                
                results.append({
                    'policy_1': p1,
                    'policy_2': p2,
                    'mean_1': g1.mean(),
                    'mean_2': g2.mean(),
                    'statistic': stat,
                    'p_value': p,
                    'significant': p < 0.05,
                    'better': p1 if g1.mean() > g2.mean() else p2
                })
        
        return pd.DataFrame(results)
    
    def test_scenario_effects(self) -> Dict:
        """Test if scenario significantly affects performance."""
        results = {}
        
        for policy in self.df['policy'].unique():
            policy_df = self.df[self.df['policy'] == policy]
            groups = [g['accuracy'].values for _, g in policy_df.groupby('scenario')]
            
            if len(groups) >= 2 and all(len(g) >= 3 for g in groups):
                stat, p = kruskal(*groups)
                results[policy] = {
                    'statistic': stat,
                    'p_value': p,
                    'scenario_dependent': p < 0.05
                }
        
        return results
    
    def analyze_critical_tests(self) -> Dict:
        """Analyze critical test performance."""
        critical_df = self.df[self.df['is_critical_test']]
        
        if len(critical_df) == 0:
            return {'error': 'No critical tests found'}
        
        results = {}
        for policy in critical_df['policy'].unique():
            policy_critical = critical_df[critical_df['policy'] == policy]
            passed = (policy_critical['accuracy'] > 0).sum()
            total = len(policy_critical)
            
            # Binomial test against 50% baseline
            p_value = stats.binom_test(passed, total, 0.5, alternative='greater')
            
            results[policy] = {
                'passed': passed,
                'total': total,
                'pass_rate': passed / total,
                'p_value_vs_random': p_value,
                'better_than_random': p_value < 0.05
            }
        
        return results
    
    # ------------------------------------------------------------------
    # Effect sizes (Cohen's d) — Section 3.7
    # ------------------------------------------------------------------
    def compute_effect_sizes(self) -> pd.DataFrame:
        """
        Compute Cohen's d for every pairwise policy comparison on accuracy.

        Interpretation thresholds (Cohen 1988):
            |d| < 0.2  : negligible
            0.2 <= |d| < 0.5 : small
            0.5 <= |d| < 0.8 : medium
            |d| >= 0.8 : large
        """
        policies = sorted(self.df['policy'].unique())
        rows = []

        for i, p1 in enumerate(policies):
            for p2 in policies[i + 1:]:
                g1 = self.df[self.df['policy'] == p1]['accuracy'].values
                g2 = self.df[self.df['policy'] == p2]['accuracy'].values

                d = self._cohens_d(g1, g2)
                magnitude = self._effect_magnitude(abs(d))

                rows.append({
                    'policy_1': p1,
                    'policy_2': p2,
                    'mean_1': g1.mean(),
                    'mean_2': g2.mean(),
                    'cohens_d': d,
                    'abs_d': abs(d),
                    'magnitude': magnitude,
                    'favours': p1 if d > 0 else p2,
                })

        return pd.DataFrame(rows)

    @staticmethod
    def _cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
        """Compute Cohen's d (pooled standard deviation variant)."""
        n1, n2 = len(group1), len(group2)
        var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        if pooled_std == 0:
            return 0.0
        return (group1.mean() - group2.mean()) / pooled_std

    @staticmethod
    def _effect_magnitude(d: float) -> str:
        if d < 0.2:
            return 'negligible'
        elif d < 0.5:
            return 'small'
        elif d < 0.8:
            return 'medium'
        else:
            return 'large'

    # ------------------------------------------------------------------
    # Confidence intervals — Section 3.7
    # ------------------------------------------------------------------
    def compute_confidence_intervals(self, confidence: float = 0.95) -> pd.DataFrame:
        """
        Compute confidence intervals for mean accuracy per policy.

        Uses the t-distribution for small samples (appropriate when
        population variance is unknown).
        """
        policies = sorted(self.df['policy'].unique())
        rows = []

        for policy in policies:
            acc = self.df[self.df['policy'] == policy]['accuracy'].values
            n = len(acc)
            mean = acc.mean()
            std = acc.std(ddof=1)
            se = std / np.sqrt(n)

            # t-critical value for two-tailed CI
            alpha = 1 - confidence
            t_crit = t_dist.ppf(1 - alpha / 2, df=n - 1)
            margin = t_crit * se

            rows.append({
                'policy': policy,
                'n': n,
                'mean': mean,
                'std': std,
                'se': se,
                'ci_lower': mean - margin,
                'ci_upper': mean + margin,
                'ci_width': 2 * margin,
                'confidence_level': confidence,
            })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Paired t-tests — Section 3.7
    # ------------------------------------------------------------------
    def paired_t_tests(self) -> pd.DataFrame:
        """
        Run paired t-tests between policies using per-scenario-turn accuracy
        as matched pairs.

        This is more powerful than independent t-tests because it controls for
        turn difficulty: the same (scenario, turn_id) is compared across policies.

        Falls back to independent t-test if pairing is not possible.
        """
        policies = sorted(self.df['policy'].unique())
        rows = []

        for i, p1 in enumerate(policies):
            for p2 in policies[i + 1:]:
                df1 = self.df[self.df['policy'] == p1][['scenario', 'turn_id', 'accuracy']]
                df2 = self.df[self.df['policy'] == p2][['scenario', 'turn_id', 'accuracy']]

                # Merge on (scenario, turn_id) to create matched pairs
                merged = pd.merge(
                    df1, df2,
                    on=['scenario', 'turn_id'],
                    suffixes=('_1', '_2'),
                    how='inner'
                )

                # If multiple runs exist, average across runs first
                paired = merged.groupby(['scenario', 'turn_id']).agg({
                    'accuracy_1': 'mean',
                    'accuracy_2': 'mean',
                }).reset_index()

                n_pairs = len(paired)
                if n_pairs < 3:
                    # Too few pairs for a meaningful test
                    continue

                a1 = paired['accuracy_1'].values
                a2 = paired['accuracy_2'].values
                diff = a1 - a2

                # Paired t-test
                t_stat, p_value = ttest_rel(a1, a2)

                # Effect size for paired: d = mean_diff / std_diff
                mean_diff = diff.mean()
                std_diff = diff.std(ddof=1)
                d_paired = mean_diff / std_diff if std_diff > 0 else 0.0

                # 95% CI for the mean difference
                se_diff = std_diff / np.sqrt(n_pairs)
                t_crit = t_dist.ppf(0.975, df=n_pairs - 1)
                ci_lower = mean_diff - t_crit * se_diff
                ci_upper = mean_diff + t_crit * se_diff

                rows.append({
                    'policy_1': p1,
                    'policy_2': p2,
                    'n_pairs': n_pairs,
                    'mean_diff': mean_diff,
                    'std_diff': std_diff,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'significant': p_value < 0.05,
                    'cohens_d_paired': d_paired,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'favours': p1 if mean_diff > 0 else p2,
                })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------
    def generate_report(self) -> str:
        """Generate text report of statistical findings."""
        if not self.results:
            self.run_all_tests()

        report = []
        report.append("=" * 60)
        report.append("STATISTICAL ANALYSIS REPORT")
        report.append("=" * 60)

        # 1. Policy comparison
        comp = self.results['policy_comparison']
        report.append(f"\n1. OVERALL POLICY COMPARISON ({comp['test']})")
        report.append(f"   Statistic: {comp['statistic']:.4f}")
        report.append(f"   P-value: {comp['p_value']:.4f}")
        report.append(f"   Result: {'Significant difference' if comp['significant'] else 'No significant difference'} between policies")

        # 2. Pairwise comparisons (Mann-Whitney U)
        report.append("\n2. PAIRWISE COMPARISONS (Mann-Whitney U)")
        pairwise = self.results['pairwise_tests']
        sig_pairs = pairwise[pairwise['significant']]

        if len(sig_pairs) > 0:
            for _, row in sig_pairs.iterrows():
                report.append(f"   {row['policy_1']} vs {row['policy_2']}: p={row['p_value']:.4f} -> {row['better']} is better")
        else:
            report.append("   No significant pairwise differences found")

        # 3. Critical tests
        report.append("\n3. CRITICAL TEST PERFORMANCE")
        for policy, stats_dict in self.results['critical_test_analysis'].items():
            if isinstance(stats_dict, dict) and 'pass_rate' in stats_dict:
                report.append(f"   {policy}: {stats_dict['pass_rate']:.0%} pass rate "
                              f"({'better' if stats_dict['better_than_random'] else 'not better'} than random)")

        # 4. Effect sizes (Cohen's d)
        report.append("\n4. EFFECT SIZES (Cohen's d)")
        if 'effect_sizes' in self.results and len(self.results['effect_sizes']) > 0:
            es_df = self.results['effect_sizes']
            for _, row in es_df.iterrows():
                report.append(
                    f"   {row['policy_1']} vs {row['policy_2']}: "
                    f"d={row['cohens_d']:.3f} ({row['magnitude']}) "
                    f"-> favours {row['favours']}"
                )
        else:
            report.append("   No effect size data available")

        # 5. Confidence intervals
        report.append("\n5. CONFIDENCE INTERVALS (95%)")
        if 'confidence_intervals' in self.results and len(self.results['confidence_intervals']) > 0:
            ci_df = self.results['confidence_intervals']
            for _, row in ci_df.iterrows():
                report.append(
                    f"   {row['policy']}: M={row['mean']:.3f} "
                    f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}] "
                    f"(n={row['n']}, SD={row['std']:.3f})"
                )
        else:
            report.append("   No confidence interval data available")

        # 6. Paired t-tests
        report.append("\n6. PAIRED T-TESTS (matched by scenario+turn)")
        if 'paired_ttests' in self.results and len(self.results['paired_ttests']) > 0:
            pt_df = self.results['paired_ttests']
            sig_pt = pt_df[pt_df['significant']]
            if len(sig_pt) > 0:
                for _, row in sig_pt.iterrows():
                    report.append(
                        f"   {row['policy_1']} vs {row['policy_2']}: "
                        f"t({row['n_pairs']-1})={row['t_statistic']:.3f}, "
                        f"p={row['p_value']:.4f}, d={row['cohens_d_paired']:.3f} "
                        f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}] "
                        f"-> favours {row['favours']}"
                    )
            else:
                report.append("   No significant paired differences found")
        else:
            report.append("   No paired t-test data available")

        report.append("\n" + "=" * 60)

        return "\n".join(report)


class PolicyRouter:
    """ML-based policy routing for hybrid P5."""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_cols = None
        
    def prepare_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for ML model."""
        
        # Features that influence policy success
        self.feature_cols = [
            'turn_id', 'input_complexity', 'conv_progress',
            'memory_age', 'num_memories', 'scenario_id'
        ]
        
        # Filter to available columns
        self.feature_cols = [c for c in self.feature_cols if c in self.df.columns]
        
        # Create target: best policy for each scenario/turn combination
        best_policy = self.df.loc[
            self.df.groupby(['scenario', 'turn_id'])['accuracy'].idxmax()
        ]['policy']
        
        # Prepare features
        X = self.df[self.feature_cols].fillna(0).values
        y = self.label_encoder.fit_transform(self.df['policy'])
        
        return X, y
    
    def train_router(self, model_type: str = 'random_forest') -> Dict:
        """Train policy routing model."""
        X, y = self.prepare_features()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Model selection
        models = {
            'logistic': LogisticRegression(max_iter=1000, random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boost': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'knn': KNeighborsClassifier(n_neighbors=5)
        }
        
        self.model = models.get(model_type, models['random_forest'])
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        results = {
            'model_type': model_type,
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(
                y_test, y_pred, 
                target_names=self.label_encoder.classes_,
                output_dict=True
            ),
            'feature_importance': self._get_feature_importance()
        }
        
        return results
    
    def _get_feature_importance(self) -> Dict:
        """Get feature importance from model."""
        if hasattr(self.model, 'feature_importances_'):
            importance = dict(zip(self.feature_cols, self.model.feature_importances_))
        elif hasattr(self.model, 'coef_'):
            importance = dict(zip(self.feature_cols, np.abs(self.model.coef_).mean(axis=0)))
        else:
            importance = {}
        
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    
    def predict_best_policy(self, turn_features: Dict) -> str:
        """Predict best policy for given turn features."""
        if self.model is None:
            raise ValueError("Model not trained. Call train_router() first.")
        
        X = np.array([[turn_features.get(c, 0) for c in self.feature_cols]])
        X_scaled = self.scaler.transform(X)
        
        pred = self.model.predict(X_scaled)[0]
        return self.label_encoder.inverse_transform([pred])[0]
    
    def compare_models(self) -> pd.DataFrame:
        """Compare different ML models."""
        X, y = self.prepare_features()
        
        X_scaled = self.scaler.fit_transform(X)
        
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5)
        }
        
        results = []
        for name, model in models.items():
            scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
            results.append({
                'model': name,
                'mean_accuracy': scores.mean(),
                'std_accuracy': scores.std(),
                'min_accuracy': scores.min(),
                'max_accuracy': scores.max()
            })
        
        return pd.DataFrame(results).sort_values('mean_accuracy', ascending=False)


class HybridPolicyP5:
    """
    Policy 5: ML-Powered Hybrid Policy
    Combines insights from P0-P4 with predictive routing.
    """
    
    def __init__(self, router: PolicyRouter, df: pd.DataFrame):
        self.router = router
        self.df = df
        self.policy_stats = self._compute_policy_stats()
        
    def _compute_policy_stats(self) -> Dict:
        """Compute per-policy statistics for decision making."""
        stats = {}
        for policy in self.df['policy'].unique():
            policy_df = self.df[self.df['policy'] == policy]
            stats[policy] = {
                'mean_accuracy': policy_df['accuracy'].mean(),
                'mean_latency': policy_df['latency_ms'].mean(),
                'mean_cost': policy_df['cost_estimate'].mean(),
                'critical_pass_rate': (
                    policy_df[policy_df['is_critical_test']]['accuracy'] > 0
                ).mean() if policy_df['is_critical_test'].any() else 0,
                'best_scenarios': policy_df.groupby('scenario')['accuracy'].mean().idxmax(),
                'best_turn_range': self._get_best_turn_range(policy_df)
            }
        return stats
    
    def _get_best_turn_range(self, policy_df: pd.DataFrame) -> str:
        """Determine turn range where policy performs best."""
        turn_acc = policy_df.groupby('turn_id')['accuracy'].mean()
        if turn_acc.empty:
            return "unknown"
        
        best_turn = turn_acc.idxmax()
        if best_turn <= 4:
            return "early"
        elif best_turn <= 8:
            return "middle"
        else:
            return "late"
    
    def select_policy(self, turn_features: Dict, 
                     optimization: str = 'accuracy') -> Tuple[str, Dict]:
        """
        Select best policy based on context and optimization goal.
        
        Args:
            turn_features: Features of current turn
            optimization: 'accuracy', 'speed', 'cost', or 'balanced'
        
        Returns:
            (selected_policy, reasoning)
        """
        # Layer 1: ML prediction
        if self.router.model is not None:
            ml_prediction = self.router.predict_best_policy(turn_features)
        else:
            ml_prediction = None
        
        # Layer 2: Rule-based routing
        turn_id = turn_features.get('turn_id', 1)
        conv_progress = turn_features.get('conv_progress', 0)
        
        rule_suggestion = None
        if turn_id <= 3:
            rule_suggestion = 'P2: BufferedWindow'  # Recent context sufficient
        elif turn_id > 10:
            rule_suggestion = 'P4: Hybrid'  # Need long-term memory
        
        # Layer 3: Cost-aware optimization
        if optimization == 'speed':
            best = min(self.policy_stats.items(), 
                      key=lambda x: x[1]['mean_latency'])[0]
        elif optimization == 'cost':
            best = min(self.policy_stats.items(),
                      key=lambda x: x[1]['mean_cost'])[0]
        elif optimization == 'accuracy':
            best = max(self.policy_stats.items(),
                      key=lambda x: x[1]['mean_accuracy'])[0]
        else:  # balanced
            # Optimize: accuracy / (latency * cost)
            best = max(self.policy_stats.items(),
                      key=lambda x: x[1]['mean_accuracy'] / 
                          (x[1]['mean_latency'] * max(x[1]['mean_cost'], 1e-10)))[0]
        
        # Final decision
        if ml_prediction and rule_suggestion:
            # If both agree, high confidence
            if ml_prediction == rule_suggestion:
                selected = ml_prediction
                confidence = 'high'
            else:
                # Prefer rule-based for edge cases
                selected = rule_suggestion if turn_id > 8 else ml_prediction
                confidence = 'medium'
        elif ml_prediction:
            selected = ml_prediction
            confidence = 'medium'
        elif rule_suggestion:
            selected = rule_suggestion
            confidence = 'low'
        else:
            selected = best
            confidence = 'low'
        
        reasoning = {
            'ml_prediction': ml_prediction,
            'rule_suggestion': rule_suggestion,
            'cost_optimal': best,
            'final_selection': selected,
            'confidence': confidence,
            'optimization_target': optimization
        }
        
        return selected, reasoning


def run_full_analysis(inference_logs_path: str, 
                     results_path: str = None,
                     output_dir: str = "analysis_outputs") -> Dict:
    """Run complete data science pipeline."""
    
    print("=" * 60)
    print("MEMORY POLICY BENCHMARK - DATA SCIENCE ANALYSIS")
    print("=" * 60)
    
    # 1. Data Processing
    print("\n[1/5] Processing data...")
    processor = DataProcessor(inference_logs_path, results_path)
    df = processor.clean_and_preprocess()
    print(f"      Loaded {len(df)} records")
    
    # 2. EDA
    print("\n[2/5] Generating visualizations...")
    eda = ExploratoryAnalysis(df, output_dir)
    eda.generate_all_plots()
    
    # 3. Statistical Analysis
    print("\n[3/5] Running statistical tests...")
    stats_analyzer = StatisticalAnalysis(df)
    stats_results = stats_analyzer.run_all_tests()
    stats_report = stats_analyzer.generate_report()
    print(stats_report)
    
    # 4. ML Policy Router
    print("\n[4/5] Training policy router...")
    router = PolicyRouter(df)
    model_comparison = router.compare_models()
    print("\n      Model Comparison:")
    print(model_comparison.to_string(index=False))
    
    router_results = router.train_router('random_forest')
    print(f"\n      Best Router Accuracy: {router_results['accuracy']:.2%}")
    print(f"      Top Features: {list(router_results['feature_importance'].keys())[:3]}")
    
    # 5. Hybrid Policy P5
    print("\n[5/5] Initializing Hybrid Policy P5...")
    p5 = HybridPolicyP5(router, df)
    
    # Test P5 on sample scenarios
    test_cases = [
        {'turn_id': 2, 'conv_progress': 0.2, 'input_complexity': 50},
        {'turn_id': 8, 'conv_progress': 0.6, 'input_complexity': 100},
        {'turn_id': 12, 'conv_progress': 0.9, 'input_complexity': 80},
    ]
    
    print("\n      P5 Routing Examples:")
    for tc in test_cases:
        policy, reasoning = p5.select_policy(tc, optimization='balanced')
        print(f"      Turn {tc['turn_id']}: → {policy} ({reasoning['confidence']} confidence)")
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save processed data
    df.to_csv(output_path / 'processed_data.csv', index=False)
    
    # Save statistics report
    with open(output_path / 'statistics_report.txt', 'w') as f:
        f.write(stats_report)
    
    # Save model comparison
    model_comparison.to_csv(output_path / 'model_comparison.csv', index=False)
    
    # Save summary
    summary = processor.get_summary_stats()
    summary.to_csv(output_path / 'policy_summary.csv')
    
    print("\n" + "=" * 60)
    print(f"Analysis complete! Results saved to: {output_dir}/")
    print("=" * 60)
    
    return {
        'processed_df': df,
        'statistics': stats_results,
        'model_comparison': model_comparison,
        'router': router,
        'hybrid_policy': p5
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        logs_path = sys.argv[1]
    else:
        logs_path = "experiment_logs/*/inference_logs.csv"
    
    results_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Find most recent log file
    from glob import glob
    log_files = glob(logs_path)
    
    if log_files:
        latest_log = max(log_files)
        print(f"Using log file: {latest_log}")
        run_full_analysis(latest_log, results_path)
    else:
        print("No log files found. Run benchmark first:")
        print("  python main.py all --runs 1")
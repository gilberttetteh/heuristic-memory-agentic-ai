"""
Generates figures to be used for Chapter 4(Results).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Optional
import json

# Publication settings
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

# Colour palette
POLICY_COLORS = {
    'P0: Stateless': '#e74c3c',
    'P1: NaiveVector': '#3498db', 
    'P2: BufferedWindow': '#2ecc71',
    'P3: Summarization': '#9b59b6',
    'P4: Hybrid': '#f39c12',
    'P2v: Window=3': '#1abc9c',
    'P2v: Window=5': '#16a085',
    'P2v: Window=12': '#27ae60',
}


class ThesisVisualizer:
    """Generates figures from experiment logs."""
    
    def __init__(self, df: pd.DataFrame, output_dir: str = "thesis_figures"):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def generate_all_figures(self):
        print("Generating figures...")
        
        # Main results
        self.fig_main_results()
        self.fig_accuracy_comparison()
        self.fig_latency_comparison()
        self.fig_critical_tests()
        
        # Detailed analysis
        self.fig_accuracy_degradation()
        self.fig_scenario_heatmap()
        self.fig_cost_accuracy_frontier()
        
        # Ablation study (if variants present)
        if any('P2v' in p for p in self.df['policy'].unique()):
            self.fig_window_size_ablation()
        
        # Statistical
        self.fig_confidence_intervals()
        self.fig_effect_sizes()
        
        print(f"Figures saved to: {self.output_dir}/")
        
    def fig_main_results(self):
        """Figure 1: Main results summary (accuracy + latency side by side)."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        policies = self.df['policy'].unique()
        colors = [POLICY_COLORS.get(p, '#95a5a6') for p in policies]
        
        # Accuracy
        acc_stats = self.df.groupby('policy')['accuracy'].agg(['mean', 'std'])
        ax1 = axes[0]
        bars1 = ax1.bar(range(len(policies)), acc_stats['mean'], 
                       yerr=acc_stats['std'], capsize=4,
                       color=colors, edgecolor='black', linewidth=0.5)
        ax1.set_xticks(range(len(policies)))
        ax1.set_xticklabels([p.split(':')[0] for p in policies], rotation=0)
        ax1.set_ylabel('Accuracy')
        ax1.set_title('(a) Mean Accuracy by Policy')
        ax1.set_ylim(0, 1.05)
        ax1.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Baseline')
        
        # Add value labels
        for bar, val in zip(bars1, acc_stats['mean']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f'{val:.1%}', ha='center', fontsize=9)
        
        # Latency
        lat_stats = self.df.groupby('policy')['latency_ms'].agg(['mean', 'std'])
        ax2 = axes[1]
        bars2 = ax2.bar(range(len(policies)), lat_stats['mean'] / 1000,
                       yerr=lat_stats['std'] / 1000, capsize=4,
                       color=colors, edgecolor='black', linewidth=0.5)
        ax2.set_xticks(range(len(policies)))
        ax2.set_xticklabels([p.split(':')[0] for p in policies], rotation=0)
        ax2.set_ylabel('Latency (seconds)')
        ax2.set_title('(b) Mean Latency by Policy')
        
        for bar, val in zip(bars2, lat_stats['mean']):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val/1000:.1f}s', ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig1_main_results.pdf')
        plt.savefig(self.output_dir / 'fig1_main_results.png')
        plt.close()
        
    def fig_accuracy_comparison(self):
        """Figure 2: Detailed accuracy comparison with box plots."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        policies = sorted(self.df['policy'].unique())
        colors = [POLICY_COLORS.get(p, '#95a5a6') for p in policies]
        
        bp = ax.boxplot([self.df[self.df['policy'] == p]['accuracy'] for p in policies],
                       labels=[p.split(':')[0] for p in policies],
                       patch_artist=True)
        
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy Distribution by Memory Policy')
        ax.set_ylim(-0.05, 1.1)
        
        # Add mean markers
        means = [self.df[self.df['policy'] == p]['accuracy'].mean() for p in policies]
        ax.scatter(range(1, len(policies) + 1), means, color='red', 
                  marker='D', s=50, zorder=5, label='Mean')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig2_accuracy_boxplot.pdf')
        plt.savefig(self.output_dir / 'fig2_accuracy_boxplot.png')
        plt.close()
        
    def fig_latency_comparison(self):
        """Figure 3: Latency distribution with violin plots."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        policies = sorted(self.df['policy'].unique())
        
        parts = ax.violinplot([self.df[self.df['policy'] == p]['latency_ms'] / 1000 
                              for p in policies],
                             positions=range(len(policies)),
                             showmeans=True, showmedians=True)
        
        # Color the violins
        colors = [POLICY_COLORS.get(p, '#95a5a6') for p in policies]
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels([p.split(':')[0] for p in policies])
        ax.set_ylabel('Latency (seconds)')
        ax.set_title('Latency Distribution by Memory Policy')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig3_latency_violin.pdf')
        plt.savefig(self.output_dir / 'fig3_latency_violin.png')
        plt.close()
        
    def fig_critical_tests(self):
        """Figure 4: Critical test pass rates."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Filter to critical tests
        critical_df = self.df[self.df['eval_question'].notna()]
        
        if len(critical_df) == 0:
            print("No critical tests found, skipping figure.")
            return
        
        pass_rates = critical_df.groupby('policy').apply(
            lambda x: (x['accuracy'] > 0).mean()
        ).sort_values(ascending=True)
        
        colors = [POLICY_COLORS.get(p, '#95a5a6') for p in pass_rates.index]
        
        bars = ax.barh(range(len(pass_rates)), pass_rates.values, color=colors,
                      edgecolor='black', linewidth=0.5)
        
        ax.set_yticks(range(len(pass_rates)))
        ax.set_yticklabels([p.split(':')[0] + ': ' + p.split(':')[1].strip() 
                          for p in pass_rates.index])
        ax.set_xlabel('Critical Test Pass Rate')
        ax.set_title('Safety-Critical Test Performance')
        ax.set_xlim(0, 1.1)
        ax.axvline(0.5, color='red', linestyle='--', alpha=0.5)
        
        for bar, val in zip(bars, pass_rates.values):
            ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                   f'{val:.0%}', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig4_critical_tests.pdf')
        plt.savefig(self.output_dir / 'fig4_critical_tests.png')
        plt.close()
        
    def fig_accuracy_degradation(self):
        """Figure 5: Accuracy over conversation turns."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for policy in sorted(self.df['policy'].unique()):
            policy_df = self.df[self.df['policy'] == policy]
            turn_acc = policy_df.groupby('turn_id')['accuracy'].agg(['mean', 'std'])
            
            color = POLICY_COLORS.get(policy, '#95a5a6')
            label = policy.split(':')[0] + ': ' + policy.split(':')[1].strip()
            
            ax.plot(turn_acc.index, turn_acc['mean'], 
                   marker='o', label=label, color=color, linewidth=2)
            ax.fill_between(turn_acc.index, 
                           turn_acc['mean'] - turn_acc['std'],
                           turn_acc['mean'] + turn_acc['std'],
                           alpha=0.2, color=color)
        
        ax.set_xlabel('Conversation Turn')
        ax.set_ylabel('Accuracy')
        ax.set_title('Memory Retention: Accuracy Degradation Over Turns')
        ax.set_ylim(0, 1.1)
        ax.legend(loc='lower left', ncol=2)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig5_accuracy_degradation.pdf')
        plt.savefig(self.output_dir / 'fig5_accuracy_degradation.png')
        plt.close()
        
    def fig_scenario_heatmap(self):
        """Figure 6: Policy × Scenario performance heatmap."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        pivot = self.df.pivot_table(
            values='accuracy', 
            index='policy', 
            columns='scenario',
            aggfunc='mean'
        )
        
        # Rename for clarity
        pivot.index = [p.split(':')[0] + ': ' + p.split(':')[1].strip() for p in pivot.index]
        
        sns.heatmap(pivot, annot=True, fmt='.1%', cmap='RdYlGn',
                   center=0.5, ax=ax, cbar_kws={'label': 'Accuracy'},
                   linewidths=0.5)
        
        ax.set_title('Policy Performance Across Scenarios')
        ax.set_xlabel('Scenario')
        ax.set_ylabel('Policy')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig6_scenario_heatmap.pdf')
        plt.savefig(self.output_dir / 'fig6_scenario_heatmap.png')
        plt.close()
        
    def fig_cost_accuracy_frontier(self):
        """Figure 7: Pareto frontier of cost vs accuracy."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        policy_stats = self.df.groupby('policy').agg({
            'accuracy': 'mean',
            'latency_ms': 'mean',
            'tokens_used': 'mean'
        }).reset_index()
        
        colors = [POLICY_COLORS.get(p, '#95a5a6') for p in policy_stats['policy']]
        
        # Bubble chart: x=latency, y=accuracy, size=tokens
        scatter = ax.scatter(
            policy_stats['latency_ms'] / 1000,
            policy_stats['accuracy'],
            s=policy_stats['tokens_used'] / 2,
            c=colors,
            alpha=0.7,
            edgecolors='black',
            linewidth=1
        )
        
        # Labels
        for _, row in policy_stats.iterrows():
            label = row['policy'].split(':')[0]
            ax.annotate(label, 
                       (row['latency_ms']/1000, row['accuracy']),
                       xytext=(8, 8), textcoords='offset points',
                       fontsize=10, fontweight='bold')
        
        # Pareto frontier
        sorted_stats = policy_stats.sort_values('latency_ms')
        pareto_x, pareto_y = [], []
        max_acc = 0
        for _, row in sorted_stats.iterrows():
            if row['accuracy'] > max_acc:
                pareto_x.append(row['latency_ms'] / 1000)
                pareto_y.append(row['accuracy'])
                max_acc = row['accuracy']
        
        if len(pareto_x) > 1:
            ax.plot(pareto_x, pareto_y, 'r--', linewidth=2, label='Pareto Frontier')
        
        ax.set_xlabel('Mean Latency (seconds)')
        ax.set_ylabel('Mean Accuracy')
        ax.set_title('Cost-Performance Tradeoff\n(bubble size ∝ tokens used)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig7_pareto_frontier.pdf')
        plt.savefig(self.output_dir / 'fig7_pareto_frontier.png')
        plt.close()
        
    def fig_window_size_ablation(self):
        """Figure 8: Window size ablation study."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Filter to P2 variants
        p2_policies = [p for p in self.df['policy'].unique() if 'P2' in p]
        p2_df = self.df[self.df['policy'].isin(p2_policies)]
        
        if len(p2_df) == 0:
            print("No P2 variants found, skipping ablation figure.")
            return
        
        # Extract window sizes
        def get_window_size(policy):
            if 'Window=' in policy:
                return int(policy.split('=')[1])
            elif 'BufferedWindow' in policy:
                return 8  # Default
            return 0
        
        p2_df = p2_df.copy()
        p2_df['window_size'] = p2_df['policy'].apply(get_window_size)
        
        # Accuracy by window size
        ax1 = axes[0]
        window_acc = p2_df.groupby('window_size')['accuracy'].agg(['mean', 'std'])
        ax1.errorbar(window_acc.index, window_acc['mean'], yerr=window_acc['std'],
                    marker='o', capsize=5, linewidth=2, markersize=8)
        ax1.set_xlabel('Window Size')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('(a) Accuracy vs Window Size')
        ax1.grid(True, alpha=0.3)
        
        # Accuracy by turn for different window sizes
        ax2 = axes[1]
        for ws in sorted(p2_df['window_size'].unique()):
            ws_df = p2_df[p2_df['window_size'] == ws]
            turn_acc = ws_df.groupby('turn_id')['accuracy'].mean()
            ax2.plot(turn_acc.index, turn_acc.values, 
                    marker='o', label=f'Window={ws}', linewidth=2)
        
        ax2.set_xlabel('Conversation Turn')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('(b) Memory Decay by Window Size')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig8_window_ablation.pdf')
        plt.savefig(self.output_dir / 'fig8_window_ablation.png')
        plt.close()
        
    def fig_confidence_intervals(self):
        """Figure 9: 95% confidence intervals for accuracy."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        policies = sorted(self.df['policy'].unique())
        
        means = []
        ci_low = []
        ci_high = []
        
        for policy in policies:
            acc = self.df[self.df['policy'] == policy]['accuracy']
            mean = acc.mean()
            std = acc.std()
            n = len(acc)
            
            # 95% CI
            se = std / np.sqrt(n)
            ci = 1.96 * se
            
            means.append(mean)
            ci_low.append(mean - ci)
            ci_high.append(mean + ci)
        
        colors = [POLICY_COLORS.get(p, '#95a5a6') for p in policies]
        
        y_pos = range(len(policies))
        ax.scatter(means, y_pos, s=100, c=colors, zorder=5, edgecolors='black')
        
        for i, (low, high) in enumerate(zip(ci_low, ci_high)):
            ax.plot([low, high], [i, i], color=colors[i], linewidth=3, alpha=0.7)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([p.split(':')[0] + ': ' + p.split(':')[1].strip() 
                          for p in policies])
        ax.set_xlabel('Accuracy (95% Confidence Interval)')
        ax.set_title('Policy Accuracy with 95% Confidence Intervals')
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color='red', linestyle='--', alpha=0.5, label='Baseline')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig9_confidence_intervals.pdf')
        plt.savefig(self.output_dir / 'fig9_confidence_intervals.png')
        plt.close()
        
    def fig_effect_sizes(self):
        """Figure 10: Cohen's d effect sizes between policies."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        policies = sorted(self.df['policy'].unique())
        n = len(policies)
        
        effect_matrix = np.zeros((n, n))
        
        for i, p1 in enumerate(policies):
            for j, p2 in enumerate(policies):
                if i != j:
                    g1 = self.df[self.df['policy'] == p1]['accuracy']
                    g2 = self.df[self.df['policy'] == p2]['accuracy']
                    
                    # Cohen's d
                    pooled_std = np.sqrt((g1.std()**2 + g2.std()**2) / 2)
                    d = (g1.mean() - g2.mean()) / pooled_std if pooled_std > 0 else 0
                    effect_matrix[i, j] = d
        
        labels = [p.split(':')[0] for p in policies]
        
        sns.heatmap(effect_matrix, annot=True, fmt='.2f', 
                   xticklabels=labels, yticklabels=labels,
                   cmap='RdBu_r', center=0, ax=ax,
                   cbar_kws={'label': "Cohen's d"})
        
        ax.set_title("Effect Sizes (Cohen's d) Between Policies\n(Row - Column)")
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig10_effect_sizes.pdf')
        plt.savefig(self.output_dir / 'fig10_effect_sizes.png')
        plt.close()


def generate_thesis_figures(inference_logs_path: str, output_dir: str = "thesis_figures"):
    """Generate all thesis figures from inference logs."""
    
    print("Loading data...")
    df = pd.read_csv(inference_logs_path)
    
    print(f"Loaded {len(df)} records")
    print(f"Policies: {df['policy'].unique()}")
    print(f"Scenarios: {df['scenario'].unique()}")
    
    visualizer = ThesisVisualizer(df, output_dir)
    visualizer.generate_all_figures()
    
    print("\nFigure manifest:")
    for f in sorted(Path(output_dir).glob('*.png')):
        print(f"  - {f.name}")


if __name__ == "__main__":
    import sys
    from glob import glob
    
    if len(sys.argv) > 1:
        logs_path = sys.argv[1]
    else:
        # Find most recent log file
        log_files = glob("experiment_logs/*/inference_logs.csv")
        if log_files:
            logs_path = max(log_files)
        else:
            print("Usage: python thesis_figures.py <inference_logs.csv>")
            sys.exit(1)
    
    print(f"Using: {logs_path}")
    generate_thesis_figures(logs_path)
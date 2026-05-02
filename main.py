import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import json
import os
from datetime import datetime

from src.utils.data_loader import SocialNetworkDataGenerator, DataPreprocessor
from src.utils.trainer import (
    NormalizationComparator, 
    TemporalNormalizationComparator,
    HypergraphTrainer,
    HypergraphVsGCNComparator,
    DualMetricEarlyStopping
)
from src.models.hypergraph_layers import TemporalHypergraphBuilder, SparseUserGenerator
from src.models.hypergraph_model import (
    TemporalHypergraphNet, 
    ContributionHeatmapGenerator,
    compute_hit_rate_at_k
)
from src.models.causal_gcn import (
    CausalGCNBehaviorPredictor,
    CausalGraphConstructor,
    InstrumentalVariableSelector,
    BackdoorAdjustment,
    ProxyConfounderGenerator,
    SensitivityAnalyzer
)
from src.models.meta_learning import (
    MAML,
    PrototypicalNetwork,
    MetaTaskDataset,
    ColdStartScenarioGenerator,
    MetaLearningTrainer,
    SocialNeighborAugmenter
)


def parse_args():
    parser = argparse.ArgumentParser(
        description='GCN-based Social Network User Behavior Prediction'
    )
    
    parser.add_argument(
        '--num_users',
        type=int,
        default=500,
        help='Number of users in the social network (default: 500)'
    )
    parser.add_argument(
        '--num_items',
        type=int,
        default=100,
        help='Number of items for users to click (default: 100)'
    )
    parser.add_argument(
        '--avg_degree',
        type=int,
        default=5,
        help='Average degree of the social graph (default: 5)'
    )
    parser.add_argument(
        '--num_time_steps',
        type=int,
        default=10,
        help='Number of time steps for click sequences (default: 10)'
    )
    parser.add_argument(
        '--use_temporal',
        action='store_true',
        default=False,
        help='Use temporal aggregation to leverage multi-step interaction information (default: False)'
    )
    parser.add_argument(
        '--time_steps_to_use',
        type=int,
        default=5,
        help='Number of time steps to use for temporal aggregation (default: 5)'
    )
    parser.add_argument(
        '--aggregator_type',
        type=str,
        default='gru',
        choices=['gru', 'lstm', 'attention', 'mean'],
        help='Type of temporal aggregator (default: gru)'
    )
    parser.add_argument(
        '--temporal_hidden_dim',
        type=int,
        default=64,
        help='Hidden dimension for temporal aggregator (default: 64)'
    )
    parser.add_argument(
        '--num_rnn_layers',
        type=int,
        default=1,
        help='Number of RNN layers for temporal aggregator (default: 1)'
    )
    parser.add_argument(
        '--use_hypergraph',
        action='store_true',
        default=False,
        help='Use temporal hypergraph network instead of GCN (default: False)'
    )
    parser.add_argument(
        '--sparsity_level',
        type=float,
        default=0.8,
        help='Sparsity level for sparse user scenario (0.0-1.0, default: 0.8)'
    )
    parser.add_argument(
        '--k_for_hitrate',
        type=int,
        default=10,
        help='K value for HitRate@K metric (default: 10)'
    )
    parser.add_argument(
        '--generate_heatmaps',
        action='store_true',
        default=False,
        help='Generate contribution heatmaps for interpretability (default: False)'
    )
    parser.add_argument(
        '--num_heatmap_users',
        type=int,
        default=5,
        help='Number of users to generate heatmaps for (default: 5)'
    )
    parser.add_argument(
        '--run_gcn_comparison',
        action='store_true',
        default=False,
        help='Also run GCN for comparison with hypergraph (default: False)'
    )
    parser.add_argument(
        '--use_dual_early_stopping',
        action='store_true',
        default=True,
        help='Use dual metric early stopping (both val_acc and val_loss) (default: True)'
    )
    parser.add_argument(
        '--no_dual_early_stopping',
        action='store_true',
        default=False,
        help='Disable dual metric early stopping (use single metric only) (default: False)'
    )
    parser.add_argument(
        '--early_stopping_mode',
        type=str,
        default='max',
        choices=['max', 'min'],
        help='Early stopping mode for single metric: max (higher is better) or min (lower is better) (default: max)'
    )
    parser.add_argument(
        '--min_delta_acc',
        type=float,
        default=0.0,
        help='Minimum delta for accuracy improvement in dual early stopping (default: 0.0)'
    )
    parser.add_argument(
        '--min_delta_loss',
        type=float,
        default=0.0,
        help='Minimum delta for loss improvement in dual early stopping (default: 0.0)'
    )
    parser.add_argument(
        '--use_dynamic_loss_weights',
        action='store_true',
        default=True,
        help='Use dynamic loss weights based on user activity (default: True)'
    )
    parser.add_argument(
        '--no_dynamic_loss_weights',
        action='store_true',
        default=False,
        help='Disable dynamic loss weights (use uniform weights) (default: False)'
    )
    parser.add_argument(
        '--loss_weight_factor',
        type=float,
        default=2.0,
        help='Weight factor for sparse users in dynamic loss weighting (default: 2.0)'
    )
    parser.add_argument(
        '--weight_smoothing',
        type=float,
        default=1.0,
        help='Smoothing factor for loss weight calculation (default: 1.0)'
    )
    parser.add_argument(
        '--no_collect_message_stats',
        action='store_true',
        default=False,
        help='Disable message passing stats collection (default: False)'
    )
    parser.add_argument(
        '--hidden_dims',
        type=int,
        nargs='+',
        default=[128, 64],
        help='Hidden dimensions of GCN layers (default: 128 64)'
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.5,
        help='Dropout rate (default: 0.5)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=0.01,
        help='Learning rate (default: 0.01)'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=5e-4,
        help='Weight decay (default: 5e-4)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs (default: 100)'
    )
    parser.add_argument(
        '--normalizations',
        type=str,
        nargs='+',
        default=['symmetric', 'row', 'column', 'mean', 'sum'],
        help='Normalization methods to compare (default: symmetric row column mean sum)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--no_cuda',
        action='store_true',
        default=False,
        help='Disable CUDA training'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./results',
        help='Output directory for results (default: ./results)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        default=True,
        help='Print verbose output'
    )
    
    parser.add_argument(
        '--use_causal_gcn',
        action='store_true',
        default=False,
        help='Use Causal GCN with instrumental variable method for debiasing (default: False)'
    )
    parser.add_argument(
        '--causal_threshold',
        type=float,
        default=0.1,
        help='Threshold for causal effect scoring (default: 0.1)'
    )
    parser.add_argument(
        '--no_backdoor_adjustment',
        action='store_true',
        default=False,
        help='Disable backdoor adjustment in causal GCN (default: False)'
    )
    parser.add_argument(
        '--use_meta_learning',
        action='store_true',
        default=False,
        help='Use MAML-style meta-learning for cold-start users (default: False)'
    )
    parser.add_argument(
        '--inner_lr',
        type=float,
        default=0.01,
        help='Inner loop learning rate for MAML (default: 0.01)'
    )
    parser.add_argument(
        '--meta_lr',
        type=float,
        default=0.001,
        help='Outer loop meta learning rate (default: 0.001)'
    )
    parser.add_argument(
        '--meta_epochs',
        type=int,
        default=50,
        help='Number of meta-training epochs (default: 50)'
    )
    parser.add_argument(
        '--num_inner_steps',
        type=int,
        default=1,
        help='Number of inner loop update steps (default: 1)'
    )
    parser.add_argument(
        '--num_support_shots',
        type=int,
        default=1,
        help='Number of support shots for few-shot learning (default: 1)'
    )
    parser.add_argument(
        '--num_query_shots',
        type=int,
        default=5,
        help='Number of query shots for evaluation (default: 5)'
    )
    parser.add_argument(
        '--num_cold_start_users',
        type=int,
        default=50,
        help='Number of cold-start users to evaluate (default: 50)'
    )
    parser.add_argument(
        '--min_clicks_cold_start',
        type=int,
        default=3,
        help='Minimum clicks for cold-start user identification (default: 3)'
    )
    parser.add_argument(
        '--long_tail_ratio',
        type=float,
        default=0.2,
        help='Ratio of long-tail items (default: 0.2)'
    )
    parser.add_argument(
        '--first_order_maml',
        action='store_true',
        default=False,
        help='Use first-order approximation for MAML (default: False)'
    )
    parser.add_argument(
        '--run_causal_gcn_comparison',
        action='store_true',
        default=False,
        help='Compare Causal GCN with baseline models (default: False)'
    )
    parser.add_argument(
        '--run_meta_learning_comparison',
        action='store_true',
        default=False,
        help='Compare meta-learning with standard training (default: False)'
    )
    
    parser.add_argument(
        '--use_social_neighbor_augmentation',
        action='store_true',
        default=True,
        help='Use social neighbor click behavior as additional support set (default: True)'
    )
    parser.add_argument(
        '--no_social_neighbor_augmentation',
        action='store_true',
        default=False,
        help='Disable social neighbor augmentation (default: False)'
    )
    parser.add_argument(
        '--max_neighbor_contributions',
        type=int,
        default=5,
        help='Maximum number of neighbors to contribute to support set (default: 5)'
    )
    parser.add_argument(
        '--neighbor_weight',
        type=float,
        default=0.5,
        help='Weight for neighbor contributions in support set (default: 0.5)'
    )
    
    parser.add_argument(
        '--run_iv_tests',
        action='store_true',
        default=False,
        help='Run instrumental variable F-statistic and overidentification tests (default: False)'
    )
    parser.add_argument(
        '--f_threshold',
        type=float,
        default=10.0,
        help='F-statistic threshold for weak instrument detection (default: 10.0)'
    )
    parser.add_argument(
        '--filter_weak_instruments',
        action='store_true',
        default=False,
        help='Filter out weak instruments based on F-statistic (default: False)'
    )
    parser.add_argument(
        '--num_instruments_for_test',
        type=int,
        default=3,
        help='Number of instruments to use for overidentification test (default: 3)'
    )
    parser.add_argument(
        '--per_user_iv_test',
        action='store_true',
        default=True,
        help='Run instrumental variable tests per user (default: True)'
    )
    
    parser.add_argument(
        '--run_sensitivity_analysis',
        action='store_true',
        default=False,
        help='Run sensitivity analysis with proxy confounders (default: False)'
    )
    parser.add_argument(
        '--num_time_periods',
        type=int,
        default=10,
        help='Number of time periods for time proxy confounder (default: 10)'
    )
    parser.add_argument(
        '--num_device_types',
        type=int,
        default=5,
        help='Number of device types for device proxy confounder (default: 5)'
    )
    parser.add_argument(
        '--num_location_types',
        type=int,
        default=10,
        help='Number of location types for location proxy confounder (default: 10)'
    )
    parser.add_argument(
        '--proxy_embedding_dim',
        type=int,
        default=32,
        help='Embedding dimension for proxy confounders (default: 32)'
    )
    parser.add_argument(
        '--num_sensitivity_runs',
        type=int,
        default=5,
        help='Number of runs for sensitivity analysis (default: 5)'
    )
    parser.add_argument(
        '--confounder_strengths',
        type=float,
        nargs='+',
        default=[0.0, 0.1, 0.2, 0.3, 0.5],
        help='Confounder strengths to test in sensitivity analysis (default: 0.0 0.1 0.2 0.3 0.5)'
    )
    
    return parser.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def save_results(results: Dict, output_dir: str, timestamp: str):
    os.makedirs(output_dir, exist_ok=True)
    
    summary_file = os.path.join(output_dir, f'results_summary_{timestamp}.json')
    
    serializable_results = {}
    for norm, result in results.items():
        serializable_results[norm] = {
            'summary': {k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v 
                       for k, v in result['summary'].items()},
            'history': {
                key: [float(x) if isinstance(x, (int, float, np.integer, np.floating)) else x 
                      for x in val] if isinstance(val, list) else val
                for key, val in result['history'].items()
            }
        }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    return summary_file


def plot_comparison(results: Dict, output_dir: str, timestamp: str):
    os.makedirs(output_dir, exist_ok=True)
    
    normalizations = list(results.keys())
    
    test_accs = [results[norm]['summary']['test_acc'] for norm in normalizations]
    test_f1s = [results[norm]['summary']['test_f1'] for norm in normalizations]
    avg_epoch_times = [results[norm]['summary']['avg_epoch_time'] for norm in normalizations]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    ax1 = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(normalizations)))
    bars1 = ax1.bar(normalizations, test_accs, color=colors, alpha=0.7)
    ax1.set_xlabel('Normalization Methods', fontsize=12)
    ax1.set_ylabel('Test Accuracy', fontsize=12)
    ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylim([0, 1.0])
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    
    for bar, acc in zip(bars1, test_accs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax2 = axes[1]
    bars2 = ax2.bar(normalizations, test_f1s, color=colors, alpha=0.7)
    ax2.set_xlabel('Normalization Methods', fontsize=12)
    ax2.set_ylabel('Test F1 Score', fontsize=12)
    ax2.set_title('Test F1 Score Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 1.0])
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    for bar, f1 in zip(bars2, test_f1s):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax3 = axes[2]
    bars3 = ax3.bar(normalizations, avg_epoch_times, color=colors, alpha=0.7)
    ax3.set_xlabel('Normalization Methods', fontsize=12)
    ax3.set_ylabel('Average Epoch Time (seconds)', fontsize=12)
    ax3.set_title('Training Efficiency Comparison', fontsize=14, fontweight='bold')
    plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
    
    for bar, time_val in zip(bars3, avg_epoch_times):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{time_val:.3f}s', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    comparison_plot_path = os.path.join(output_dir, f'comparison_{timestamp}.png')
    plt.savefig(comparison_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    
    ax_acc = axes2[0, 0]
    ax_loss = axes2[0, 1]
    ax_f1 = axes2[1, 0]
    ax_time = axes2[1, 1]
    
    for i, norm in enumerate(normalizations):
        history = results[norm]['history']
        epochs = range(1, len(history['train_acc']) + 1)
        
        ax_acc.plot(epochs, history['val_acc'], label=f'{norm} (val)', 
                   color=colors[i], linestyle='-', linewidth=2)
        ax_acc.plot(epochs, history['train_acc'], color=colors[i], 
                   linestyle='--', linewidth=1, alpha=0.5)
        
        ax_loss.plot(epochs, history['val_loss'], label=f'{norm} (val)',
                    color=colors[i], linestyle='-', linewidth=2)
        ax_loss.plot(epochs, history['train_loss'], color=colors[i],
                    linestyle='--', linewidth=1, alpha=0.5)
        
        ax_f1.plot(epochs, history['val_f1'], label=f'{norm} (val)',
                  color=colors[i], linestyle='-', linewidth=2)
        ax_f1.plot(epochs, history['train_f1'], color=colors[i],
                  linestyle='--', linewidth=1, alpha=0.5)
    
    ax_acc.set_xlabel('Epoch', fontsize=11)
    ax_acc.set_ylabel('Accuracy', fontsize=11)
    ax_acc.set_title('Accuracy Curves', fontsize=13, fontweight='bold')
    ax_acc.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax_acc.grid(True, alpha=0.3)
    
    ax_loss.set_xlabel('Epoch', fontsize=11)
    ax_loss.set_ylabel('Loss', fontsize=11)
    ax_loss.set_title('Loss Curves', fontsize=13, fontweight='bold')
    ax_loss.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax_loss.grid(True, alpha=0.3)
    
    ax_f1.set_xlabel('Epoch', fontsize=11)
    ax_f1.set_ylabel('F1 Score', fontsize=11)
    ax_f1.set_title('F1 Score Curves', fontsize=13, fontweight='bold')
    ax_f1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax_f1.grid(True, alpha=0.3)
    
    ax_time.axis('off')
    ax_time.text(0.1, 0.9, 'Training Curves Legend:', fontsize=12, fontweight='bold')
    ax_time.text(0.1, 0.8, 'Solid line: Validation', fontsize=11)
    ax_time.text(0.1, 0.7, 'Dashed line: Training', fontsize=11)
    
    plt.tight_layout()
    curves_plot_path = os.path.join(output_dir, f'training_curves_{timestamp}.png')
    plt.savefig(curves_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return comparison_plot_path, curves_plot_path


def print_comparison_summary(results: Dict):
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    normalizations = list(results.keys())
    
    print(f"\n{'Normalization':<12} {'Test Acc':<10} {'Test F1':<10} {'Val Acc':<10} {'Time/Epoch':<12} {'Epochs':<8}")
    print("-"*70)
    
    for norm in normalizations:
        summary = results[norm]['summary']
        print(f"{norm:<12} {summary['test_acc']:<10.4f} {summary['test_f1']:<10.4f} "
              f"{summary['best_val_acc']:<10.4f} {summary['avg_epoch_time']:<12.3f}s "
              f"{summary['total_epochs']:<8}")
    
    message_stats = {}
    for norm in normalizations:
        history = results[norm]['history']
        msg_stats = history.get('message_stats', [])
        if msg_stats and len(msg_stats) > 0:
            last_stats = msg_stats[-1]
            if norm in last_stats:
                message_stats[norm] = last_stats[norm]
    
    if message_stats:
        print("\n" + "="*70)
        print("MESSAGE PASSING STATISTICS (per normalization)")
        print("="*70)
        
        print(f"\n{'Normalization':<12} {'Norm Mean':<12} {'Norm Std':<12} {'Msg Mean':<12} {'Msg Std':<12} {'Avg Degree':<12}")
        print("-"*80)
        
        for norm, stats in message_stats.items():
            print(f"{norm:<12} {stats.get('norm_mean', 0):<12.4f} {stats.get('norm_std', 0):<12.4f} "
                  f"{stats.get('message_mean', 0):<12.4f} {stats.get('message_std', 0):<12.4f} "
                  f"{stats.get('avg_degree', 0):<12.2f}")
    
    best_acc_norm = max(normalizations, key=lambda n: results[n]['summary']['test_acc'])
    best_f1_norm = max(normalizations, key=lambda n: results[n]['summary']['test_f1'])
    fastest_norm = min(normalizations, key=lambda n: results[n]['summary']['avg_epoch_time'])
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    print(f"Best for Accuracy:  {best_acc_norm} ({results[best_acc_norm]['summary']['test_acc']:.4f})")
    print(f"Best for F1 Score:  {best_f1_norm} ({results[best_f1_norm]['summary']['test_f1']:.4f})")
    print(f"Fastest Training:   {fastest_norm} ({results[fastest_norm]['summary']['avg_epoch_time']:.3f}s/epoch)")


def print_hypergraph_summary(results: Dict, k: int = 10):
    print("\n" + "="*70)
    print("HYPERGRAPH NETWORK RESULTS")
    print("="*70)
    
    if 'hypergraph' in results:
        hg_summary = results['hypergraph']['summary']
        print(f"\n{'Metric':<30} {'Value':<20}")
        print("-"*50)
        print(f"{'Test Accuracy':<30} {hg_summary.get('test_acc', 0.0):<20.4f}")
        print(f"{'Test F1 Score':<30} {hg_summary.get('test_f1', 0.0):<20.4f}")
        print(f"{'HitRate@{k}':<30} {hg_summary.get('test_hit_rate@10', 0.0):<20.4f}")
        print(f"{'Sparse HitRate@{k}':<30} {hg_summary.get('sparse_test_hit_rate@10', 0.0):<20.4f}")
        print(f"{'Dense HitRate@{k}':<30} {hg_summary.get('dense_test_hit_rate@10', 0.0):<20.4f}")
        print(f"{'Average Epoch Time':<30} {hg_summary.get('avg_epoch_time', 0.0):<20.3f}s")
        print(f"{'Total Epochs':<30} {hg_summary.get('total_epochs', 0):<20}")
    
    if 'gcn' in results:
        gcn_summary = results['gcn']['summary']
        print(f"\n{'='*70}")
        print(f"GCN BASELINE COMPARISON")
        print(f"{'='*70}")
        print(f"\n{'Metric':<30} {'Hypergraph':<20} {'GCN':<20}")
        print("-"*70)
        
        hg_test = hg_summary.get('test_acc', 0.0) if 'hypergraph' in results else 0.0
        gcn_test = gcn_summary.get('test_acc', 0.0)
        print(f"{'Test Accuracy':<30} {hg_test:<20.4f} {gcn_test:<20.4f}")
        
        hg_hr = hg_summary.get('test_hit_rate@10', 0.0) if 'hypergraph' in results else 0.0
        gcn_hr = gcn_summary.get('best_val_acc', 0.0)
        print(f"{'HitRate@{k}':<30} {hg_hr:<20.4f} {gcn_hr:<20.4f}")
        
        if 'hypergraph' in results:
            hg_sparse = hg_summary.get('sparse_test_hit_rate@10', 0.0)
            print(f"{'Sparse HR@{k}':<30} {hg_sparse:<20.4f} {'N/A':<20}")
        
        hg_time = hg_summary.get('avg_epoch_time', 0.0) if 'hypergraph' in results else 0.0
        gcn_time = gcn_summary.get('avg_epoch_time', 0.0)
        print(f"{'Avg Epoch Time':<30} {hg_time:<20.3f}s {gcn_time:<20.3f}s")


def save_hypergraph_results(results: Dict, output_dir: str, timestamp: str):
    os.makedirs(output_dir, exist_ok=True)
    
    summary_file = os.path.join(output_dir, f'hypergraph_results_{timestamp}.json')
    
    serializable_results = {}
    for model_type, result in results.items():
        serializable_results[model_type] = {
            'summary': {
                k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v 
                for k, v in result['summary'].items()
            },
            'history': {
                key: [float(x) if isinstance(x, (int, float, np.integer, np.floating)) else x 
                      for x in val] if isinstance(val, list) else val
                for key, val in result['history'].items()
            } if 'history' in result else {}
        }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    return summary_file


def plot_hypergraph_comparison(results: Dict, output_dir: str, timestamp: str, k: int = 10):
    os.makedirs(output_dir, exist_ok=True)
    
    model_types = list(results.keys())
    
    if len(model_types) == 0:
        return None, None
    
    test_accs = [results[mt]['summary'].get('test_acc', 0.0) for mt in model_types]
    test_hrs = [results[mt]['summary'].get('test_hit_rate@10', 
               results[mt]['summary'].get('best_val_acc', 0.0)) for mt in model_types]
    avg_times = [results[mt]['summary'].get('avg_epoch_time', 0.0) for mt in model_types]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    ax1 = axes[0]
    colors = plt.cm.Set2(np.linspace(0, 1, len(model_types)))
    bars1 = ax1.bar(model_types, test_accs, color=colors, alpha=0.7)
    ax1.set_xlabel('Model Type', fontsize=12)
    ax1.set_ylabel('Test Accuracy', fontsize=12)
    ax1.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylim([0, 1.0])
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    
    for bar, acc in zip(bars1, test_accs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax2 = axes[1]
    bars2 = ax2.bar(model_types, test_hrs, color=colors, alpha=0.7)
    ax2.set_xlabel('Model Type', fontsize=12)
    ax2.set_ylabel(f'HitRate@{k}', fontsize=12)
    ax2.set_title(f'HitRate@{k} Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, 1.0])
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    for bar, hr in zip(bars2, test_hrs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{hr:.4f}', ha='center', va='bottom', fontsize=10)
    
    ax3 = axes[2]
    bars3 = ax3.bar(model_types, avg_times, color=colors, alpha=0.7)
    ax3.set_xlabel('Model Type', fontsize=12)
    ax3.set_ylabel('Average Epoch Time (seconds)', fontsize=12)
    ax3.set_title('Training Efficiency Comparison', fontsize=14, fontweight='bold')
    plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')
    
    for bar, time_val in zip(bars3, avg_times):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{time_val:.3f}s', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    comparison_plot_path = os.path.join(output_dir, f'hypergraph_comparison_{timestamp}.png')
    plt.savefig(comparison_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    if 'hypergraph' in results:
        hg_history = results['hypergraph']['history']
        if 'hit_rate@10' in hg_history and len(hg_history['hit_rate@10']) > 0:
            fig2, ax = plt.subplots(figsize=(10, 6))
            
            epochs = range(1, len(hg_history['hit_rate@10']) + 1)
            
            ax.plot(epochs, hg_history['hit_rate@10'], 
                   label='Overall HitRate@10', color='blue', linewidth=2, marker='o')
            
            if 'sparse_hit_rate@10' in hg_history and len(hg_history['sparse_hit_rate@10']) > 0:
                ax.plot(epochs, hg_history['sparse_hit_rate@10'],
                       label='Sparse Users HitRate@10', color='red', linewidth=2, marker='s')
            
            if 'dense_hit_rate@10' in hg_history and len(hg_history['dense_hit_rate@10']) > 0:
                ax.plot(epochs, hg_history['dense_hit_rate@10'],
                       label='Dense Users HitRate@10', color='green', linewidth=2, marker='^')
            
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(f'HitRate@{k}', fontsize=12)
            ax.set_title(f'Hypergraph Network HitRate@{k} Training Curves', fontsize=14, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1.0])
            
            plt.tight_layout()
            curves_plot_path = os.path.join(output_dir, f'hypergraph_hitrate_curves_{timestamp}.png')
            plt.savefig(curves_plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return comparison_plot_path, curves_plot_path
    
    return comparison_plot_path, None


def run_hypergraph_experiment(args, device, timestamp):
    print("\n" + "="*70)
    print("TEMPORAL HYPERGRAPH NETWORK EXPERIMENT")
    print("="*70)
    
    use_dual_early_stopping = args.use_dual_early_stopping and not args.no_dual_early_stopping
    use_dynamic_loss_weights = args.use_dynamic_loss_weights and not args.no_dynamic_loss_weights
    
    print(f"\nConfiguration:")
    print(f"  Device:         {device}")
    print(f"  Num Users:      {args.num_users}")
    print(f"  Num Items:      {args.num_items}")
    print(f"  Time Steps:     {args.num_time_steps}")
    print(f"  Random Seed:    {args.seed}")
    print(f"  Sparsity Level: {args.sparsity_level}")
    print(f"  K for HitRate:  {args.k_for_hitrate}")
    print(f"  Generate Heatmaps: {args.generate_heatmaps}")
    print(f"  Run GCN Comparison: {args.run_gcn_comparison}")
    print(f"  Use Dual Early Stopping: {use_dual_early_stopping}")
    print(f"  Use Dynamic Loss Weights: {use_dynamic_loss_weights}")
    
    print(f"\n{'='*70}")
    print(f"UNIFIED DATA GENERATION (Seed: {args.seed})")
    print(f"{'='*70}")
    
    print("\nGenerating social network data...")
    generator = SocialNetworkDataGenerator(
        num_users=args.num_users,
        num_items=args.num_items,
        avg_degree=args.avg_degree,
        num_time_steps=args.num_time_steps,
        random_seed=args.seed
    )
    dataset = generator.generate_dataset()
    
    print(f"  - Generated graph with {dataset['num_users']} users")
    print(f"  - Total click sequences: {len(dataset['click_sequences'])}")
    
    print("\nGenerating sparse/dense user split...")
    sparse_gen = SparseUserGenerator(
        num_users=args.num_users,
        num_items=args.num_items,
        sparsity_level=args.sparsity_level,
        num_time_steps=args.num_time_steps,
        random_seed=args.seed
    )
    sparse_user_indices, sparse_info = sparse_gen.generate_sparse_users()
    
    print(f"  - Sparse users: {sparse_info['num_sparse_users']} ({args.sparsity_level*100:.0f}%)")
    print(f"  - Dense users:  {sparse_info['num_dense_users']}")
    
    print("\nGenerating unified train/val/test split...")
    train_indices, val_indices, test_indices = DataPreprocessor.split_users(
        args.num_users, 
        random_state=args.seed
    )
    train_mask, val_mask, test_mask = DataPreprocessor.create_masks(
        args.num_users, train_indices, val_indices, test_indices
    )
    
    print(f"  - Train users: {train_mask.sum().item()}")
    print(f"  - Val users:   {val_mask.sum().item()}")
    print(f"  - Test users:  {test_mask.sum().item()}")
    
    sparse_user_mask = sparse_gen.create_sparse_user_masks(args.num_users, sparse_user_indices)
    dense_user_mask = ~sparse_user_mask
    
    print(f"\nBuilding temporal hypergraph...")
    hg_builder = TemporalHypergraphBuilder(
        num_users=args.num_users,
        num_items=args.num_items,
        num_time_steps=args.num_time_steps,
        user_feature_dim=5
    )
    
    window_size = round(min(5, args.num_time_steps))
    hypergraph_data = hg_builder.build_temporal_hyperedges(
        click_sequences=dataset['click_sequences'],
        window_size=window_size,
        include_user_self=True
    )
    
    print(f"  - Total hyperedges: {len(hypergraph_data['hyperedges'])}")
    print(f"  - Cross-time hyperedges: {len(hypergraph_data['cross_time_hyperedges'])}")
    print(f"  - Average hyperedge size: {hypergraph_data['hyperedge_sizes'].float().mean().item():.2f}")
    
    target_time_step = round(args.num_time_steps - 2)
    user_features = torch.FloatTensor(dataset['user_features'])
    click_history = torch.FloatTensor(dataset['click_sequences'][target_time_step])
    labels = torch.LongTensor(dataset['next_clicks'][target_time_step])
    
    hypergraph_config = {
        'user_features': user_features,
        'click_history': click_history,
        'hyperedges': hypergraph_data['hyperedges'],
        'hyperedge_sizes': hypergraph_data['hyperedge_sizes'],
        'labels': labels,
        'train_mask': train_mask,
        'val_mask': val_mask,
        'test_mask': test_mask,
        'user_node_offset': hypergraph_data['user_node_offset'],
        'item_node_offset': hypergraph_data['item_node_offset'],
        'sparse_user_mask': sparse_user_mask,
        'dense_user_mask': dense_user_mask,
        'user_feature_dim': 5,
        'item_feature_dim': 64,
        'hidden_dims': args.hidden_dims + [64] if len(args.hidden_dims) < 3 else args.hidden_dims,
        'num_attention_heads': 4,
        'hypergraph_attention_dim': 64,
        'dropout': args.dropout,
        'use_co_attention': True,
        'click_sequences': dataset['click_sequences'],
        'use_dual_early_stopping': use_dual_early_stopping,
        'min_delta_acc': args.min_delta_acc,
        'min_delta_loss': args.min_delta_loss,
        'acc_mode': args.early_stopping_mode,
        'use_dynamic_loss_weights': use_dynamic_loss_weights,
        'loss_weight_factor': args.loss_weight_factor,
        'weight_smoothing': args.weight_smoothing
    }
    
    if args.run_gcn_comparison:
        time_step = 0
        gcn_data = DataPreprocessor.prepare_graph_data(dataset, time_step)
        hypergraph_config.update({
            'run_gcn_comparison': True,
            'gcn_x': gcn_data.x,
            'gcn_edge_index': gcn_data.edge_index,
            'gcn_in_channels': gcn_data.x.shape[1],
            'gcn_hidden_dims': args.hidden_dims,
            'gcn_normalization': 'symmetric'
        })
    
    print(f"\nTraining Temporal Hypergraph Network...")
    comparator = HypergraphVsGCNComparator(
        num_users=args.num_users,
        num_items=args.num_items,
        k_for_hit_rate=args.k_for_hitrate
    )
    
    results = comparator.run_comparison(
        hypergraph_config=hypergraph_config,
        gcn_config=hypergraph_config if args.run_gcn_comparison else None,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=device,
        verbose=args.verbose
    )
    
    print_hypergraph_summary(results, args.k_for_hitrate)
    
    print("\nSaving hypergraph results...")
    summary_file = save_hypergraph_results(results, args.output_dir, timestamp)
    print(f"  - Saved results to: {summary_file}")
    
    print("\nGenerating hypergraph comparison plots...")
    comparison_plot, curves_plot = plot_hypergraph_comparison(
        results, args.output_dir, timestamp, args.k_for_hitrate
    )
    if comparison_plot:
        print(f"  - Comparison plot: {comparison_plot}")
    if curves_plot:
        print(f"  - HitRate curves: {curves_plot}")
    
    if args.generate_heatmaps and 'hypergraph' in results:
        print("\nGenerating contribution heatmaps...")
        
        heatmap_gen = ContributionHeatmapGenerator(
            num_users=args.num_users,
            num_items=args.num_items
        )
        
        attention_history = results['hypergraph'].get('attention_history', [])
        
        if attention_history and len(attention_history) > 0:
            last_attention = attention_history[-1]
            
            if 'co_attention' in last_attention:
                co_attn = last_attention['co_attention']
                user_item_attn = co_attn.get('user_item_attention')
                
                if user_item_attn is not None:
                    num_users_to_plot = min(args.num_heatmap_users, args.num_users)
                    sample_users = np.random.choice(args.num_users, num_users_to_plot, replace=False)
                    
                    for user_id in sample_users:
                        fig, _ = heatmap_gen.generate_user_item_heatmap(
                            attention_weights=user_item_attn,
                            user_id=user_id,
                            top_k_items=20,
                            title=f'User {user_id} - Item Contribution Heatmap'
                        )
                        
                        heatmap_path = os.path.join(
                            args.output_dir, 
                            f'heatmap_user_{user_id}_{timestamp}.png'
                        )
                        heatmap_gen.save_heatmap(fig, heatmap_path)
                        print(f"  - Saved heatmap for user {user_id}: {heatmap_path}")
                    
                    if len(sample_users) >= 2:
                        fig, _ = heatmap_gen.generate_comparison_heatmap(
                            user_ids=sample_users.tolist(),
                            attention_weights=user_item_attn,
                            num_items_to_show=15,
                            title='Multi-User Item Attention Comparison'
                        )
                        
                        comparison_heatmap_path = os.path.join(
                            args.output_dir,
                            f'heatmap_comparison_{timestamp}.png'
                        )
                        heatmap_gen.save_heatmap(fig, comparison_heatmap_path)
                        print(f"  - Saved comparison heatmap: {comparison_heatmap_path}")
    
    print("\n" + "="*70)
    print("HYPERGRAPH EXPERIMENT COMPLETED")
    print("="*70)
    print(f"\nAll outputs saved to: {args.output_dir}")
    
    return results


def run_causal_gcn_experiment(args, device, timestamp):
    print("\n" + "="*70)
    print("CAUSAL GCN EXPERIMENT WITH INSTRUMENTAL VARIABLE DEBIASING")
    print("="*70)
    
    use_backdoor_adjustment = not args.no_backdoor_adjustment
    
    print(f"\nConfiguration:")
    print(f"  Device:              {device}")
    print(f"  Num Users:           {args.num_users}")
    print(f"  Num Items:           {args.num_items}")
    print(f"  Time Steps:          {args.num_time_steps}")
    print(f"  Random Seed:         {args.seed}")
    print(f"  Causal Threshold:    {args.causal_threshold}")
    print(f"  Backdoor Adjustment: {use_backdoor_adjustment}")
    print(f"  K for HitRate:       {args.k_for_hitrate}")
    
    print(f"\n{'='*70}")
    print(f"UNIFIED DATA GENERATION (Seed: {args.seed})")
    print(f"{'='*70}")
    
    print("\nGenerating social network data...")
    generator = SocialNetworkDataGenerator(
        num_users=args.num_users,
        num_items=args.num_items,
        avg_degree=args.avg_degree,
        num_time_steps=args.num_time_steps,
        random_seed=args.seed
    )
    dataset = generator.generate_dataset()
    
    print(f"  - Generated graph with {dataset['num_users']} users")
    print(f"  - Total click sequences: {len(dataset['click_sequences'])}")
    
    print("\nGenerating unified train/val/test split...")
    train_indices, val_indices, test_indices = DataPreprocessor.split_users(
        args.num_users, 
        random_state=args.seed
    )
    train_mask, val_mask, test_mask = DataPreprocessor.create_masks(
        args.num_users, train_indices, val_indices, test_indices
    )
    
    print(f"  - Train users: {train_mask.sum().item()}")
    print(f"  - Val users:   {val_mask.sum().item()}")
    print(f"  - Test users:  {test_mask.sum().item()}")
    
    target_time_step = round(args.num_time_steps - 2)
    user_features = torch.FloatTensor(dataset['user_features'])
    click_history = torch.FloatTensor(dataset['click_sequences'][target_time_step])
    labels = torch.LongTensor(dataset['next_clicks'][target_time_step])
    
    social_edge_index = torch.LongTensor(dataset['edge_index'])
    
    print(f"\nBuilding Causal GCN Model...")
    causal_gcn = CausalGCNBehaviorPredictor(
        num_users=args.num_users,
        num_items=args.num_items,
        user_feature_dim=5,
        item_feature_dim=64,
        hidden_dims=[256, 128, 64],
        causal_threshold=args.causal_threshold,
        dropout=args.dropout,
        use_backdoor_adjustment=use_backdoor_adjustment
    ).to(device)
    
    optimizer = torch.optim.Adam(
        causal_gcn.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    loss_fn = nn.CrossEntropyLoss()
    
    early_stopping = DualMetricEarlyStopping(
        patience=15,
        min_delta_acc=args.min_delta_acc,
        min_delta_loss=args.min_delta_loss
    )
    
    training_history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'hit_rate@10': [], 'num_causal_edges': []
    }
    
    print(f"\nTraining Causal GCN...")
    best_val_acc = 0.0
    best_model_state = None
    
    user_features = user_features.to(device)
    click_history = click_history.to(device)
    labels = labels.to(device)
    social_edge_index = social_edge_index.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)
    
    for epoch in range(args.epochs):
        causal_gcn.train()
        optimizer.zero_grad()
        
        logits, causal_info = causal_gcn(
            user_features=user_features,
            click_history=click_history,
            social_edge_index=social_edge_index,
            rebuild_graph=True,
            return_causal_info=True
        )
        
        train_loss = loss_fn(logits[train_mask], labels[train_mask])
        train_loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            causal_gcn.eval()
            
            train_preds = logits[train_mask].argmax(dim=-1)
            train_acc = (train_preds == labels[train_mask]).float().mean().item()
            
            val_logits, _ = causal_gcn(
                user_features=user_features,
                click_history=click_history,
                social_edge_index=social_edge_index,
                rebuild_graph=False
            )
            val_loss = loss_fn(val_logits[val_mask], labels[val_mask]).item()
            val_preds = val_logits[val_mask].argmax(dim=-1)
            val_acc = (val_preds == labels[val_mask]).float().mean().item()
            
            _, top_k_indices = val_logits.topk(args.k_for_hitrate)
            hit_count = 0
            for i, user_idx in enumerate(torch.where(val_mask)[0]):
                if labels[user_idx] in top_k_indices[i]:
                    hit_count += 1
            hit_rate = hit_count / val_mask.sum().item() if val_mask.sum() > 0 else 0.0
            
            if causal_info is not None and 'graph' in causal_info:
                graph = causal_info['graph']
                num_edges = graph['num_item_edges_kept'] + graph['num_user_edges_kept']
                training_history['num_causal_edges'].append(num_edges)
        
        training_history['train_loss'].append(train_loss.item())
        training_history['val_loss'].append(val_loss)
        training_history['train_acc'].append(train_acc)
        training_history['val_acc'].append(val_acc)
        training_history['hit_rate@10'].append(hit_rate)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in causal_gcn.state_dict().items()}
        
        should_stop = early_stopping(val_acc=val_acc, val_loss=val_loss)
        
        if args.verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] - "
                  f"Train Loss: {train_loss.item():.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f}, "
                  f"HR@{args.k_for_hitrate}: {hit_rate:.4f}")
        
        if should_stop:
            print(f"\nEarly stopping triggered at epoch {epoch + 1}")
            break
    
    if best_model_state is not None:
        causal_gcn.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    
    print(f"\nEvaluating on test set...")
    with torch.no_grad():
        causal_gcn.eval()
        test_logits, test_causal_info = causal_gcn(
            user_features=user_features,
            click_history=click_history,
            social_edge_index=social_edge_index,
            rebuild_graph=False,
            return_causal_info=True
        )
        
        test_preds = test_logits[test_mask].argmax(dim=-1)
        test_acc = (test_preds == labels[test_mask]).float().mean().item()
        
        _, top_k_indices = test_logits[test_mask].topk(args.k_for_hitrate)
        hit_count = 0
        test_user_indices = torch.where(test_mask)[0]
        for i, user_idx in enumerate(test_user_indices):
            if labels[user_idx] in top_k_indices[i]:
                hit_count += 1
        test_hit_rate = hit_count / len(test_user_indices) if len(test_user_indices) > 0 else 0.0
        
        causal_graph_info = {}
        if test_causal_info is not None and 'graph' in test_causal_info:
            graph = test_causal_info['graph']
            causal_graph_info = {
                'num_user_edges_kept': graph['num_user_edges_kept'],
                'num_item_edges_kept': graph['num_item_edges_kept'],
                'causal_threshold': args.causal_threshold
            }
    
    results = {
        'causal_gcn': {
            'summary': {
                'test_acc': test_acc,
                'test_hit_rate@10': test_hit_rate,
                'best_val_acc': best_val_acc,
                'total_epochs': epoch + 1,
                **causal_graph_info
            },
            'history': training_history
        }
    }
    
    print(f"\n{'='*70}")
    print("CAUSAL GCN RESULTS")
    print("="*70)
    print(f"\n{'Metric':<30} {'Value':<20}")
    print("-"*50)
    print(f"{'Test Accuracy':<30} {test_acc:<20.4f}")
    print(f"{'Test HitRate@10':<30} {test_hit_rate:<20.4f}")
    print(f"{'Best Val Accuracy':<30} {best_val_acc:<20.4f}")
    print(f"{'Total Epochs':<30} {epoch + 1:<20}")
    
    if causal_graph_info:
        print(f"\nCausal Graph Info:")
        print(f"  - User edges kept:    {causal_graph_info['num_user_edges_kept']}")
        print(f"  - Item edges kept:    {causal_graph_info['num_item_edges_kept']}")
        print(f"  - Causal threshold:   {args.causal_threshold}")
    
    print(f"\nSaving causal GCN results...")
    summary_file = save_hypergraph_results(results, args.output_dir, timestamp)
    print(f"  - Saved results to: {summary_file}")
    
    print("\n" + "="*70)
    print("CAUSAL GCN EXPERIMENT COMPLETED")
    print("="*70)
    
    return results, causal_gcn


def run_meta_learning_experiment(args, device, timestamp):
    print("\n" + "="*70)
    print("META-LEARNING EXPERIMENT (MAML FOR COLD-START)")
    print("="*70)
    
    print(f"\nConfiguration:")
    print(f"  Device:              {device}")
    print(f"  Num Users:           {args.num_users}")
    print(f"  Num Items:           {args.num_items}")
    print(f"  Random Seed:         {args.seed}")
    print(f"  Inner LR:            {args.inner_lr}")
    print(f"  Meta LR:             {args.meta_lr}")
    print(f"  Meta Epochs:         {args.meta_epochs}")
    print(f"  Inner Steps:         {args.num_inner_steps}")
    print(f"  Support Shots:       {args.num_support_shots}")
    print(f"  Query Shots:         {args.num_query_shots}")
    print(f"  Cold Start Users:    {args.num_cold_start_users}")
    print(f"  First Order MAML:    {args.first_order_maml}")
    print(f"  K for HitRate:       {args.k_for_hitrate}")
    
    print(f"\n{'='*70}")
    print(f"UNIFIED DATA GENERATION (Seed: {args.seed})")
    print(f"{'='*70}")
    
    print("\nGenerating social network data...")
    generator = SocialNetworkDataGenerator(
        num_users=args.num_users,
        num_items=args.num_items,
        avg_degree=args.avg_degree,
        num_time_steps=args.num_time_steps,
        random_seed=args.seed
    )
    dataset = generator.generate_dataset()
    
    print(f"  - Generated graph with {dataset['num_users']} users")
    
    print("\nGenerating unified train/val/test split...")
    train_indices, val_indices, test_indices = DataPreprocessor.split_users(
        args.num_users, 
        random_state=args.seed
    )
    
    print(f"  - Train users: {len(train_indices)}")
    print(f"  - Val users:   {len(val_indices)}")
    print(f"  - Test users:  {len(test_indices)}")
    
    user_features = torch.FloatTensor(dataset['user_features']).to(device)
    social_edge_index = torch.LongTensor(dataset['edge_index']).to(device)
    
    print(f"\nGenerating cold-start and long-tail user scenarios...")
    scenario_gen = ColdStartScenarioGenerator(
        num_users=args.num_users,
        num_items=args.num_items,
        num_time_steps=args.num_time_steps,
        random_seed=args.seed
    )
    
    cold_start_users, cold_start_info = scenario_gen.generate_cold_start_users(
        click_sequences=dataset['click_sequences'],
        num_cold_start_users=args.num_cold_start_users,
        min_clicks_for_cold_start=args.min_clicks_cold_start
    )
    
    long_tail_users, long_tail_info = scenario_gen.generate_long_tail_users(
        click_sequences=dataset['click_sequences'],
        next_clicks=dataset['next_clicks'],
        long_tail_ratio=args.long_tail_ratio
    )
    
    print(f"\nCold-Start User Info:")
    print(f"  - Cold-start users: {cold_start_info['num_cold_start']}")
    print(f"  - Warm users:       {cold_start_info['num_warm']}")
    print(f"  - Min clicks threshold: {args.min_clicks_cold_start}")
    
    print(f"\nLong-Tail User Info:")
    print(f"  - Long-tail users:  {long_tail_info['num_long_tail']}")
    print(f"  - Head users:       {long_tail_info['num_head']}")
    print(f"  - Long-tail ratio:  {args.long_tail_ratio}")
    
    print(f"\nBuilding base model for MAML...")
    base_model = CausalGCNBehaviorPredictor(
        num_users=args.num_users,
        num_items=args.num_items,
        user_feature_dim=5,
        item_feature_dim=64,
        hidden_dims=[256, 128, 64],
        causal_threshold=args.causal_threshold,
        dropout=args.dropout,
        use_backdoor_adjustment=not args.no_backdoor_adjustment
    ).to(device)
    
    print(f"\nInitializing MAML framework...")
    maml = MAML(
        model=base_model,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
        first_order=args.first_order_maml,
        device=device
    )
    
    meta_trainer = MetaLearningTrainer(
        maml_model=maml,
        num_users=args.num_users,
        num_items=args.num_items,
        device=device,
        k_for_hitrate=args.k_for_hitrate
    )
    
    warm_users = cold_start_info['warm_users']
    
    if len(warm_users) > 0:
        print(f"\nPreparing meta-training tasks from warm users...")
        meta_task_dataset = MetaTaskDataset(
            user_features=user_features,
            click_sequences=dataset['click_sequences'],
            next_clicks=dataset['next_clicks'],
            user_indices=warm_users,
            num_support=args.num_support_shots,
            num_query=args.num_query_shots,
            min_clicks_per_user=args.min_clicks_cold_start + 1
        )
        
        meta_dataloader = DataLoader(
            meta_task_dataset,
            batch_size=4,
            shuffle=True,
            collate_fn=lambda x: x
        )
        
        print(f"\nStarting meta-training for {args.meta_epochs} epochs...")
        meta_training_history = []
        
        for meta_epoch in range(args.meta_epochs):
            epoch_stats = meta_trainer.train_epoch(
                task_dataloader=meta_dataloader,
                user_features=user_features,
                social_edge_index=social_edge_index,
                num_inner_steps=args.num_inner_steps,
                verbose=args.verbose
            )
            meta_training_history.append(epoch_stats)
            
            if (meta_epoch + 1) % 10 == 0:
                print(f"\nMeta Epoch [{meta_epoch+1}/{args.meta_epochs}] - "
                      f"Meta Loss: {epoch_stats['meta_loss']:.4f}, "
                      f"Query Acc: {epoch_stats['query_acc']:.4f}")
    
    print(f"\n{'='*70}")
    print("EVALUATING META-LEARNING ON COLD-START USERS")
    print("="*70)
    
    cold_start_results = {}
    for num_shots in [1, 3, 5]:
        if num_shots > args.num_support_shots:
            continue
        
        print(f"\nEvaluating {num_shots}-shot learning...")
        results = meta_trainer.evaluate_cold_start(
            cold_start_users=cold_start_users,
            user_features=user_features,
            click_sequences=dataset['click_sequences'],
            next_clicks=dataset['next_clicks'],
            social_edge_index=social_edge_index,
            num_finetune_shots=num_shots,
            num_finetune_steps=args.num_inner_steps * 5,
            verbose=True
        )
        cold_start_results[f'{num_shots}_shot'] = results
    
    if args.run_meta_learning_comparison:
        print(f"\n{'='*70}")
        print("COMPARING META-LEARNING WITH BASELINE")
        print("="*70)
        
        baseline_model = CausalGCNBehaviorPredictor(
            num_users=args.num_users,
            num_items=args.num_items,
            user_feature_dim=5,
            item_feature_dim=64,
            hidden_dims=[256, 128, 64],
            causal_threshold=args.causal_threshold,
            dropout=args.dropout,
            use_backdoor_adjustment=not args.no_backdoor_adjustment
        ).to(device)
        
        comparison_results = meta_trainer.compare_with_baseline(
            baseline_model=baseline_model,
            cold_start_users=cold_start_users,
            user_features=user_features,
            click_sequences=dataset['click_sequences'],
            next_clicks=dataset['next_clicks'],
            social_edge_index=social_edge_index,
            verbose=True
        )
    
    print(f"\n{'='*70}")
    print("META-LEARNING RESULTS SUMMARY")
    print("="*70)
    
    print(f"\n{'Setting':<15} {'HitRate@10':<15} {'Accuracy':<15} {'Users':<10}")
    print("-"*55)
    
    for shot_name, results in cold_start_results.items():
        print(f"{shot_name:<15} {results['hitrate@10']:<15.4f} "
              f"{results['accuracy']:<15.4f} {results['num_users_evaluated']:<10}")
    
    if args.run_meta_learning_comparison:
        print(f"\n{'='*70}")
        print("BASELINE VS META-LEARNING COMPARISON")
        print("="*70)
        print(f"  Baseline HitRate@10:   {comparison_results['baseline_hitrate@10']:.4f}")
        print(f"  Meta-Learning HR@10:   {comparison_results['maml_hitrate@10']:.4f}")
        print(f"  Improvement:           {comparison_results['improvement']:.4f}")
    
    results_dict = {
        'meta_learning': {
            'summary': {
                'cold_start_results': cold_start_results,
                'cold_start_info': cold_start_info,
                'long_tail_info': {
                    'num_long_tail': long_tail_info['num_long_tail'],
                    'num_head': long_tail_info['num_head'],
                    'long_tail_ratio': args.long_tail_ratio
                },
                'meta_config': {
                    'inner_lr': args.inner_lr,
                    'meta_lr': args.meta_lr,
                    'meta_epochs': args.meta_epochs,
                    'num_inner_steps': args.num_inner_steps,
                    'num_support_shots': args.num_support_shots,
                    'first_order_maml': args.first_order_maml
                }
            },
            'history': meta_trainer.training_history if hasattr(meta_trainer, 'training_history') else []
        }
    }
    
    if args.run_meta_learning_comparison:
        results_dict['meta_learning']['summary']['comparison'] = comparison_results
    
    print(f"\nSaving meta-learning results...")
    summary_file = save_hypergraph_results(results_dict, args.output_dir, timestamp)
    print(f"  - Saved results to: {summary_file}")
    
    print("\n" + "="*70)
    print("META-LEARNING EXPERIMENT COMPLETED")
    print("="*70)
    
    return results_dict, maml


def main():
    args = parse_args()
    set_seed(args.seed)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    
    if args.use_causal_gcn:
        return run_causal_gcn_experiment(args, device, timestamp)
    
    if args.use_meta_learning:
        return run_meta_learning_experiment(args, device, timestamp)
    
    if args.use_hypergraph:
        return run_hypergraph_experiment(args, device, timestamp)
    
    if args.verbose:
        print("="*70)
        print("GCN-based Social Network User Behavior Prediction")
        print("="*70)
        print(f"\nConfiguration:")
        print(f"  Device:         {device}")
        print(f"  Num Users:      {args.num_users}")
        print(f"  Num Items:      {args.num_items}")
        print(f"  Avg Degree:     {args.avg_degree}")
        print(f"  Total Time Steps: {args.num_time_steps}")
        if args.use_temporal:
            print(f"  Use Temporal:   Yes")
            print(f"  Time Steps Used: {args.time_steps_to_use}")
            print(f"  Aggregator Type: {args.aggregator_type}")
            print(f"  Temporal Hidden Dim: {args.temporal_hidden_dim}")
        print(f"  Hidden Dims:    {args.hidden_dims}")
        print(f"  Early Stop Mode: {args.early_stopping_mode}")
        print(f"  Collect Msg Stats: {not args.no_collect_message_stats}")
        print(f"  Dropout:        {args.dropout}")
        print(f"  Learning Rate:  {args.learning_rate}")
        print(f"  Weight Decay:   {args.weight_decay}")
        print(f"  Epochs:         {args.epochs}")
        print(f"  Normalizations: {args.normalizations}")
        print(f"  Output Dir:     {args.output_dir}")
    
    print("\nGenerating social network data...")
    generator = SocialNetworkDataGenerator(
        num_users=args.num_users,
        num_items=args.num_items,
        avg_degree=args.avg_degree,
        num_time_steps=args.num_time_steps,
        random_seed=args.seed
    )
    dataset = generator.generate_dataset()
    
    print(f"  - Generated graph with {dataset['num_users']} users and {dataset['edge_index'].shape[1]} edges")
    print(f"  - Average degree: {dataset['edge_index'].shape[1] / dataset['num_users']:.2f}")
    
    train_indices, val_indices, test_indices = DataPreprocessor.split_users(args.num_users)
    train_mask, val_mask, test_mask = DataPreprocessor.create_masks(
        args.num_users, train_indices, val_indices, test_indices
    )
    
    print(f"  - Train users: {train_mask.sum().item()}, Val users: {val_mask.sum().item()}, Test users: {test_mask.sum().item()}")
    
    if args.use_temporal:
        time_steps_to_use = min(args.time_steps_to_use, args.num_time_steps - 1)
        start_time_step = max(0, args.num_time_steps - time_steps_to_use - 1)
        
        print(f"\nPreparing multi-time-step data...")
        print(f"  - Using time steps: {start_time_step} to {args.num_time_steps - 2}")
        
        data_list = DataPreprocessor.prepare_multi_time_step_data(
            dataset,
            start_time_step=start_time_step,
            end_time_step=args.num_time_steps - 1
        )
        
        print(f"  - Prepared {len(data_list)} time steps of data")
        
        in_channels = data_list[0].x.shape[1]
        out_channels = args.num_items
        
        print(f"\nFeature dimensions: {in_channels}")
        print(f"Number of items (classes): {out_channels}")
        
        comparator = TemporalNormalizationComparator(
            normalizations=args.normalizations,
            aggregator_types=[args.aggregator_type]
        )
        
        results = comparator.run_comparison(
            data_list=data_list,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            in_channels=in_channels,
            hidden_channels=args.hidden_dims,
            out_channels=out_channels,
            temporal_hidden_dim=args.temporal_hidden_dim,
            num_rnn_layers=args.num_rnn_layers,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            early_stopping_mode=args.early_stopping_mode,
            collect_message_stats=not args.no_collect_message_stats,
            device=device,
            verbose=args.verbose
        )
    else:
        time_step = 0
        data = DataPreprocessor.prepare_graph_data(dataset, time_step)
        
        in_channels = data.x.shape[1]
        out_channels = args.num_items
        
        print(f"\nFeature dimensions: {in_channels}")
        print(f"Number of items (classes): {out_channels}")
        
        comparator = NormalizationComparator(normalizations=args.normalizations)
        
        results = comparator.run_comparison(
            data=data,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            in_channels=in_channels,
            hidden_channels=args.hidden_dims,
            out_channels=out_channels,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            early_stopping_mode=args.early_stopping_mode,
            collect_message_stats=not args.no_collect_message_stats,
            device=device,
            verbose=args.verbose
        )
    
    print_comparison_summary(results)
    
    print("\nSaving results...")
    summary_file = save_results(results, args.output_dir, timestamp)
    print(f"  - Saved results to: {summary_file}")
    
    print("\nGenerating comparison plots...")
    comparison_plot, curves_plot = plot_comparison(results, args.output_dir, timestamp)
    print(f"  - Comparison plot: {comparison_plot}")
    print(f"  - Training curves: {curves_plot}")
    
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED")
    print("="*70)
    print(f"\nAll outputs saved to: {args.output_dir}")
    
    return results


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Example script demonstrating the simplified attack pipeline.

This script shows how to:
1. Load pre-generated logits
2. Run LiRA, RMIA, and Attack-R attacks
3. Generate comparison plots
4. Analyze results

Usage:
    python run_simplified_attacks_example.py \
        --experiment_dir /path/to/experiment \
        --labels_path /path/to/labels.npy
"""

import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import sys

# Add parent directory to path if running as script
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from loss_traces.simple_attacks import SimplifiedAttackPipeline


def load_or_create_labels(labels_path, dataset_name='CIFAR10'):
    """Load labels from file or create from dataset."""
    labels_path = Path(labels_path)

    if labels_path.exists():
        print(f"Loading labels from {labels_path}")
        return np.load(labels_path)

    print(f"Labels not found. Creating from {dataset_name} dataset...")

    if dataset_name == 'CIFAR10':
        from torchvision import datasets
        dataset = datasets.CIFAR10(root='./data', train=True, download=True)
        labels = np.array(dataset.targets)
    elif dataset_name == 'CIFAR100':
        from torchvision import datasets
        dataset = datasets.CIFAR100(root='./data', train=True, download=True)
        labels = np.array(dataset.targets)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # Save for future use
    np.save(labels_path, labels)
    print(f"Saved labels to {labels_path}")

    return labels


def run_attack_comparison(experiment_dir, labels, target_models=[0], **kwargs):
    """
    Run attacks on multiple target models and aggregate results.

    Args:
        experiment_dir: Path to experiment directory
        labels: Ground truth labels
        target_models: List of shadow model IDs to use as targets
        **kwargs: Additional arguments for attacks (e.g., rmia_gamma)
    """
    print("\n" + "="*80)
    print("SIMPLIFIED ATTACK PIPELINE - COMPARISON MODE")
    print("="*80)

    # Initialize pipeline
    pipeline = SimplifiedAttackPipeline(
        experiment_dir=experiment_dir,
        labels=labels
    )

    print(f"\nDataset info:")
    print(f"  - Number of samples: {pipeline.num_samples}")
    print(f"  - Number of shadow models: {pipeline.num_shadow_models}")
    print(f"  - Target models to evaluate: {target_models}")

    # Store results for each target
    all_results = {}

    for target_id in target_models:
        print(f"\n{'='*80}")
        print(f"Evaluating on Target Model {target_id}")
        print(f"{'='*80}")

        # Run all attacks
        results = pipeline.run_all_attacks(
            target_model_id=target_id,
            rmia_gamma=kwargs.get('rmia_gamma', 2.0),
            attackr_alpha=kwargs.get('attackr_alpha', 0.0)
        )

        all_results[target_id] = results

        # Generate ROC plot for this target
        output_dir = Path(experiment_dir) / 'comparison_plots'
        output_dir.mkdir(parents=True, exist_ok=True)

        plot_path = output_dir / f'roc_target_{target_id}.pdf'
        pipeline.plot_roc_curves(results, output_path=str(plot_path))

    # Aggregate statistics across targets
    if len(target_models) > 1:
        print("\n" + "="*80)
        print("AGGREGATE STATISTICS")
        print("="*80)

        for attack in ['lira', 'rmia', 'attackr']:
            aucs = [all_results[tid][attack]['auc'] for tid in target_models]
            print(f"\n{attack.upper()}:")
            print(f"  Mean AUC: {np.mean(aucs):.4f}")
            print(f"  Std AUC:  {np.std(aucs):.4f}")
            print(f"  Min AUC:  {np.min(aucs):.4f}")
            print(f"  Max AUC:  {np.max(aucs):.4f}")

    return all_results


def analyze_vulnerable_samples(results, labels, top_k=100):
    """
    Analyze samples most vulnerable to each attack.

    Args:
        results: Results dictionary from pipeline
        labels: Ground truth labels
        top_k: Number of top vulnerable samples to analyze
    """
    print("\n" + "="*80)
    print(f"ANALYZING TOP {top_k} VULNERABLE SAMPLES")
    print("="*80)

    for attack_name, attack_results in results.items():
        scores = attack_results['scores']
        membership = attack_results['membership']

        # Get top-k most vulnerable samples (highest scores)
        top_indices = np.argsort(scores)[-top_k:]

        # Calculate precision
        true_members_in_topk = membership[top_indices].sum()
        precision = true_members_in_topk / top_k

        print(f"\n{attack_name.upper()}:")
        print(f"  Precision@{top_k}: {precision:.4f}")
        print(f"  True members in top-{top_k}: {true_members_in_topk}")

        # Analyze label distribution
        top_labels = labels[top_indices]
        unique_labels, counts = np.unique(top_labels, return_counts=True)
        print(f"  Label distribution in top-{top_k}:")
        for label, count in zip(unique_labels, counts):
            print(f"    Class {label}: {count} ({count/top_k*100:.1f}%)")


def create_comparison_plot(all_results, output_path):
    """
    Create a comprehensive comparison plot across all attacks and targets.

    Args:
        all_results: Dictionary of results for each target model
        output_path: Path to save the plot
    """
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    attack_names = ['lira', 'rmia', 'attackr']
    attack_titles = ['LiRA', 'RMIA', 'Attack-R']

    for idx, (attack_name, title) in enumerate(zip(attack_names, attack_titles)):
        ax = axes[idx]

        # Plot ROC curve for each target model
        for target_id, results in all_results.items():
            attack_results = results[attack_name]
            scores = attack_results['scores']
            membership = attack_results['membership']
            auc = attack_results['auc']

            fpr, tpr, _ = roc_curve(membership, scores)
            ax.plot(fpr, tpr, label=f'Target {target_id} (AUC={auc:.3f})', alpha=0.7)

        ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{title}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comprehensive comparison plot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Example script for simplified attack pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on a single target model
  python run_simplified_attacks_example.py \\
      --experiment_dir /path/to/experiment \\
      --labels_path labels.npy \\
      --target_models 0

  # Run on multiple target models
  python run_simplified_attacks_example.py \\
      --experiment_dir /path/to/experiment \\
      --labels_path labels.npy \\
      --target_models 0 1 2 3 4 \\
      --analyze_vulnerable

  # Customize attack parameters
  python run_simplified_attacks_example.py \\
      --experiment_dir /path/to/experiment \\
      --labels_path labels.npy \\
      --rmia_gamma 1.5 \\
      --top_k 50
        """
    )

    parser.add_argument('--experiment_dir', type=str, required=True,
                       help='Directory containing logits and keep_indices.npy')
    parser.add_argument('--labels_path', type=str, default='labels.npy',
                       help='Path to labels .npy file')
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                       choices=['CIFAR10', 'CIFAR100'],
                       help='Dataset name (for auto-creating labels)')
    parser.add_argument('--target_models', type=int, nargs='+', default=[0],
                       help='Shadow model IDs to use as targets')
    parser.add_argument('--rmia_gamma', type=float, default=2.0,
                       help='Gamma parameter for RMIA')
    parser.add_argument('--attackr_alpha', type=float, default=0.0,
                       help='Alpha parameter for Attack-R')
    parser.add_argument('--analyze_vulnerable', action='store_true',
                       help='Analyze most vulnerable samples')
    parser.add_argument('--top_k', type=int, default=100,
                       help='Number of top vulnerable samples to analyze')
    parser.add_argument('--create_comparison_plot', action='store_true',
                       help='Create comprehensive comparison plot')

    args = parser.parse_args()

    # Load labels
    labels = load_or_create_labels(args.labels_path, args.dataset)

    # Run attacks
    all_results = run_attack_comparison(
        experiment_dir=args.experiment_dir,
        labels=labels,
        target_models=args.target_models,
        rmia_gamma=args.rmia_gamma,
        attackr_alpha=args.attackr_alpha
    )

    # Analyze vulnerable samples if requested
    if args.analyze_vulnerable:
        # Use first target model for analysis
        target_id = args.target_models[0]
        analyze_vulnerable_samples(
            results=all_results[target_id],
            labels=labels,
            top_k=args.top_k
        )

    # Create comparison plot if requested
    if args.create_comparison_plot and len(args.target_models) > 1:
        output_path = Path(args.experiment_dir) / 'comparison_plots' / 'comprehensive_comparison.pdf'
        create_comparison_plot(all_results, output_path)

    print("\n" + "="*80)
    print("COMPLETED SUCCESSFULLY")
    print("="*80)
    print(f"Results saved to: {args.experiment_dir}")


if __name__ == '__main__':
    main()

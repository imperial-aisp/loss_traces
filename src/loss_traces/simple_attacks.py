"""
Simplified Membership Inference Attack Pipeline for Pre-Generated Logits

This module provides a streamlined implementation of LiRA, RMIA, and Attack-R attacks
that works directly with pre-generated per-shadow-model logits, eliminating the need
for model training code dependencies.

Expected Directory Structure:
    experiment_dir/
    ├── keep_indices.npy          # Shape: [num_samples, num_shadow_models]
    ├── model_0/
    │   └── logits/
    │       └── logits.npy        # Shape: [N, A, C] or [N, 1, A, C]
    ├── model_1/
    │   └── logits/
    │       └── logits.npy
    └── ...

Where:
    - N = number of samples
    - A = number of augmentations per sample
    - C = number of classes
    - keep_indices[i, j] = True if sample i was in shadow model j's training set

Author: Simplified by Claude Sonnet 4.5
Date: 2025
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import scipy.stats
from sklearn import metrics
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42


class SimplifiedAttackPipeline:
    """
    Simplified pipeline for running membership inference attacks on pre-generated logits.

    This class implements three attacks:
    - LiRA (Likelihood Ratio Attack)
    - RMIA (Relative Membership Inference Attack)
    - Attack-R (Reference-based Attack using loss distributions)

    All attacks work directly with pre-computed logits, without requiring
    access to models or training infrastructure.
    """

    def __init__(self,
                 experiment_dir: str,
                 labels: np.ndarray,
                 num_shadow_models: Optional[int] = None,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize the attack pipeline.

        Args:
            experiment_dir: Directory containing shadow model logits and keep_indices.npy
            labels: Ground truth labels for all samples, shape [N]
            num_shadow_models: Number of shadow models (auto-detected if None)
            logger: Logger instance (creates new one if None)
        """
        self.experiment_dir = Path(experiment_dir)
        self.labels = labels
        self.num_samples = len(labels)

        # Set up logging
        self.logger = logger or self._setup_logger()

        # Load membership information
        keep_indices_path = self.experiment_dir / 'keep_indices.npy'
        if not keep_indices_path.exists():
            raise FileNotFoundError(f"keep_indices.npy not found at {keep_indices_path}")

        self.keep_indices = np.load(keep_indices_path)
        self.logger.info(f"Loaded keep_indices from {keep_indices_path}")
        self.logger.info(f"Keep indices shape: {self.keep_indices.shape}")

        # Auto-detect number of shadow models if not provided
        if num_shadow_models is None:
            num_shadow_models = self.keep_indices.shape[1]
            self.logger.info(f"Auto-detected {num_shadow_models} shadow models")

        self.num_shadow_models = num_shadow_models
        self.logger.info(f"Using {self.num_shadow_models} shadow models")

        # Cache for loaded logits
        self._logits_cache = {}

    def _setup_logger(self) -> logging.Logger:
        """Create a logger for the attack pipeline."""
        logger = logging.getLogger('SimplifiedAttackPipeline')
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def load_all_logits(self) -> np.ndarray:
        """
        Load logits from all shadow models.

        Returns:
            Array of shape [N, num_shadow_models, A, C] where:
                N = number of samples
                num_shadow_models = number of shadow models
                A = number of augmentations
                C = number of classes
        """
        if self._logits_cache.get('all_logits') is not None:
            return self._logits_cache['all_logits']

        all_logits = []

        for i in range(self.num_shadow_models):
            logits_path = self.experiment_dir / f'model_{i}' / 'logits' / 'logits.npy'

            if not logits_path.exists():
                raise FileNotFoundError(f"Logits not found for model_{i} at {logits_path}")

            logits = np.load(logits_path)  # [N, 1, A, C] or [N, A, C]

            # Ensure consistent shape [N, A, C]
            if logits.ndim == 4:
                logits = logits.squeeze(1)

            all_logits.append(logits)
            self.logger.debug(f"Loaded logits from model_{i}: shape {logits.shape}")

        # Stack to [N, num_shadow_models, A, C]
        all_logits = np.stack(all_logits, axis=1)
        self.logger.info(f"Loaded all logits: shape {all_logits.shape}")

        self._logits_cache['all_logits'] = all_logits
        return all_logits

    def compute_scores_from_logits(self, logits: np.ndarray) -> np.ndarray:
        """
        Compute LiRA-style scores from logits.

        Score = log(y_true) - log(y_wrong), where:
        - y_true = average probability of true class over augmentations
        - y_wrong = average probability of wrong classes over augmentations

        Args:
            logits: Array of shape [N, A, C] or [N, num_models, A, C]

        Returns:
            Scores array of shape [N] or [N, num_models]
        """
        # Numerically stable softmax
        logits_stable = logits - np.max(logits, axis=-1, keepdims=True)
        predictions = np.exp(logits_stable)
        predictions = predictions / np.sum(predictions, axis=-1, keepdims=True)

        # Get shape info
        if predictions.ndim == 3:  # [N, A, C]
            N, A, C = predictions.shape
            num_models = 1
            # Reshape to [N, 1, A, C] for consistent processing
            predictions = predictions[:, np.newaxis, :, :]
        else:  # [N, num_models, A, C]
            N, num_models, A, C = predictions.shape

        # Extract true class probabilities
        y_true = predictions[
            np.arange(N)[:, None, None],
            np.arange(num_models)[None, :, None],
            np.arange(A)[None, None, :],
            self.labels[:N, None, None]
        ]  # [N, num_models, A]

        # Zero out true class and sum remaining (wrong class probabilities)
        predictions_copy = predictions.copy()
        predictions_copy[
            np.arange(N)[:, None, None],
            np.arange(num_models)[None, :, None],
            np.arange(A)[None, None, :],
            self.labels[:N, None, None]
        ] = 0
        y_wrong = np.sum(predictions_copy, axis=-1)  # [N, num_models, A]

        # Average over augmentations
        y_true_mean = np.mean(y_true, axis=-1)  # [N, num_models]
        y_wrong_mean = np.mean(y_wrong, axis=-1)  # [N, num_models]

        # Compute log ratio scores
        scores = (np.log(y_true_mean + 1e-45) - np.log(y_wrong_mean + 1e-45))

        # Squeeze if single model
        if num_models == 1:
            scores = scores.squeeze(1)

        return scores

    def compute_losses_from_logits(self, logits: np.ndarray) -> np.ndarray:
        """
        Compute cross-entropy losses from logits.

        Args:
            logits: Array of shape [N, A, C] or [N, num_models, A, C]

        Returns:
            Losses array of shape [N] or [N, num_models]
        """
        # Numerically stable log-softmax
        logits_stable = logits - np.max(logits, axis=-1, keepdims=True)
        log_predictions = logits_stable - np.log(np.sum(np.exp(logits_stable), axis=-1, keepdims=True))

        # Get shape info
        if log_predictions.ndim == 3:  # [N, A, C]
            N, A, C = log_predictions.shape
            num_models = 1
            log_predictions = log_predictions[:, np.newaxis, :, :]
        else:  # [N, num_models, A, C]
            N, num_models, A, C = log_predictions.shape

        # Extract log probabilities of true class
        target_log_probs = log_predictions[
            np.arange(N)[:, None, None],
            np.arange(num_models)[None, :, None],
            np.arange(A)[None, None, :],
            self.labels[:N, None, None]
        ]  # [N, num_models, A]

        # Average over augmentations and negate
        losses = -np.mean(target_log_probs, axis=-1)  # [N, num_models]

        # Squeeze if single model
        if num_models == 1:
            losses = losses.squeeze(1)

        return losses

    def run_lira(self,
                 target_model_id: int = 0,
                 use_fixed_variance: bool = True,
                 output_dir: Optional[str] = None) -> Dict:
        """
        Run LiRA (Likelihood Ratio Attack).

        Args:
            target_model_id: Which shadow model to treat as target (for evaluation)
            use_fixed_variance: If True, use global variance; if False, use per-sample variance
            output_dir: Directory to save results (defaults to experiment_dir/lira_results)

        Returns:
            Dictionary containing:
                - scores: Attack scores for each sample
                - labels: Ground truth membership labels
                - auc: ROC AUC score
        """
        self.logger.info("=" * 60)
        self.logger.info("Running LiRA Attack")
        self.logger.info("=" * 60)

        # Load all logits
        all_logits = self.load_all_logits()  # [N, num_shadow_models, A, C]

        # Compute scores for all models
        self.logger.info("Computing scores from logits...")
        all_scores = self.compute_scores_from_logits(all_logits)  # [N, num_shadow_models]

        # Get target scores
        target_scores = all_scores[:, target_model_id]

        # Get membership labels for target model
        membership = self.keep_indices[:, target_model_id]

        # Compute IN and OUT score statistics from other shadow models
        self.logger.info("Computing IN/OUT distributions...")
        in_scores = []
        out_scores = []

        for sample_idx in range(self.num_samples):
            sample_in = []
            sample_out = []

            for model_idx in range(self.num_shadow_models):
                if model_idx == target_model_id:
                    continue  # Skip target model

                score = all_scores[sample_idx, model_idx]

                if self.keep_indices[sample_idx, model_idx]:
                    sample_in.append(score)
                else:
                    sample_out.append(score)

            in_scores.append(sample_in)
            out_scores.append(sample_out)

        # Compute statistics
        in_means = np.array([np.mean(scores) for scores in in_scores])
        out_means = np.array([np.mean(scores) for scores in out_scores])

        if use_fixed_variance:
            # Global variance
            global_in_var = np.var([s for scores in in_scores for s in scores])
            global_out_var = np.var([s for scores in out_scores for s in scores])
            in_vars = np.full(self.num_samples, global_in_var)
            out_vars = np.full(self.num_samples, global_out_var)
            self.logger.info(f"Using fixed variance: IN={global_in_var:.6f}, OUT={global_out_var:.6f}")
        else:
            # Per-sample variance
            in_vars = np.array([np.var(scores) if len(scores) > 1 else 1.0 for scores in in_scores])
            out_vars = np.array([np.var(scores) if len(scores) > 1 else 1.0 for scores in out_scores])
            self.logger.info("Using per-sample variance")

        # Compute LiRA scores (likelihood ratio)
        in_std = np.sqrt(in_vars)
        out_std = np.sqrt(out_vars)

        lira_scores = []
        for i in range(self.num_samples):
            # Likelihood under IN distribution
            l_in = scipy.stats.norm.pdf(target_scores[i], loc=in_means[i], scale=in_std[i]) + 1e-64
            # Likelihood under OUT distribution
            l_out = scipy.stats.norm.pdf(target_scores[i], loc=out_means[i], scale=out_std[i]) + 1e-64
            # Ratio
            score = l_in / l_out
            lira_scores.append(score)

        lira_scores = np.array(lira_scores)

        # Compute AUC
        auc = metrics.roc_auc_score(membership, lira_scores)
        self.logger.info(f"LiRA AUC: {auc:.4f}")

        # Save results
        if output_dir is None:
            output_dir = self.experiment_dir / 'lira_results'
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        results = {
            'scores': lira_scores,
            'membership': membership,
            'auc': auc,
            'in_means': in_means,
            'out_means': out_means,
            'in_stds': in_std,
            'out_stds': out_std
        }

        np.savez(
            output_dir / f'lira_target_{target_model_id}.npz',
            **results
        )
        self.logger.info(f"Saved results to {output_dir / f'lira_target_{target_model_id}.npz'}")

        return results

    def run_rmia(self,
                 target_model_id: int = 0,
                 gamma: float = 2.0,
                 output_dir: Optional[str] = None) -> Dict:
        """
        Run RMIA (Relative Membership Inference Attack).

        Args:
            target_model_id: Which shadow model to treat as target
            gamma: Threshold parameter for RMIA
            output_dir: Directory to save results

        Returns:
            Dictionary containing scores, labels, and AUC
        """
        self.logger.info("=" * 60)
        self.logger.info(f"Running RMIA Attack (gamma={gamma})")
        self.logger.info("=" * 60)

        # Load all logits
        all_logits = self.load_all_logits()  # [N, num_shadow_models, A, C]

        # Compute target class logits (mean over augmentations)
        N, M, A, C = all_logits.shape

        # Extract target class logits
        target_class_logits = all_logits[
            np.arange(N)[:, None, None],
            np.arange(M)[None, :, None],
            np.arange(A)[None, None, :],
            self.labels[:N, None, None]
        ]  # [N, M, A]

        # Average over augmentations
        target_confs = np.mean(target_class_logits, axis=-1)  # [N, M]

        # Get target model confidences
        target_scores_conf = target_confs[:, target_model_id]
        membership = self.keep_indices[:, target_model_id]

        # Identify test samples (not in target model)
        test_indices = np.where(~membership)[0]

        # Compute OUT confidences for each sample from other models
        out_confs = []
        for sample_idx in range(N):
            sample_out = []
            for model_idx in range(M):
                if model_idx == target_model_id:
                    continue
                if not self.keep_indices[sample_idx, model_idx]:
                    sample_out.append(target_confs[sample_idx, model_idx])
            out_confs.append(sample_out)

        # Compute reference ratios for test samples
        ratio_z = [target_scores_conf[z] / np.mean(out_confs[z]) for z in test_indices]

        # Compute RMIA scores
        rmia_scores = []
        for i in range(N):
            # Compute Pr(x) as average of in and out
            in_confs = [target_confs[i, m] for m in range(M)
                       if m != target_model_id and self.keep_indices[i, m]]
            pr_x = (np.sum(in_confs) + np.sum(out_confs[i])) / (len(in_confs) + len(out_confs[i]))

            # Compute ratio for this sample
            ratio_x = target_scores_conf[i] / pr_x

            # Count how many test samples have smaller ratio
            score = sum((ratio_x / r_z) > gamma for r_z in ratio_z)
            rmia_scores.append(score)

        rmia_scores = np.array(rmia_scores)

        # Compute AUC
        auc = metrics.roc_auc_score(membership, rmia_scores)
        self.logger.info(f"RMIA AUC: {auc:.4f}")

        # Save results
        if output_dir is None:
            output_dir = self.experiment_dir / 'rmia_results'
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        results = {
            'scores': rmia_scores,
            'membership': membership,
            'auc': auc,
            'gamma': gamma
        }

        np.savez(
            output_dir / f'rmia_target_{target_model_id}_gamma_{gamma}.npz',
            **results
        )
        self.logger.info(f"Saved results to {output_dir}")

        return results

    def run_attackr(self,
                    target_model_id: int = 0,
                    alpha: float = 0.0,
                    output_dir: Optional[str] = None) -> Dict:
        """
        Run Attack-R (Reference-based attack using loss distributions).

        Args:
            target_model_id: Which shadow model to treat as target
            alpha: Quantile threshold (0.0 for inverse quantile approach)
            output_dir: Directory to save results

        Returns:
            Dictionary containing scores, labels, and AUC
        """
        self.logger.info("=" * 60)
        self.logger.info(f"Running Attack-R (alpha={alpha})")
        self.logger.info("=" * 60)

        # Load all logits
        all_logits = self.load_all_logits()  # [N, num_shadow_models, A, C]

        # Compute losses for all models
        self.logger.info("Computing losses from logits...")
        all_losses = self.compute_losses_from_logits(all_logits)  # [N, num_shadow_models]

        # Get target losses and membership
        target_losses = all_losses[:, target_model_id]
        membership = self.keep_indices[:, target_model_id]

        # Compute OUT loss distributions
        self.logger.info("Computing OUT loss distributions...")
        out_losses = []
        for sample_idx in range(self.num_samples):
            sample_out = []
            for model_idx in range(self.num_shadow_models):
                if model_idx == target_model_id:
                    continue
                if not self.keep_indices[sample_idx, model_idx]:
                    sample_out.append(all_losses[sample_idx, model_idx])
            out_losses.append(sample_out)

        # Compute inverse quantile scores
        attackr_scores = []
        for i, loss_dist in enumerate(out_losses):
            # Add boundaries for interpolation
            loss_dist_aug = np.append(loss_dist, [0, 1000])
            sorted_dist = np.sort(loss_dist_aug)
            quantiles = np.linspace(0, 1, len(sorted_dist))

            # Inverse quantile: lower loss = higher score (higher suspicion of membership)
            score = np.interp(target_losses[i], sorted_dist, quantiles)
            # Invert so that low losses (members) have high scores
            score = 1 - score
            attackr_scores.append(score)

        attackr_scores = np.array(attackr_scores)

        # Compute AUC
        auc = metrics.roc_auc_score(membership, attackr_scores)
        self.logger.info(f"Attack-R AUC: {auc:.4f}")

        # Save results
        if output_dir is None:
            output_dir = self.experiment_dir / 'attackr_results'
        else:
            output_dir = Path(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        results = {
            'scores': attackr_scores,
            'membership': membership,
            'auc': auc,
            'alpha': alpha
        }

        np.savez(
            output_dir / f'attackr_target_{target_model_id}.npz',
            **results
        )
        self.logger.info(f"Saved results to {output_dir}")

        return results

    def run_all_attacks(self,
                       target_model_id: int = 0,
                       rmia_gamma: float = 2.0,
                       attackr_alpha: float = 0.0) -> Dict:
        """
        Run all three attacks and compare results.

        Args:
            target_model_id: Which shadow model to treat as target
            rmia_gamma: Gamma parameter for RMIA
            attackr_alpha: Alpha parameter for Attack-R

        Returns:
            Dictionary containing results from all attacks
        """
        self.logger.info("=" * 60)
        self.logger.info("Running All Attacks")
        self.logger.info("=" * 60)

        results = {}

        # Run LiRA
        results['lira'] = self.run_lira(target_model_id=target_model_id)

        # Run RMIA
        results['rmia'] = self.run_rmia(
            target_model_id=target_model_id,
            gamma=rmia_gamma
        )

        # Run Attack-R
        results['attackr'] = self.run_attackr(
            target_model_id=target_model_id,
            alpha=attackr_alpha
        )

        # Print summary
        self.logger.info("=" * 60)
        self.logger.info("Attack Summary")
        self.logger.info("=" * 60)
        self.logger.info(f"LiRA AUC:     {results['lira']['auc']:.4f}")
        self.logger.info(f"RMIA AUC:     {results['rmia']['auc']:.4f}")
        self.logger.info(f"Attack-R AUC: {results['attackr']['auc']:.4f}")
        self.logger.info("=" * 60)

        return results

    def plot_roc_curves(self,
                       results: Dict,
                       output_path: Optional[str] = None):
        """
        Plot ROC curves for all attacks.

        Args:
            results: Dictionary from run_all_attacks()
            output_path: Path to save plot (shows if None)
        """
        plt.figure(figsize=(8, 6))

        for attack_name, attack_results in results.items():
            scores = attack_results['scores']
            membership = attack_results['membership']
            auc = attack_results['auc']

            fpr, tpr, _ = metrics.roc_curve(membership, scores)
            plt.plot(fpr, tpr, label=f'{attack_name.upper()} (AUC={auc:.4f})', linewidth=2)

        plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves for Membership Inference Attacks')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved ROC curve to {output_path}")
        else:
            plt.show()

        plt.close()


def main():
    """Example usage of the simplified attack pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Run membership inference attacks on pre-generated logits'
    )
    parser.add_argument('--experiment_dir', type=str, required=True,
                       help='Directory containing logits and keep_indices.npy')
    parser.add_argument('--labels_path', type=str, required=True,
                       help='Path to .npy file containing ground truth labels')
    parser.add_argument('--num_shadow_models', type=int, default=None,
                       help='Number of shadow models (auto-detect if not specified)')
    parser.add_argument('--target_model', type=int, default=0,
                       help='Which shadow model to use as target')
    parser.add_argument('--attacks', nargs='+',
                       choices=['lira', 'rmia', 'attackr', 'all'],
                       default=['all'],
                       help='Which attacks to run')
    parser.add_argument('--rmia_gamma', type=float, default=2.0,
                       help='Gamma parameter for RMIA')
    parser.add_argument('--attackr_alpha', type=float, default=0.0,
                       help='Alpha parameter for Attack-R')
    parser.add_argument('--plot', action='store_true',
                       help='Generate ROC curve plot')
    parser.add_argument('--output_plot', type=str, default=None,
                       help='Path to save ROC curve plot')

    args = parser.parse_args()

    # Load labels
    labels = np.load(args.labels_path)

    # Initialize pipeline
    pipeline = SimplifiedAttackPipeline(
        experiment_dir=args.experiment_dir,
        labels=labels,
        num_shadow_models=args.num_shadow_models
    )

    # Run attacks
    if 'all' in args.attacks:
        results = pipeline.run_all_attacks(
            target_model_id=args.target_model,
            rmia_gamma=args.rmia_gamma,
            attackr_alpha=args.attackr_alpha
        )

        if args.plot:
            plot_path = args.output_plot or str(
                Path(args.experiment_dir) / 'roc_curves.pdf'
            )
            pipeline.plot_roc_curves(results, plot_path)
    else:
        results = {}
        if 'lira' in args.attacks:
            results['lira'] = pipeline.run_lira(target_model_id=args.target_model)
        if 'rmia' in args.attacks:
            results['rmia'] = pipeline.run_rmia(
                target_model_id=args.target_model,
                gamma=args.rmia_gamma
            )
        if 'attackr' in args.attacks:
            results['attackr'] = pipeline.run_attackr(
                target_model_id=args.target_model,
                alpha=args.attackr_alpha
            )


if __name__ == '__main__':
    main()

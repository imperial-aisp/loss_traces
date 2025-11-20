# Simplified Attack Pipeline for Pre-Generated Logits

This document describes how to use the simplified attack pipeline (`simple_attacks.py`) to run LiRA, RMIA, and Attack-R membership inference attacks when you already have per-shadow-model logits generated.

## Overview

The simplified pipeline eliminates dependencies on model training code and works directly with pre-computed logits. This is useful when:

1. You've already generated logits from shadow models
2. You want to quickly test different attack configurations
3. You want to run attacks in an environment without GPU or model dependencies
4. You're working with logits generated from a different codebase

## Quick Start

### 1. Prerequisites

Ensure your directory structure matches:

```
experiment_dir/
├── keep_indices.npy          # Shape: [num_samples, num_shadow_models]
├── model_0/
│   └── logits/
│       └── logits.npy        # Shape: [N, A, C] or [N, 1, A, C]
├── model_1/
│   └── logits/
│       └── logits.npy
├── model_2/
│   └── logits/
│       └── logits.npy
└── ...
```

Where:
- **N** = number of samples (e.g., 50,000 for CIFAR-10)
- **A** = number of augmentations per sample (e.g., 1 for no augmentation, 18 for spatial shifts + flips)
- **C** = number of classes (e.g., 10 for CIFAR-10)
- **keep_indices[i, j]** = True if sample i was in shadow model j's training set

### 2. Prepare Labels

You need a numpy array containing ground truth labels for all samples:

```python
import numpy as np

# Example: Load labels from a dataset
from torchvision import datasets

dataset = datasets.CIFAR10(root='./data', train=True, download=True)
labels = np.array(dataset.targets)
np.save('labels.npy', labels)
```

### 3. Run All Attacks

```bash
python -m loss_traces.simple_attacks \
    --experiment_dir /path/to/experiment \
    --labels_path /path/to/labels.npy \
    --attacks all \
    --target_model 0 \
    --plot \
    --output_plot roc_curves.pdf
```

This will:
- Run LiRA, RMIA, and Attack-R on shadow model 0 (treated as the target)
- Save results to `experiment_dir/{attack}_results/`
- Generate a ROC curve plot comparing all attacks

## Detailed Usage

### Running Individual Attacks

#### LiRA (Likelihood Ratio Attack)

```bash
python -m loss_traces.simple_attacks \
    --experiment_dir /path/to/experiment \
    --labels_path labels.npy \
    --attacks lira \
    --target_model 0
```

Results saved to: `experiment_dir/lira_results/lira_target_0.npz`

#### RMIA (Relative Membership Inference Attack)

```bash
python -m loss_traces.simple_attacks \
    --experiment_dir /path/to/experiment \
    --labels_path labels.npy \
    --attacks rmia \
    --rmia_gamma 2.0 \
    --target_model 0
```

Results saved to: `experiment_dir/rmia_results/rmia_target_0_gamma_2.0.npz`

#### Attack-R

```bash
python -m loss_traces.simple_attacks \
    --experiment_dir /path/to/experiment \
    --labels_path labels.npy \
    --attacks attackr \
    --target_model 0
```

Results saved to: `experiment_dir/attackr_results/attackr_target_0.npz`

### Running Multiple Target Models

To evaluate on multiple shadow models as targets:

```bash
for target in 0 1 2 3 4; do
    python -m loss_traces.simple_attacks \
        --experiment_dir /path/to/experiment \
        --labels_path labels.npy \
        --attacks all \
        --target_model $target
done
```

## Programmatic Usage

You can also use the pipeline directly in Python:

```python
import numpy as np
from loss_traces.simple_attacks import SimplifiedAttackPipeline

# Load labels
labels = np.load('labels.npy')

# Initialize pipeline
pipeline = SimplifiedAttackPipeline(
    experiment_dir='/path/to/experiment',
    labels=labels,
    num_shadow_models=256  # Optional: auto-detected from keep_indices.npy
)

# Run all attacks
results = pipeline.run_all_attacks(
    target_model_id=0,
    rmia_gamma=2.0,
    attackr_alpha=0.0
)

# Print AUC scores
print(f"LiRA AUC: {results['lira']['auc']:.4f}")
print(f"RMIA AUC: {results['rmia']['auc']:.4f}")
print(f"Attack-R AUC: {results['attackr']['auc']:.4f}")

# Generate ROC curve plot
pipeline.plot_roc_curves(results, output_path='roc_curves.pdf')
```

### Running Individual Attacks

```python
# Run only LiRA
lira_results = pipeline.run_lira(
    target_model_id=0,
    use_fixed_variance=True  # Use global variance instead of per-sample
)

# Run only RMIA with custom gamma
rmia_results = pipeline.run_rmia(
    target_model_id=0,
    gamma=2.0
)

# Run only Attack-R
attackr_results = pipeline.run_attackr(
    target_model_id=0,
    alpha=0.0
)
```

### Accessing Results

Each attack returns a dictionary with:

```python
{
    'scores': np.ndarray,      # Attack scores for each sample
    'membership': np.ndarray,  # Ground truth membership (True/False)
    'auc': float,              # ROC AUC score
    # ... attack-specific metadata
}

# Example: Get samples most vulnerable to LiRA
lira_results = pipeline.run_lira(target_model_id=0)
most_vulnerable_indices = np.argsort(lira_results['scores'])[-100:]  # Top 100
print(f"Most vulnerable samples: {most_vulnerable_indices}")
```

## Understanding the Attacks

### LiRA (Likelihood Ratio Attack)

LiRA computes the likelihood ratio between the "IN" and "OUT" distributions:

1. For each sample, collect scores from shadow models where the sample was IN vs OUT
2. Fit Gaussian distributions to these IN and OUT scores
3. Compute likelihood ratio: L_in(target_score) / L_out(target_score)
4. Higher ratio = higher suspicion of membership

**Key parameters:**
- `use_fixed_variance`: Use global variance (recommended for <64 shadow models)

### RMIA (Relative Membership Inference Attack)

RMIA uses reference samples to calibrate the attack:

1. Compute confidence scores from target model for all samples
2. For each sample, compute ratio: target_conf / mean_out_conf
3. Compare this ratio to ratios from known non-member samples
4. Score = count of reference samples with smaller ratio

**Key parameters:**
- `gamma`: Threshold multiplier (default: 2.0)

### Attack-R

Attack-R uses loss distributions:

1. For each sample, collect losses from shadow models where sample was OUT
2. Compute inverse quantile of target loss in this OUT distribution
3. Lower loss = higher inverse quantile = higher suspicion of membership

**Key parameters:**
- `alpha`: Quantile threshold (default: 0.0 for inverse quantile)

## Generating Logits (If Not Already Available)

If you need to generate logits from scratch, use the provided LiRA pipeline code:

```python
# See the code snippet you provided at the top of this conversation
# It shows how to generate logits using the LiRA class

from your_lira_module import LiRA

lira = LiRA(config, logger)
lira.generate_logits()  # Saves to model_i/logits/logits.npy
```

The logits should have shape `[N, A, C]` where:
- **N**: Number of samples
- **A**: Number of augmentations (1 if no augmentation)
- **C**: Number of classes

## Expected Performance

On CIFAR-10 with WideResNet28-2 and 256 shadow models:

| Attack    | Expected AUC |
|-----------|--------------|
| LiRA      | 0.70 - 0.75  |
| RMIA      | 0.65 - 0.70  |
| Attack-R  | 0.68 - 0.73  |

Performance varies based on:
- Number of shadow models (more is better)
- Model architecture and dataset
- Training hyperparameters
- Number of augmentations used during inference

## Troubleshooting

### Error: "keep_indices.npy not found"

Ensure your experiment directory contains `keep_indices.npy`. This file should be a boolean array of shape `[num_samples, num_shadow_models]` indicating which samples were in each shadow model's training set.

Example generation:
```python
import numpy as np

num_samples = 50000  # CIFAR-10 train size
num_shadow_models = 256
keep_ratio = 0.5  # Each model trained on 50% of data

keep_indices = np.random.rand(num_samples, num_shadow_models) < keep_ratio
np.save('keep_indices.npy', keep_indices)
```

### Error: "Logits not found for model_X"

Ensure each shadow model has logits saved at:
```
experiment_dir/model_X/logits/logits.npy
```

### Memory Issues

If you run out of memory loading all logits:

1. Reduce the number of shadow models used
2. Run attacks one at a time instead of `--attacks all`
3. Process in batches (requires code modification)

### Low AUC Scores

If AUC scores are lower than expected:

1. Check that keep_indices correctly matches the training data splits
2. Verify logits are from properly trained models
3. Ensure labels array matches the dataset used for training
4. Try increasing the number of shadow models
5. Verify augmentations were applied consistently during logit generation

## Comparison with Original Pipeline

**Simplified Pipeline:**
- ✅ No model training code required
- ✅ No GPU required
- ✅ Works with any logit format
- ✅ Fast to run (only score computation)
- ❌ Requires pre-generated logits
- ❌ Cannot generate logits

**Original Pipeline (`attacks.py`):**
- ✅ Can train models and generate logits
- ✅ Integrated with training infrastructure
- ❌ Requires model code and dependencies
- ❌ Requires GPU for logit generation
- ❌ More complex setup

**Recommendation:** Use the simplified pipeline if you already have logits or want to quickly experiment with attack parameters. Use the original pipeline for end-to-end experiments including model training.

## Citation

If you use this code, please cite:

```bibtex
@article{your_paper_2025,
  title={Free Record-Level Privacy Risk Evaluation through Artifact-Based Methods},
  author={Your Name et al.},
  journal={arXiv preprint},
  year={2025}
}
```

## Additional Resources

- Original LiRA paper: Carlini et al., "Membership Inference Attacks From First Principles" (2022)
- RMIA paper: Zarifzadeh et al., "Low-Cost High-Power Membership Inference Attacks" (2023)
- Attack-R: Ye et al., "Enhanced Membership Inference Attacks against Machine Learning Models" (2022)

## Contact

For questions or issues, please open an issue on GitHub or contact the authors.

# Membership Inference Attack Pipeline

This repository provides a complete, reproducible pipeline for conducting membership inference attacks using the LiRA (Likelihood Ratio Attack) method. The pipeline trains a target model, multiple shadow models, and then performs the attack.

## Setup

To install dependencies, run:
```

pip install -r requirements.txt

```
Next create a config.py file with the following and fill in the relevant paths:

```

LOCAL_DIR = # path to this folder
# paths to store stuff...
STORAGE_DIR = 
MY_STORAGE_DIR = 
MODEL_DIR = 
DATA_DIR = 

```

## Quick Start

### 1. Run the Complete Pipeline

```bash
cd loss_traces
python run_attack_pipeline.py --exp_id wrn28-2_CIFAR10_demo --full
```

This will:
1. Train a WideResNet28-2 target model on CIFAR10 (100 epochs)
2. Train 256 shadow models with the same architecture  
3. Run the LiRA membership inference attack

### 2. Check Status

```bash
python run_attack_pipeline.py --exp_id wrn28-2_CIFAR10_demo --status
```

### 3. Run Individual Stages

```bash
# Train only the target model
python run_attack_pipeline.py --exp_id wrn28-2_CIFAR10_demo --target-only

# Train only the shadow models
python run_attack_pipeline.py --exp_id wrn28-2_CIFAR10_demo --shadows-only

# Run only the attack (requires target and shadow models to exist)
python run_attack_pipeline.py --exp_id wrn28-2_CIFAR10_demo --attack-only
```

## Configuration Options

### Basic Options

```bash
python run_attack_pipeline.py \
    --exp_id my_experiment \
    --arch wrn28-2 \
    --dataset CIFAR10 \
    --n_shadows 256 \
    --epochs 100 \
    --gpu :0 \
    --seed 2546 \
    --full
```

### Advanced Options

- `--force`: Force retrain/rerun even if outputs already exist
- `--target-only`: Train target model only
- `--shadows-only`: Train shadow models only  
- `--attacks-only`: Run all attacks only
- `--lira-only`: Run LiRA attack only
- `--rmia-only`: Run RMIA attack only
- `--attackr-only`: Run AttackR attack only
- `--status`: Show current experiment status

### Differential Privacy Options

- `--private`: Enable full differential privacy training
- `--target_epsilon FLOAT`: Target epsilon (privacy budget)
- `--target_delta FLOAT`: Target delta (default: 1e-5)
- `--clip_norm FLOAT`: Gradient clipping norm
- `--noise_multiplier FLOAT`: Noise multiplier for DP training

## Architecture Support

The pipeline supports the following architectures (via `--arch`):

- `wrn28-2`: WideResNet28-2 (default)
- `wrn28-10`: WideResNet28-10
- `wrn40-4`: WideResNet40-4


## Dataset Support

Currently supported datasets (via `--dataset`):
- `CIFAR10` (default)
- `CIFAR100`
- `CINIC10`

## Training Configuration

The pipeline uses optimized hyperparameters for WideResNet28-2 on CIFAR10:

- **Batch size**: 256
- **Learning rate**: 0.1  
- **Epochs**: 100
- **Weight decay**: 5e-4
- **Momentum**: 0.9
- **Data augmentation**: Enabled
- **Optimizer**: SGD with Cosine Annealing

## 🔒 Differential Privacy Support

The pipeline now supports training with differential privacy (DP) to evaluate membership inference attacks against privacy-preserving models. DP adds calibrated noise during training to provide formal privacy guarantees.

### DP Configuration Options

- `--private`: Enable full differential privacy training
- `--target_epsilon`: Target epsilon (privacy budget) - lower values = stronger privacy
- `--target_delta`: Target delta (privacy parameter, default: 1e-5)
- `--clip_norm`: Gradient clipping norm (required for DP)
- `--noise_multiplier`: Noise multiplier for manual DP configuration

### DP Training Modes

#### 1. Full Differential Privacy
Automatically calibrates noise based on target epsilon:
```bash
python run_attack_pipeline.py \
    --exp_id dp_experiment \
    --private \
    --target_epsilon 8.0 \
    --clip_norm 1.0 \
    --full
```

#### 2. Gradient Clipping Only
Clips gradients without adding noise:
```bash
python run_attack_pipeline.py \
    --exp_id clipped_experiment \
    --clip_norm 1.0 \
    --full
```

#### 3. Manual DP Configuration
Manually specify clipping and noise parameters:
```bash
python run_attack_pipeline.py \
    --exp_id custom_dp \
    --clip_norm 0.5 \
    --noise_multiplier 1.1 \
    --full
```

### DP Parameter Guidelines

- **clip_norm**: Typically 0.1-2.0. Lower values = stronger privacy but may hurt utility
- **target_epsilon**: Common values: 1.0 (strong privacy), 8.0 (moderate), 50+ (weak)
- **target_delta**: Usually set to 1/n where n is dataset size (default: 1e-5)

### Privacy-Utility Trade-offs

Training with DP typically results in:
- **Lower model accuracy** (privacy-utility trade-off)
- **Longer training times** (due to per-sample gradient computation)
- **Different vulnerability patterns** under membership inference attacks

### DP Attack Analysis

When running attacks on DP models, you can compare:
- DP vs non-DP model vulnerability
- Different epsilon values and their privacy protection
- Attack effectiveness across different DP configurations

Example workflow:
```bash
# Train non-DP baseline
python run_attack_pipeline.py --exp_id baseline --full

# Train DP model with ε=8.0
python run_attack_pipeline.py --exp_id dp_eps8 --private --target_epsilon 8.0 --clip_norm 1.0 --full

# Train DP model with ε=1.0 (stronger privacy)
python run_attack_pipeline.py --exp_id dp_eps1 --private --target_epsilon 1.0 --clip_norm 1.0 --full
```

## Output Structure

The pipeline creates the following directory structure:

```
{storage_dir}/trained_models/{exp_id}/
├── target                    # Target model
├── shadow_0                  # Shadow model 0
├── shadow_1                  # Shadow model 1
├── ...
└── shadow_256                 # Shadow model 256

{storage_dir}/lira_scores/
└── {exp_id}_target          # LiRA attack results (CSV)

{storage_dir}/scaled_logits_intermediate/
└── {exp_id}.pt              # Intermediate statistics for attack
```

## Examples

### Example 1: Quick Demo with Fewer Shadow Models

```bash
python run_attack_pipeline.py \
    --exp_id quick_demo \
    --n_shadows 16 \
    --full
```

### Example 2: Different Architecture

```bash
python run_attack_pipeline.py \
    --exp_id resnet_experiment \
    --arch rn-18 \
    --n_shadows 32 \
    --full
```

### Example 3: GPU Training

```bash
python run_attack_pipeline.py \
    --exp_id gpu_experiment \
    --gpu :0 \
    --full
```

### Example 4: Resume Interrupted Training

```bash
# Check what's already completed
python run_attack_pipeline.py --exp_id my_experiment --status

# Continue from where it left off
python run_attack_pipeline.py --exp_id my_experiment --full
```

### Example 5: Force Complete Retrain

```bash
python run_attack_pipeline.py \
    --exp_id my_experiment \
    --full \
    --force
```

### Example 6: Differential Privacy Training

```bash
# Full DP with ε=8.0 (moderate privacy)
python run_attack_pipeline.py \
    --exp_id dp_moderate \
    --private \
    --target_epsilon 8.0 \
    --clip_norm 1.0 \
    --full

# Strong privacy with ε=1.0
python run_attack_pipeline.py \
    --exp_id dp_strong \
    --private \
    --target_epsilon 1.0 \
    --clip_norm 0.5 \
    --full

# Gradient clipping only (no noise)
python run_attack_pipeline.py \
    --exp_id clipped_only \
    --clip_norm 1.0 \
    --full
```

### Example 7: Privacy Analysis Workflow

```bash
# Train baseline model (no privacy)
python run_attack_pipeline.py --exp_id baseline --full

# Train models with different privacy levels
python run_attack_pipeline.py --exp_id dp_eps50 --private --target_epsilon 50.0 --clip_norm 1.0 --full
python run_attack_pipeline.py --exp_id dp_eps8 --private --target_epsilon 8.0 --clip_norm 1.0 --full  
python run_attack_pipeline.py --exp_id dp_eps1 --private --target_epsilon 1.0 --clip_norm 1.0 --full

# Compare attack results across different privacy levels
# Results will be in: {storage_dir}/lira_scores/{exp_id}_target
```

## Expected Runtime

Approximate times on a modern GPU:

- **Target model training**: 2-4 hours (100 epochs)
- **64 Shadow models**: 8-16 hours (training in parallel chunks)
- **LiRA attack**: 30-60 minutes
- **Total pipeline**: 10-20 hours

**With Differential Privacy:**
- **DP training time**: 1.5-3x longer due to per-sample gradient computation
- **Memory usage**: Higher due to gradient tracking per sample
- **Total DP pipeline**: 15-40 hours (depending on DP configuration)

Times scale roughly linearly with the number of shadow models.

## Results Interpretation

After completion, the attack results are saved as a CSV file containing:

- `lira_score`: The LiRA attack score for each sample
- `target_trained_on`: Boolean indicating if sample was in target training set
- `og_idx`: Original dataset index

Higher LiRA scores indicate higher likelihood of membership in the training set.

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU training
2. **Disk space**: The pipeline requires ~10-50GB depending on model size
3. **Interrupted training**: Use `--status` to check progress and resume

### Resume After Interruption

The pipeline automatically skips completed components:

```bash
# This will skip any existing models and continue from where it left off
python run_attack_pipeline.py --exp_id my_experiment --full
```

### Clean Restart

```bash
# Force complete retrain
python run_attack_pipeline.py --exp_id my_experiment --full --force
```

## Prerequisites

- Python 3.8+
- PyTorch with CUDA support (recommended)
- Required packages (see `requirements.txt`)
- Properly configured `config.py` with data paths

**For Differential Privacy:**
- Opacus library (included in requirements.txt)
- CUDA-compatible GPU recommended (DP training is memory-intensive)
- Sufficient RAM/VRAM for per-sample gradient computation

## Files Generated

The pipeline generates several types of files:

1. **Model files**: Trained PyTorch models with weights and metadata
2. **Attack results**: CSV files with membership inference scores  
3. **Intermediate statistics**: Cached statistics for faster attack reruns
4. **Logs**: Training progress and attack execution logs



## References

[^1]: N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis, and F. Tramer,
"Membership inference attacks from first principles," in 2022 IEEE
Symposium on Security and Privacy (SP). IEEE, 2022, pp. 1897–
1914

[^2]: J. Ye, A. Maddi, S. K. Murakonda, V. Bindschaedler, and R. Shokri,
"Enhanced membership inference attacks against machine learning
models," in Proceedings of the 2022 ACM SIGSAC Conference on
Computer and Communications Security, 2022, pp. 3093–3106.

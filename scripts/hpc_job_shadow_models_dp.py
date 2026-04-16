import os

# Directory to save PBS scripts
output_dir = "/home/euodia/rds/home/pbs_jobs/shadow_models"
os.makedirs(output_dir, exist_ok=True)

# Model configuration table (from your image)
# Model configuration table (from your image)
models = [
    # Model,        Arch,         Batchsize, LR,     Weight Decay, Momentum, Epochs
    ("RN-18",       "rn-18",      256,       0.1,    "1e-5",       0.9,      200),
    ("RN-20",       "rn-20",      256,       0.1,    "1e-5",       0.9,      200),
    ("WRN28-2",     "wrn28-2",    256,       0.1,    "5e-4",       0.9,      200),
    ("WRN28-10",    "wrn28-10",   256,       0.1,    "5e-4",       0.9,      100),
    ("WRN40-4",     "wrn40-4",    256,       0.1,    "5e-4",       0.9,      100),
    ("DenseNet121", "densenet121",256,       0.1,  "5e-4",       0.9,      200),
    ("MobileNetv2", "mobilenetv2",256,       0.1,  "5e-4",       0.9,      200),
    ("VGG11",       "vgg11",      256,       0.01,   "5e-4",       0.9,      200),
    ("VGG16",       "vgg16",      256,       0.01,   "5e-4",       0.9,      200),
]

#MNIST
# models = [
#     # Model,        Arch,         Batchsize, LR,     Weight Decay, Momentum, Epochs
#     ("RN-18",       "rn-18",      256,       0.1,    "1e-5",       0.9,      50),
#     ("RN-20",       "rn-20",      256,       0.1,    "1e-5",       0.9,      50),
#     ("WRN28-2",     "wrn28-2",    256,       0.1,    "5e-4",       0.9,      50),
#     ("WRN28-10",    "wrn28-10",   256,       0.1,    "5e-4",       0.9,      50),
#     ("WRN40-4",     "wrn40-4",    256,       0.1,    "5e-4",       0.9,      50),
#     ("DenseNet121", "densenet121",256,       0.1,  "5e-4",       0.9,      50),
#     ("MobileNetv2", "mobilenetv2",256,       0.1,  "5e-4",       0.9,      50),
#     ("VGG11",       "vgg11",      256,       0.01,   "5e-4",       0.9,      50),
#     ("VGG16",       "vgg16",      256,       0.01,   "5e-4",       0.9,      50),
# ]


num_shadows = 64
chunk_size = 8
dataset = "CIFAR100"

pbs_template = """#!/bin/bash
#PBS -l select=1:ncpus=4:mem=16gb:ngpus=1
#PBS -l walltime=07:00:00

module load miniforge/3

eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate venv2

mkdir -p $TMPDIR/trained_models/
mkdir -p $TMPDIR/losses/

python3 $HOME/loss_traces/main.py --arch {arch} --gpu :0 --dataset {dataset} --seed 2546 --clip_norm {clip_norm} --noise_multiplier {noise_multiplier} --batchsize {batchsize} --lr {lr} --epochs {epochs} --checkpoint --augment --weight_decay {weight_decay} --momentum {momentum} --exp_id {exp_id} --shadow_count {num_shadows} --model_start {model_start} --model_stop {model_stop} --scheduler cosine

cp -r $TMPDIR/trained_models $HOME/trained_models
cp -r $TMPDIR/losses $HOME/losses
"""

clip_norm = [10, 20, 50]
noise_multiplier = [0.01, 0.1, 0.2, 0.5]
for cn in clip_norm:
    for nm in noise_multiplier:
        for model, arch, batchsize, lr, weight_decay, momentum, epochs in models:
            exp_id = f"{arch}_mdlvl_{dataset}_step_no_ffcv_dp_noise_{nm}_clip_{cn}"
            for chunk_start in range(0, num_shadows, chunk_size):
                chunk_stop = min(chunk_start + chunk_size, num_shadows)
                script_content = pbs_template.format(
                    arch=arch,
                    batchsize=batchsize,
                    lr=lr,
                    epochs=epochs,
                    weight_decay=weight_decay,
                    momentum=momentum,
                    exp_id=exp_id,
                    num_shadows=num_shadows,
                    model_start=chunk_start,
                    model_stop=chunk_stop,
                    dataset=dataset,
                    clip_norm=cn,
                    noise_multiplier=nm,
                )
                filename = f"hpc_job_{arch}_shadows_{chunk_start}_{chunk_stop}_{dataset}_dp_noise_{nm}_clip_{cn}.pbs"
                with open(os.path.join(output_dir, filename), "w") as f:
                    f.write(script_content)

print(f"Generated {len(models) * len(clip_norm) * len(noise_multiplier) * (num_shadows // chunk_size)} PBS job scripts in '{output_dir}/'")
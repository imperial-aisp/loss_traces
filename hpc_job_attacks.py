import os

# Directory to save PBS scripts
output_dir = f"/home/euodia/rds/home/pbs_jobs/attacks"
os.makedirs(output_dir, exist_ok=True)

archs = [
    "wrn28-2",
    "wrn28-10",
    "wrn40-4",
    "densenet121",
    "mobilenetv2",
    "vgg11",
    "vgg16",
    "rn-18",
    "rn-20",
]

attack_mappings = {
    "LiRA": "lira",
    "RMIA": "rmia_2.0_new",
    "AttackR": "attackr",
}

pbs_template = """#!/bin/bash
#PBS -l select=1:ncpus=4:mem=5gb:ngpus=1
#PBS -l walltime=00:20:00
#PBS -J 5-205:5

module load miniforge/3

eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate venv2

mkdir -p $HOME/logits_intermediate
mkdir -p $HOME/losses_intermediate
mkdir -p $HOME/scaled_logits_intermediate
mkdir -p $HOME/scaled_losses_intermediate
mkdir -p $HOME/{scores_dir}_scores

mkdir -p $TMPDIR/logits_intermediate/checkpoint_before_$PBS_ARRAY_INDEX/
mkdir -p $TMPDIR/losses_intermediate/checkpoint_before_$PBS_ARRAY_INDEX/
mkdir -p $TMPDIR/scaled_logits_intermediate/checkpoint_before_$PBS_ARRAY_INDEX/
mkdir -p $TMPDIR/scaled_losses_intermediate/checkpoint_before_$PBS_ARRAY_INDEX/
mkdir -p $TMPDIR/{scores_dir}_scores/checkpoint_before_$PBS_ARRAY_INDEX/

echo  --arch {arch} --attack {attack} --gpu :0 --dataset CIFAR10 --checkpoint $PBS_ARRAY_INDEX --exp_id {exp_id}

python3 $HOME/loss_traces/attacks.py --arch {arch} --attack {attack} --gpu :0 --dataset CIFAR10 --checkpoint $PBS_ARRAY_INDEX --exp_id {exp_id}


cp -r $TMPDIR/logits_intermediate/checkpoint_before_$PBS_ARRAY_INDEX $HOME/logits_intermediate/checkpoint_before_$PBS_ARRAY_INDEX
cp -r $TMPDIR/losses_intermediate/checkpoint_before_$PBS_ARRAY_INDEX $HOME/losses_intermediate/checkpoint_before_$PBS_ARRAY_INDEX
cp -r $TMPDIR/scaled_logits_intermediate/checkpoint_before_$PBS_ARRAY_INDEX $HOME/scaled_logits_intermediate/checkpoint_before_$PBS_ARRAY_INDEX
cp -r $TMPDIR/scaled_losses_intermediate/checkpoint_before_$PBS_ARRAY_INDEX $HOME/scaled_losses_intermediate/checkpoint_before_$PBS_ARRAY_INDEX
cp -r $TMPDIR/{scores_dir}_scores/checkpoint_before_$PBS_ARRAY_INDEX $HOME/{scores_dir}_scores/checkpoint_before_$PBS_ARRAY_INDEX
"""

for arch in archs:

    for attack in ["LiRA"]:
        # for checkpoint in range(0, 205, 5):
        exp_id = f"{arch}_mdlvl_CIFAR10_step_no_ffcv"
        script_content = pbs_template.format(
            arch=arch,
            attack=attack,
            exp_id=exp_id,
            scores_dir=attack_mappings[attack]
            )
        filename = f"hpc_job_{exp_id}_{attack}.pbs"
        with open(os.path.join(output_dir, filename), "w") as f:
            f.write(script_content)

print(f"Generated {len(archs)} PBS job scripts in '{output_dir}/'")
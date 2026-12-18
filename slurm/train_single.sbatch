#!/bin/bash

# ===================== ESSENTIAL FLAGS =====================
#SBATCH --job-name=lerobot_train                # Override per run with: sbatch --job-name=...
#SBATCH --partition=gpu-highvram                # Standard non-preemptible GPU queue
#SBATCH --nodes=1                               # Single-node training
#SBATCH --ntasks=1                              # Single Python process
#SBATCH --cpus-per-task=8                       # Match > num_workers (8 CPUs for 6 workers)
#SBATCH --mem=48G                               # Host CPU RAM (not GPU VRAM); tune via `seff`
#SBATCH --time=08:00:00                         # Wall-clock limit (D-HH:MM:SS)
#SBATCH --output=/work/pi_sup_umass_edu/%u/logs/%x_%j.out
#SBATCH --error=/work/pi_sup_umass_edu/%u/logs/%x_%j.err

# ===================== GPU SELECTION =======================
#SBATCH --gpus=1                                # Or override with: --gpus=a100:1 / --gpus=l40s:1
#SBATCH --constraint="bf16&vram40"             # Ampere+ (for cu128) with >=40GB VRAM

# ===================== OPTIONAL FLAGS ======================
# Uncomment defaults you always want, or pass them on the `sbatch` command line:
##SBATCH --qos=short                            # Priority boost (STRICTLY <= 4 hours)
##SBATCH --qos=long                             # Required on `gpu` for jobs > 48 hours
##SBATCH --mail-type=FAIL,END,TIME_LIMIT_80     # Email on failure, completion, or 80% time used
##SBATCH --mail-user=moke@umass.edu             # Optional; Unity defaults to your account email
##SBATCH --requeue                              # Only on gpu-preempt IF passing --resume=true
##SBATCH --account=pi_sup_umass_edu             # Only needed if you belong to multiple PI groups

set -euo pipefail

# 1. Load environment variables
source "$HOME/unity_env.sh"

# 2. Log job metadata
echo "Job ID: $SLURM_JOB_ID | Name: $SLURM_JOB_NAME | Node: $(hostname -f) | Start: $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 3. Enter reference project directory
cd "$WORK_DIR/workspace/mobileai-lerobot"

# 4. Build training command
if [[ " $* " == *" --resume=true "* || " $* " == *" --resume true "* ]]; then
  # Resume runs read dataset/output paths from train_config.json
  CMD=(uv run --no-sync lerobot-train "$@")
else
  # Verify ds_name and pol_name were exported before sbatch
  if [ -z "${ds_name:-}" ] || [ -z "${pol_name:-}" ]; then
    echo "Error: Export ds_name and pol_name before calling sbatch." >&2
    echo "Example: export ds_name=my_dataset pol_name=my_policy && sbatch --job-name=\$pol_name slurm/train_single.sbatch --policy.type=diffusion" >&2
    exit 1
  fi

  # Resolve HF username
  HF_USER=$(uv run --no-sync hf auth whoami --format quiet)
  if [ -z "$HF_USER" ]; then
    echo "Error: Could not resolve HF_USER. Run 'uv run --no-sync hf auth login' first." >&2
    exit 1
  fi

  CMD=(
    uv run --no-sync lerobot-train
    --dataset.repo_id="${HF_USER}/${ds_name}"
    --output_dir="outputs/train/${pol_name}"
    --job_name="${pol_name}"
    --policy.device=cuda
    --num_workers=6
    --wandb.enable=false
    --policy.push_to_hub=false
    "$@"
  )
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

echo "Finished: $(date)"
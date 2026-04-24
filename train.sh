#!/usr/bin/env bash
#SBATCH -J pickcube-rgb
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --output=/home/rakasheh/rgb_pick_cube/forewarn/slurm_logs/%x_%j.out
#SBATCH --error=/home/rakasheh/rgb_pick_cube/forewarn/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== JOB START $(date) ====="
echo "Job ID: ${SLURM_JOB_ID:-N/A}"

source /home/rakasheh/miniconda3/etc/profile.d/conda.sh
conda activate dreamer-gemma

cd /home/rakasheh/rgb_pick_cube/forewarn/vlm/gemma4
bash run_exp_pickcube_gemma4.sh

echo "===== JOB END $(date) ====="


#!/usr/bin/env bash
#
#SBATCH -J stackcube-no-rgb
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@60
#SBATCH --output=/home/rakasheh/forewarn/slurm_logs/%x_%j.out
#SBATCH --error=/home/rakasheh/forewarn/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== JOB START $(date) ====="
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Running on: $(hostname)"

echo "Allocated GPUs:"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not available"
fi


source /home/rakasheh/miniconda3/etc/profile.d/conda.sh
conda activate dreamer

echo "===== PYTHON DEBUG INFO ====="
python -c "import sys; print('Python executable:', sys.executable); print('Python version:', sys.version)"
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

FOREWARN_ROOT="/home/rakasheh/forewarn"
LLAMA_RECIPES_ROOT="${FOREWARN_ROOT}/vlm/llama-recipes"
LAUNCHER="${LLAMA_RECIPES_ROOT}/run_exp_stackcube_wm_latent.sh"

# Validate expected paths before launching
for p in "${FOREWARN_ROOT}" "${LLAMA_RECIPES_ROOT}" "${LAUNCHER}"; do
  echo "Path exists? ${p} -> $( [ -e "$p" ] && echo YES || echo NO )"
done

cd "${LLAMA_RECIPES_ROOT}"
bash "${LAUNCHER}"

echo "===== JOB END $(date) ====="


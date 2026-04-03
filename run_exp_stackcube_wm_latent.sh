#!/usr/bin/env bash
set -euo pipefail

# Example server-side training launch for custom StackCube WM-latent dataset.
# Update these paths before running.
DATA_PATH="/home/rakasheh/master/cassandra/maniskill/data"
MODEL_PATH="/path/to/local/mllama/Llama-3.2-11B-Vision-Instruct"
PEFT_OUT="/path/to/output/stackcube_ckpt"
WM_CONFIG_PATH="/home/rakasheh/master/cassandra/safety/forewarn/configs/wm_example_config_48d_state_only.yaml"

python src/llama_recipes/finetuning_wm.py \
  --dataset custom_dataset \
  --custom_dataset.file /home/rakasheh/master/cassandra/safety/forewarn/vlm/llama-recipes/recipes/quickstart/finetuning/datasets/stackcube_wm_latent.py \
  --custom_dataset.data_path "${DATA_PATH}" \
  --custom_dataset.train_split train \
  --custom_dataset.test_split test \
  --custom_dataset.answer_type open-word \
  --custom_dataset.num_images 16 \
  --custom_dataset.sample_size 16 \
  --custom_dataset.num_history_images 1 \
  --custom_dataset.imagined_steps 63 \
  --custom_dataset.latent_mode all \
  --custom_dataset.start_index 0 \
  --model_name "${MODEL_PATH}" \
  --output_dir "${PEFT_OUT}" \
  --use_wm True \
  --wm_config_path "${WM_CONFIG_PATH}" \
  --batch_size_training 2 \
  --num_epochs 1

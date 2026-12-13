#!/bin/bash
#SBATCH --job-name=rob_judge
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --account=gisr122612
#SBATCH --output=logs/rob_%x_%j.out
#SBATCH --error=logs/rob_%x_%j.err
#
# Robustness check: ONE judge model over all robustness inputs (Gemini, Claude,
# GPT-5), model loaded once. MODEL is passed with --export=ALL,MODEL=<name>.
# --gpus / --cpus-per-task / --time are overridden by launch_robustness.sh.
set -euo pipefail
echo "=== Robustness run started $(date) MODEL=${MODEL} ==="

module purge
module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source "$HOME/venvs/judge_pipeline/bin/activate"
cd "$HOME/snellius_pipeline"

ROB=/scratch-shared/egatein/robustness
export HF_HOME=/scratch-shared/egatein/hf_cache
export HF_TOKEN=$(cat ~/.cache/huggingface/token 2>/dev/null || echo "")
export HF_HUB_OFFLINE=1   # models are pre-downloaded; never download on GPU time

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m src.run_judge_vllm --model "${MODEL}" \
    --input-root  "$ROB/judge_inputs" \
    --output-root "$ROB/judge_outputs"

mkdir -p "$ROB/results"
python -m src.compute_metrics --input-dir "$ROB/judge_outputs" \
    --output "$ROB/results/metrics_${MODEL}.json" || true

echo "=== Robustness run finished $(date) ==="

#!/bin/bash
#SBATCH --job-name=rob_download
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --account=gisr122612
#SBATCH --output=logs/rob_download_%j.out
#SBATCH --error=logs/rob_download_%j.err
#
# Pre-download judge weights into the HF cache on a cheap CPU node, so GPU jobs
# don't pay for downloading. Pass the models with --export=ALL,MODELS="a b c"
# (names from configs/config.py), or leave MODELS empty for all 24.
set -uo pipefail
module purge
module load 2024
module load Python/3.12.3-GCCcore-13.3.0
source "$HOME/venvs/judge_pipeline/bin/activate"
cd "$HOME/snellius_pipeline"
export HF_HOME=/scratch-shared/egatein/hf_cache
export HF_TOKEN=$(cat ~/.cache/huggingface/token 2>/dev/null || echo "")
export HF_HUB_ENABLE_HF_TRANSFER=0

python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
from configs.config import JUDGE_MODELS as J
names = os.environ.get("MODELS", "").split() or list(J)
for m in names:
    t = time.time()
    try:
        snapshot_download(J[m]["hf_id"],
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt",
                                          "*.py", "*.tiktoken", "*.jinja", "tokenizer*"])
        print(f"OK   {m:18s} {time.time()-t:6.0f}s", flush=True)
    except Exception as e:
        print(f"FAIL {m:18s} {type(e).__name__}: {e}", flush=True)
PY
du -sh "$HF_HOME"

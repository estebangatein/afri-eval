#!/bin/bash
# Submit robustness judge jobs. Usage:
#   bash launch_robustness.sh qwen-2.5-7b                 # one judge (pilot)
#   bash launch_robustness.sh "llama-3.1-8b gemma-3-12b-it"
#   bash launch_robustness.sh ALL                         # all 24 judges
#   bash launch_robustness.sh NO_REASONING                # all except QwQ / DeepSeek-R1
set -euo pipefail
SEL="${1:?give a model name, a quoted list, ALL or NO_REASONING}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/snellius_pipeline"
mkdir -p logs

case "$SEL" in
  ALL)          MODELS=$(python -c "from configs.config import JUDGE_MODELS as J; print(' '.join(J))");;
  NO_REASONING) MODELS=$(python -c "from configs.config import JUDGE_MODELS as J; print(' '.join(m for m,c in J.items() if not c.get('reasoning')))");;
  *)            MODELS="$SEL";;
esac

for MODEL in $MODELS; do
    read GPUS REASON < <(python -c "from configs.config import JUDGE_MODELS as J; c=J['$MODEL']; print(c['tp_size'], c.get('reasoning', False))") \
        || { echo "unknown model $MODEL, skipped"; continue; }
    HFID=$(python -c "from configs.config import JUDGE_MODELS as J; print(J['$MODEL']['hf_id'])")
    if [ ! -d "/scratch-shared/egatein/hf_cache/hub/models--${HFID//\//--}/snapshots" ]; then
        echo "SKIP $MODEL: not downloaded yet (run download_models.sbatch first)"; continue; fi
    # ~3,400 records per judge (about 5% of the original run) + model loading.
    if [ "$REASON" == "True" ]; then WALL=03:00:00; else
        case "$GPUS" in 1) WALL=00:45:00;; *) WALL=01:15:00;; esac; fi
    case "$GPUS" in 1) CPUS=16;; 2) CPUS=32;; *) CPUS=64;; esac
    JID=$(sbatch --parsable --job-name="rob_${MODEL}" --gpus=$GPUS --cpus-per-task=$CPUS \
          --time=$WALL --export=ALL,MODEL=$MODEL "$HERE/judge_robustness.sbatch")
    echo "Submitted $MODEL: job $JID (gpus=$GPUS, time=$WALL)"
    sleep 2
done
echo "Track with: squeue -u \$USER"

#!/bin/bash
# Copy the judge data from the cluster into the anonymous release repo,
# compress it, scrub it, and push it in chunks (GitHub refuses pushes > 2 GB
# and files > 100 MB).
#
#   bash add_snellius_data.sh --check     # only shows what it found and the sizes
#   bash add_snellius_data.sh             # does everything
#
# Edit the four *_SRC paths below if --check says a folder is MISSING.

set -euo pipefail

# ---------- where the data lives on the cluster (edit if needed) ----------
MAIN_OUT_SRC="/scratch-shared/$USER/judge_outputs"           # main study verdicts
MAIN_IN_SRC="/scratch-shared/$USER/judge_inputs"             # prompts sent to judges (optional)
RESULTS_SRC="/scratch-shared/$USER/results"                  # metrics_*.json, master_summary.csv
ROB_OUT_SRC="$HOME/robustness_results/judge_outputs"         # robustness verdicts
# ---------------------------------------------------------------------------

REPO_URL="${REPO_URL:-https://github.com/estebangatein/llm-judge-african-langs.git}"
WORK="${WORK:-$HOME/anon_release}"
TOOLS="$(cd "$(dirname "$0")" && pwd)"

size() { [ -d "$1" ] && du -sh "$1" 2>/dev/null | cut -f1 || echo "MISSING"; }

echo "== What I found =="
printf "  %-28s %-8s %s\n" "main judge outputs" "$(size "$MAIN_OUT_SRC")" "$MAIN_OUT_SRC"
printf "  %-28s %-8s %s\n" "main judge inputs (optional)" "$(size "$MAIN_IN_SRC")" "$MAIN_IN_SRC"
printf "  %-28s %-8s %s\n" "results / metrics" "$(size "$RESULTS_SRC")" "$RESULTS_SRC"
printf "  %-28s %-8s %s\n" "robustness judge outputs" "$(size "$ROB_OUT_SRC")" "$ROB_OUT_SRC"
echo "  (sizes are before compression; JSONL usually shrinks 5-10x with gzip)"

if [ "${1:-}" = "--check" ]; then
    echo
    echo "Other places that might hold judge outputs (first 20):"
    find "$HOME" /scratch-shared/"$USER" /projects 2>/dev/null -maxdepth 4 -type d \
         \( -name judge_outputs -o -name results -o -name judge_inputs \) 2>/dev/null | head -20
    exit 0
fi

# ---------- 1. clone the (private) release repo ----------
if [ ! -d "$WORK/.git" ]; then
    git clone "$REPO_URL" "$WORK"
fi
cd "$WORK"
git config user.name  "Anonymous"
git config user.email "anonymous@example.com"
git pull --ff-only

# ---------- 2. copy + gzip ----------
copy_gz() {   # $1 = source dir, $2 = destination dir inside the repo
    local src="$1" dst="$2"
    if [ ! -d "$src" ]; then echo "skip (missing): $src"; return; fi
    echo "copying $src -> $dst"
    mkdir -p "$dst"
    cp -a "$src"/. "$dst"/
    find "$dst" \( -name '__pycache__' -o -name '.ipynb_checkpoints' \) -prune -exec rm -rf {} +
    find "$dst" -type f \( -name '*.jsonl' -o -name '*.json' -o -name '*.csv' \) -size +1M -print0 \
        | xargs -0 -r gzip -f -9
}
copy_gz "$MAIN_OUT_SRC" data/judge_outputs
copy_gz "$MAIN_IN_SRC"  data/judge_inputs
copy_gz "$RESULTS_SRC"  data/results
copy_gz "$ROB_OUT_SRC"  data/robustness_judge_outputs

# ---------- 3. scrub identifying strings and audit ----------
python3 "$TOOLS/anonymize.py" "$WORK" || {
    echo; echo "STOP: identifying terms remain (listed above). Nothing was pushed."
    echo "Send the list above to Claude in the project thread."; exit 1; }

# ---------- 4. refuse files over 95 MB ----------
BIG=$(find data -type f -size +95M)
if [ -n "$BIG" ]; then
    echo "STOP: these files are over GitHub's 100 MB limit:"; echo "$BIG"; exit 1
fi

# ---------- 5. commit and push one folder at a time (keeps each push small) ----------
for top in data/results data/robustness_judge_outputs data/judge_inputs data/judge_outputs; do
    [ -d "$top" ] || continue
    for d in "$top"/*/ "$top"; do
        [ -e "$d" ] || continue
        git add "$d"
        if ! git diff --cached --quiet; then
            git commit -q -m "Add $(echo "$d" | sed 's:/*$::')"
            echo "pushing $d ($(du -sh "$d" | cut -f1))"
            git push -q origin main
        fi
    done
done

echo
echo "DONE. Repo size on disk: $(du -sh --exclude=.git . | cut -f1)"
echo "Open https://github.com/estebangatein/llm-judge-african-langs to check the data/ folder."

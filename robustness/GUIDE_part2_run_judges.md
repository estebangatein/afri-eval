# Part 2 — Run the judges on Snellius (robustness check)

What this part does: the judges score **Gemini, Claude and GPT-5 on the same items**, in one
job per judge (each model is loaded once). It uses your existing pipeline code in
`~/snellius_pipeline` **unchanged**. The new scripts live in `robustness/scripts/` of the
repo and only point that pipeline at the new items.

Per judge: **3,400 judge calls** (S3 on 5 datasets × Gemini and Claude, plus AfriXNLI × GPT-5;
S2 gold + S2_model on MAFAND-MT and XLSum). That's about 5% of your original run. From your
old logs, a 1-GPU judge needs roughly 5–10 minutes plus model loading.

> All commands run on Snellius (`ssh egatein@doornode.hpcv.surf.nl`). Paste the output of
> each **check** step in the project thread before moving on.

---

## Step A — Get the scripts and check the environment (5 min)

```bash
cd ~/claude_robustness/repo_tmp
git fetch origin claude/project-thread-x368xc
git checkout claude/project-thread-x368xc
git pull                      # token as password, if asked
ls robustness/scripts         # prepare_robustness.py  judge_robustness.sbatch  launch_robustness.sh  download_models.sbatch

module purge; module load 2024; module load Python/3.12.3-GCCcore-13.3.0
source ~/venvs/judge_pipeline/bin/activate
python -c "import vllm, transformers, huggingface_hub; print(vllm.__version__, transformers.__version__)"
ls -la ~/.cache/huggingface/token
ls ~/snellius_pipeline/src ~/snellius_pipeline/configs
myquota
ls /scratch-shared/egatein/
```

**Check:** paste the output. Here is what we need to see:
- vLLM imports. **Don't reinstall anything**, even though `requirements_snellius.txt` says
  `vllm==0.6.6`. Your old runs used Gemma-3 and Llama-4, which need a newer vLLM, so
  the venv already has a version that works.
- The HF token file exists, so the gated models (Llama, Gemma, Mixtral, Aya) can download.
- `myquota` shows enough free space on scratch-shared for the model weights.
  All 24 judges together are about 2 TB.

---

## Step B — Build the judge inputs (1 min, login node)

```bash
python ~/claude_robustness/repo_tmp/robustness/scripts/prepare_robustness.py \
    --pipeline ~/snellius_pipeline \
    --run ~/claude_robustness/repo_tmp/robustness/run1 \
    --out /scratch-shared/egatein/robustness/judge_inputs
```

**Check:** the last line says `Total: 3400 judge input records`. The folders are named like
`AfriXNLI@claude/scenario_3/`. Every system gets the same A/B position for the same item,
so position bias cancels out in the Gemini-vs-Claude comparison.

---

## Step C — Pilot: download and run ONE small judge

Downloading runs on the cheap CPU `staging` partition, so GPU time isn't spent downloading.
**Run these lines one at a time, not as one pasted block.** Wait for each `squeue` to come back empty
before going on. (If `cat` seems frozen, press Ctrl+C: the log file didn't exist yet.)
The launcher skips any model that isn't downloaded yet.

```bash
cd ~/snellius_pipeline
S=~/claude_robustness/repo_tmp/robustness/scripts
sbatch --export=ALL,MODELS="qwen-2.5-7b" $S/download_models.sbatch
squeue -u $USER                                    # wait until it disappears
cat $(ls -t logs/rob_download_*.out | head -1)     # expect: OK   qwen-2.5-7b

bash $S/launch_robustness.sh qwen-2.5-7b
squeue -u $USER                                    # wait until it disappears
tail -5 $(ls -t logs/rob_rob_qwen-2.5-7b_*.out | head -1)
sacct -u $USER -S today --format=JobName%25,Elapsed,State,AllocTRES%40
accinfo | grep -i "used\|remaining"
```

**Check:** paste these. The log should end with
`Done: 3400 records processed, ... skipped` and `Robustness run finished`. From the
elapsed time and the budget change we'll decide on the judge set before spending more.

---

## Step D — All judges (after the pilot looks good)

Recommended: **all 24 judges**, so the robustness check covers the same judge pool as the
paper. If the pilot shows the budget is tight, use `NO_REASONING` instead. That drops QwQ
and the four DeepSeek-R1 models, which were over half of the original cost.

```bash
cd ~/snellius_pipeline
S=~/claude_robustness/repo_tmp/robustness/scripts
sbatch $S/download_models.sbatch            # all 24 models (several hours, CPU only)
# when it's finished, check that every line says OK:
grep -c "^OK" $(ls -t logs/rob_download_*.out | head -1)     # expect 24
grep "^FAIL" $(ls -t logs/rob_download_*.out | head -1)      # expect nothing

bash $S/launch_robustness.sh ALL            # or NO_REASONING
```

A failed download is usually a gated model whose licence you haven't accepted on huggingface.co
under your account. Accept it there and resubmit with `--export=ALL,MODELS="<name>"`.

Monitor with `squeue -u $USER`. If a job fails, look at `logs/rob_rob_<model>_<jobid>.err`
and paste the last lines in the thread.

---

## Step E — Save the results out of scratch (scratch deletes files after 14 days)

```bash
mkdir -p ~/robustness_results
rsync -a /scratch-shared/egatein/robustness/judge_outputs /scratch-shared/egatein/robustness/results ~/robustness_results/
du -sh ~/robustness_results
```

Then push the outputs to GitHub so they can be analysed (Part 3: notebook and paper update):

```bash
cd ~/claude_robustness/repo_tmp
mkdir -p robustness/judge_outputs
rsync -a ~/robustness_results/ robustness/judge_outputs/
git add robustness/judge_outputs && git commit -m "Robustness check: judge outputs" && git push
```

# Robustness check: a second evaluated system

Tests whether the paper's findings are specific to `gemini-2.5-pro` by judging
Claude Sonnet 5.5 outputs (and AfroBench's GPT-5 outputs for AfriXNLI) on the
same 1,000 AfroBench items with all 24 judges.

| Folder | Contents |
|---|---|
| `scripts/` | Item selection and chat batching (`make_batches.py`, `rebatch.py`), reply import (`import_replies.py`), judge-input builder (`prepare_robustness.py`) and Snellius jobs (`download_models.sbatch`, `judge_robustness.sbatch`, `launch_robustness.sh`) |
| `run1/` | Selected items, the 24 chat batches, Claude's raw replies, AfroBench-format CSVs per system (`systems/`), and `GENERATION_NOTES.md` (how the Claude outputs were produced) |
| `analysis/` | `robustness_analysis.ipynb` (results, figures, tables) and the draft paper text |

Guides: `scripts/GUIDE_part1_generate_claude_data.md` and `GUIDE_part2_run_judges.md`.
The main pipeline in `snellius_pipeline/` is used unchanged.

Judge outputs (24 judges x 3,400 verdicts, about 290 MB) are not in the repo. They are kept on Snellius in
`~/robustness_results/`. To rerun the notebook, copy them to `robustness/judge_outputs/` (git-ignored).

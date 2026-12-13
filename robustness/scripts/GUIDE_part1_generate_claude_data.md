# Part 1 — Generate the Claude outputs (robustness check)

Goal: get Claude's answers to **1,000 AfroBench items**, using the **exact AfroBench
prompts**, saved in the **same CSV format** as the Gemini files, so the Snellius
pipeline can judge them unchanged in Part 2.

**Design (agreed)**

| | |
|---|---|
| Datasets | AfriXNLI, AfriMGSM, XLSum (judges preferred Gemini) · MAFAND-MT (Gemini ≈ human) · AfriSenti (judges preferred human) |
| Languages | Amharic, Hausa, Igbo, Swahili (the only 4 shared by all five datasets) |
| Items | 50 per dataset × language = **1,000** total, fixed seed (2026) |
| Pairing | The same 1,000 items are taken from the Gemini files too, so judges score Gemini and Claude on identical inputs in one run |
| Bonus, no extra work | AfroBench's own GPT-5 outputs for AfriXNLI and AfriMGSM (in `~/afrobench_data/openai`) are copied for the same items, so you get a third system there for free |
| Scenarios in Part 2 | S3 pairwise on all five datasets + S2 / S2_model on MAFAND-MT and XLSum. S1 is skipped (too few "wrong" Claude items per cell to analyse) |

Files in this folder:

- `make_batches.py`: picks the items and writes ready-to-paste chat batches
- `import_replies.py`: checks your saved replies and builds the Claude CSVs
- this guide

Both scripts only use the Python standard library.

---

## Step 0 — Set up Claude.ai once, before the first batch (5 min)

These keep the conditions the same across all batches. You report them in the paper.

1. **Choose one model and use it for every batch.** Write down the exact name shown in the
   model picker (for example "Claude Sonnet 4.5") and the date you start. Don't switch
   models halfway through.
2. In Settings, **turn off memory / "reference past chats"**, and remove any
   **custom instructions or styles** (Settings → Profile / Styles).
3. In each chat, **leave web search and extended thinking off**. Keep them off for every batch.
4. **Don't use a Project.** Use ordinary new chats, so no files or project
   instructions leak in.

---

## Step 1 — Put the scripts on Snellius (2 min)

Download the `claude_robustness` folder from this project to your laptop. Then, from your laptop:

```bash
scp -r claude_robustness egatein@snellius.surf.nl:~/
```

---

## Step 2 — Build the selection and the batches on Snellius (1 min)

```bash
ssh egatein@snellius.surf.nl
module purge; module load 2024; module load Python/3.12.3-GCCcore-13.3.0
cd ~/claude_robustness
python3 make_batches.py --afrobench-data ~/afrobench_data --out ~/claude_robustness/run1
```

Expected output: `Selected 1000 items`, about `72 chat batches`, and 200 items per dataset.

- If it prints a **PROBLEMS** block, **stop and paste it to Claude in the project thread**
  before generating anything. For example: a missing language file, duplicate indices, or
  GPT-5 prompts that differ from Gemini's.
- The script refuses to overwrite an existing `run1/selection.csv`, so a finished
  selection can never be replaced by accident.

What it created in `~/claude_robustness/run1/` (your home folder is permanent, unlike scratch):

```
selection.csv            the 1,000 items (id, dataset, language, index, prompt, gold)
batches/                 batch_001_afrixnli_amh.txt ... batch_072_xlsum_swahili.txt
batches_manifest.csv     which item ids are in which batch
replies/                 empty — you fill this
systems/gemini/...       Gemini rows for the same 1,000 items
systems/gpt-5/...        GPT-5 rows for the same AfriXNLI/AfriMGSM items
```

Batch sizes: AfriXNLI/AfriSenti 25 items, MAFAND-MT 20, AfriMGSM 15 (long
reasoning answers), XLSum 8 (long articles).

---

## Step 3 — Copy the run folder to your laptop (1 min)

From your laptop:

```bash
scp -r egatein@snellius.surf.nl:~/claude_robustness/run1 ~/claude_robustness/
```

---

## Step 4 — Generate, one batch per new chat (the long part)

Repeat for every file in `run1/batches/`, in order:

1. Open **a new chat** in Claude.ai (same model as Step 0).
2. Open the batch file, e.g. `batch_001_afrixnli_amh.txt`, select **everything**
   (Ctrl/Cmd+A), copy, paste it into the chat and send. Don't add or change anything.
   The file already contains the instructions and the exact AfroBench prompts.
3. Claude answers with blocks like:
   ```
   ### RESPONSE afrixnli_amh_17
   contradiction
   ### END
   ```
   If the answer stops before the last task, type `continue` in the **same** chat.
4. Copy Claude's **whole** reply into a plain-text file with the **same name** as the
   batch, in `run1/replies/`. For example: `run1/replies/batch_001_afrixnli_amh.txt`.
   If you had to type `continue`, paste the parts one after another into the same file.
   Extra text around the blocks is fine; only the `### RESPONSE … ### END` blocks are read.
   (Copying with the copy button under Claude's message keeps the formatting intact.)
5. Every 5–10 batches, check your progress (Python 3 on your laptop, or on Snellius after
   copying the replies there):
   ```bash
   python3 import_replies.py --run ~/claude_robustness/run1 --check
   ```
   It prints `Batches complete: X/72` and lists any batch with missing, extra or empty
   answers. **Redo a problem batch in a new chat** and overwrite its reply file.
   Never patch answers by hand.

Tips

- Claude.ai has usage limits per few hours, so spread the 72 chats over several sessions or days.
  That's fine because every batch is independent.
- If Claude refuses or comments instead of answering a task, keep the reply as it is. That's
  the model's genuine output, the same way AfroBench kept Gemini's. The check only flags
  *missing* blocks.
- Keep a short log (date, batch range, model name). You need it for the paper.

---

## Step 5 — Build the Claude CSVs and put them on Snellius (2 min)

When `--check` shows `72/72` and no problems:

```bash
python3 import_replies.py --run ~/claude_robustness/run1 --model-name claude-<model-as-in-step-0>
# e.g. --model-name claude-sonnet-4-5
```

This writes `run1/systems/claude/afrobench/<dataset>/<model-name>/<dataset>_<lang>_results.csv`
with the same columns as the Gemini files: `index`, `prompt_no`, `prompt` and `target`
are copied from AfroBench, and `raw_output` holds Claude's answer. Then copy the run
back to Snellius (from your laptop):

```bash
scp -r ~/claude_robustness/run1/replies ~/claude_robustness/run1/systems \
    egatein@snellius.surf.nl:~/claude_robustness/run1/
```

Paste the final `import_replies.py` output to Claude in the project thread. Part 2
(rebuilding the environment on Snellius, choosing judges within your budget, and running
them) starts from there.

---

## What to report in the paper (collect it while you go)

- The model name and version as shown in Claude.ai, plus the generation dates
- That outputs were obtained in the Claude.ai chat interface (default sampling settings),
  with no web search, extended thinking, memory or custom instructions
- That prompts were AfroBench's exact prompts (same `prompt_no` template as the Gemini run),
  sent in batches of 8–25 independent items per fresh conversation, each with an instruction
  to answer every item as if it were the only one. Name this as a limitation: batching is
  a deviation from one prompt per call
- The sample: 50 items × 4 languages × 5 datasets = 1,000, seed 2026, the same items
  for Gemini and Claude (and GPT-5 for AfriXNLI and AfriMGSM)

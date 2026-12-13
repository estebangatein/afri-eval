# Generation notes (for the paper's method section)

- Model: Claude Sonnet 5.5, Claude.ai chat interface, default sampling, no web search,
  no extended thinking, no memory or custom instructions. Generated 2026-11-29 onward.
- Prompts: AfroBench's exact `prompt` text, same template as the Gemini run
  (template 3 for AfriXNLI, AfriSenti, MAFAND-MT, XLSum; template 5 for AfriMGSM).
- Sample: 50 items x 4 languages (amh, hau, ibo, swa) x 5 datasets = 1,000, seed 2026.
  The same items are used for Gemini (re-judged) and, for AfriXNLI only, AfroBench's GPT-5 outputs.
  GPT-5 was excluded for AfriMGSM: AfroBench used a different prompt template for it (direct answer vs step-by-step).
- Batching: several independent items per fresh conversation, each wrapped in ID markers.
  - Batches 01-08 (AfriXNLI and AfriSenti at 100 items, MAFAND-MT at 50): header v1.
  - Batches 09-24 (AfriMGSM and XLSum, 25 items each): header v2, which explicitly asks
    for the same language, detail and length as a stand-alone prompt.
  - Why v2: a pilot showed that under v1 Claude answered AfriMGSM-Hausa in English with
    terse steps, while the same prompt sent alone was answered in Hausa with full steps.
    The v1 AfriMGSM replies were discarded. Labels and translations (batches 01-08) are
    format-constrained by the prompt and were not affected.
- Check after import (all 1,000 items answered, all labels valid, no English in AfriMGSM/XLSum):
  - Claude's answers are shorter than Gemini's on the open-ended tasks: AfriMGSM about 190 vs
    760 characters on average, XLSum about 215 vs 450. Translations and labels have the same length.
    A solo pilot item (afrimgsm_hau_133) was about 2.5x longer than its batched answer, so part of
    this is a batching effect. Report it, and consider it when interpreting S3 on AfriMGSM/XLSum
    (judges can prefer longer answers).
  - AfriMGSM final-answer accuracy (rough regex check): Claude 184/200 vs Gemini exact_match 154/200
    on the same items.

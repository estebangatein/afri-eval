#!/usr/bin/env python3
"""
Part 2, step B: build judge inputs for the robustness check.

Re-uses snellius_pipeline/src/prepare_data.py unchanged (same judge prompts,
same A/B randomisation, same JSONL format). It only points it at the
robustness items and writes one input folder per dataset AND system:

    <out>/<Dataset>@<system>/scenario_3/<lang>.jsonl         (all 5 datasets)
    <out>/<Dataset>@<system>/scenario_2_model/<lang>.jsonl   (MAFAND-MT, XLSum)
    <out>/<Dataset>@gemini/scenario_2/<lang>.jsonl           (gold reference, once)

so ONE judge job (model loaded once) covers Gemini, Claude and GPT-5.
Systems: gemini (gemini-2.5-pro), claude (Claude Sonnet 5.5), gpt-5 (AfriXNLI only).

The random seed is reset to 42 before each dataset x scenario x system, so the
same item gets the same A/B position for every system (position is controlled
in the Gemini-vs-Claude comparison).

Usage (login node, < 1 minute):
    python prepare_robustness.py \
        --pipeline ~/snellius_pipeline \
        --run ~/claude_robustness/repo_tmp/robustness/run1 \
        --out /scratch-shared/egatein/robustness/judge_inputs
"""
import argparse
import json
import random
import sys
from pathlib import Path

SYSTEMS = {  # folder under run/systems -> label stored in meta.evaluated_model
    "gemini": "gemini-2.5-pro",
    "claude": "claude-sonnet-5-5",
    "gpt-5": "gpt-5-2025-08-07",
}
DATASETS = ["AfriXNLI", "AfriSenti", "MAFAND-MT", "AfriMGSM", "XLSum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pipeline = Path(args.pipeline).expanduser().resolve()
    run = Path(args.run).expanduser().resolve()
    out = Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; choose a new --out folder.")
    sys.path.insert(0, str(pipeline))
    import src.prepare_data as P  # noqa: E402

    P.JUDGE_INPUTS = out
    grand = 0
    for system, label in SYSTEMS.items():
        P.AFROBENCH_DATA = run / "systems" / system
        for ds in DATASETS:
            cfg = P.DATASETS[ds]
            if not P.find_lang_csvs(cfg["afrobench_key"]):
                print(f"  ({ds}@{system}: no files, skipped)")
                continue
            name = f"{ds}@{system}"
            jobs = [("scenario_3", lambda: P.build_scenario_3(name, cfg, 10**6))]
            if 2 in cfg["scenarios"]:
                jobs.append(("scenario_2_model",
                             lambda: P._build_scenario_2_generic(name, cfg, 10**6, "model")))
                if system == "gemini":  # gold reference rating: identical for all systems
                    jobs.append(("scenario_2",
                                 lambda: P._build_scenario_2_generic(name, cfg, 10**6, "gold")))
            for sub, build in jobs:
                random.seed(42)
                n = build()
                grand += n
                # record which system produced the judged output
                for f in (out / name / sub).glob("*.jsonl"):
                    recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l]
                    for r in recs:
                        r["meta"]["evaluated_model"] = label
                        r["meta"]["system"] = system
                    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                                 encoding="utf-8")
                print(f"{name:22s} {sub:17s} {n:5d} records")
    print(f"\nTotal: {grand} judge input records -> {out}")


if __name__ == "__main__":
    main()

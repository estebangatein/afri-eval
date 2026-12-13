#!/usr/bin/env python3
"""
Step 3 of the Claude robustness check: turn Claude's chat replies into
AfroBench-format CSVs that snellius_pipeline/src/prepare_data.py reads unchanged.

For each batch you saved Claude's full reply as
    <run>/replies/<batch name>.txt          (same name as the batch file)

Check progress / validate replies (safe to run any time):
    python3 import_replies.py --run ~/claude_robustness/run1 --check

Build the CSVs once every batch is done:
    python3 import_replies.py --run ~/claude_robustness/run1 --model-name claude-<version>

Output:
    <run>/systems/claude/afrobench/<key>/<model-name>/<key>_<lang>_results.csv
with the Gemini file's columns: index, prompt_no, prompt, target are copied
from AfroBench; raw_output = Claude's reply; filtered_output = raw_output
(the pipeline's S2/S3 builders use raw_output); metric columns are left empty
(only S1 uses them, and S1 is not part of this robustness check).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)

BLOCK = re.compile(r"^###\s*RESPONSE\s+(\S+)\s*$(.*?)^###\s*END\s*$", re.S | re.M)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def parse_reply(text):
    out = {}
    for m in BLOCK.finditer(text):
        item_id = m.group(1).strip().strip("<>*`")
        out[item_id] = m.group(2).strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--check", action="store_true", help="only report progress and problems")
    ap.add_argument("--model-name", default=None, help="e.g. claude-sonnet-4-5 (as shown in the chat)")
    args = ap.parse_args()

    run = Path(args.run).expanduser()
    _, selection = read_csv(run / "selection.csv")
    by_id = {s["item_id"]: s for s in selection}
    _, manifest = read_csv(run / "batches_manifest.csv")

    answers, done, missing, problems = {}, [], [], []
    for b in manifest:
        expected = b["item_ids"].split()
        rp = run / "replies" / f"{b['batch']}.txt"
        if not rp.exists():
            missing.append(b["batch"])
            continue
        got = parse_reply(rp.read_text(encoding="utf-8"))
        lacking = [i for i in expected if i not in got]
        extra = [i for i in got if i not in expected]
        empty = [i for i in expected if i in got and not got[i]]
        if lacking or extra or empty:
            problems.append(f"{b['batch']}: missing {len(lacking)} {lacking[:3]}, "
                            f"unexpected {len(extra)} {extra[:3]}, empty {len(empty)} {empty[:3]}")
        else:
            done.append(b["batch"])
        for i in expected:
            if got.get(i):
                answers[i] = got[i]

    print(f"Batches complete: {len(done)}/{len(manifest)}   items answered: {len(answers)}/{len(selection)}")
    if problems:
        print("\nBatches with problems (redo these in a NEW chat and overwrite the reply file):")
        for p in problems:
            print("  -", p)
    if missing:
        print(f"\nNot started yet ({len(missing)}): {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    if args.check:
        return
    if problems or missing:
        sys.exit("\nNot writing CSVs until every batch is complete and valid.")
    if not args.model_name:
        sys.exit("Pass --model-name with the exact Claude model you used.")

    # Group by source Gemini file; keep its columns and filename pattern.
    groups = {}
    for s in selection:
        groups.setdefault((s["key"], s["gemini_csv"], s["gemini_filename"]), []).append(s)
    written = 0
    for (key, gem_csv, fname), items in groups.items():
        if not Path(gem_csv).exists():  # e.g. run off Snellius: use the Gemini subset copy
            gem_csv = run / "systems" / "gemini" / "afrobench" / key / "gemini-2.5-pro" / fname
        fields, gem_rows = read_csv(gem_csv)
        gem_by_idx = {r["index"]: r for r in gem_rows}
        metric_cols = [c for c in fields
                       if c not in ("index", "prompt_no", "prompt", "target", "raw_output", "filtered_output")]
        rows = []
        for s in items:
            g = gem_by_idx[s["index"]]
            if g["prompt"] != s["prompt"]:
                sys.exit(f"Prompt changed in {gem_csv} for index {s['index']}; stop and check.")
            row = {c: g.get(c, "") for c in fields}
            row["raw_output"] = answers[s["item_id"]]
            row["filtered_output"] = answers[s["item_id"]]
            for c in metric_cols:
                row[c] = ""
            rows.append(row)
        dest = run / "systems" / "claude" / "afrobench" / key / args.model_name / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        written += len(rows)
    print(f"\nWrote {written} Claude rows -> {run / 'systems' / 'claude'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 1 of the Claude robustness check: select items and build chat batches.

What it does
  1. For each selected AfroBench dataset and language, reads the Gemini CSV
     (<afrobench_root>/<key>/gemini-2.5-pro/<key>_<lang>_results.csv) and
     samples N items (fixed seed) by their `index`.
  2. Writes the selection to selection.csv (one row per item).
  3. Writes the Gemini rows for exactly those items to
        out/systems/gemini/afrobench/<key>/gemini-2.5-pro/<key>_<lang>_results.csv
     so the judges re-score Gemini on the same items as Claude.
  4. Optionally copies the same items from other systems that AfroBench already
     released (e.g. GPT-5 under ~/afrobench_data/openai), if the file exists.
  5. Writes numbered, copy-paste-ready chat batches to out/batches/.
     Each batch uses the EXACT AfroBench `prompt` text, unchanged.

Usage (on the Snellius login node; it is light, a few seconds):
    python3 make_batches.py --afrobench-data ~/afrobench_data --out ~/claude_robustness/run1

Only the Python standard library is used.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)

# dataset name -> (afrobench key, items per chat batch)
DATASETS = {
    "AfriXNLI":  ("afrixnli",  25),
    "AfriSenti": ("afrisenti", 25),
    "MAFAND-MT": ("mafand",    20),
    "AfriMGSM":  ("afrimgsm",  15),
    "XLSum":     ("xlsum",      8),
}

# The 4 languages shared by all five datasets. XLSum names its files by full
# language name, the others by ISO code.
LANGS = ["amh", "hau", "ibo", "swa"]
XLSUM_NAMES = {"amh": "amharic", "hau": "hausa", "ibo": "igbo", "swa": "swahili"}

# Other AfroBench systems already on disk (relative to --afrobench-data).
# {name: subfolder}; the script looks for <subfolder>/<key>/*/<key>_<lang>_results.csv
EXTRA_SYSTEMS = {"gpt-5": "openai"}

BATCH_HEADER = """You will receive {n} independent tasks, each marked with an ID.

Rules:
- Treat every task as if it were the only message in a brand-new conversation. Tasks are unrelated; never let one influence another and never refer to other tasks.
- For each task, give exactly the answer you would give to that prompt on its own, following that prompt's own instructions (format, language, length).
- Output format, for every task, in the same order:
### RESPONSE <ID>
<your answer to that task>
### END
- Output nothing else: no introduction, no summary, no comments.

"""


def find_lang_csvs(dataset_dir: Path, key: str) -> dict:
    """Same filename logic as snellius_pipeline/src/prepare_data.py."""
    files = {}
    prefix = key + "_"
    for p in dataset_dir.rglob("*.csv"):
        stem = p.stem
        if "combined" in stem or not stem.startswith(prefix) or not stem.endswith("_results"):
            continue
        middle = stem[len(prefix):-len("_results")]
        if not middle or middle == "combined":
            continue
        lang = middle.split("-")[-1] if "-" in middle else middle.split("_")[0]
        if lang and lang.isalpha():
            files[lang] = p
    return files


def read_csv(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afrobench-data", required=True, help="e.g. ~/afrobench_data")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--n", type=int, default=50, help="items per dataset x language")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = ap.parse_args()

    data = Path(args.afrobench_data).expanduser()
    out = Path(args.out).expanduser()
    if (out / "selection.csv").exists():
        sys.exit(f"{out/'selection.csv'} already exists. Use a new --out folder "
                 f"so a finished selection is never overwritten.")
    rng = random.Random(args.seed)

    selection, batches, problems = [], [], []
    for ds in args.datasets:
        key, bsize = DATASETS[ds]
        gem_files = find_lang_csvs(data / "afrobench" / key, key)
        for lang in LANGS:
            file_lang = XLSUM_NAMES[lang] if key == "xlsum" else lang
            src = gem_files.get(file_lang)
            if src is None:
                problems.append(f"{ds}/{lang}: no Gemini CSV found (have: {sorted(gem_files)})")
                continue
            fields, rows = read_csv(src)
            rows = [r for r in rows if r.get("prompt", "").strip() and r.get("target", "").strip()]
            idx_seen = [r["index"] for r in rows]
            if len(set(idx_seen)) != len(idx_seen):
                problems.append(f"{ds}/{lang}: duplicate `index` values in {src.name}; "
                                f"check prompt_no before continuing")
                continue
            picked = sorted(rng.sample(rows, min(args.n, len(rows))), key=lambda r: int(r["index"]))
            picked_idx = {r["index"] for r in picked}

            # Gemini subset (same filename pattern so prepare_data finds it)
            write_csv(out / "systems" / "gemini" / "afrobench" / key / "gemini-2.5-pro" / src.name, fields, picked)

            # Already-released systems for the same items, if present
            for sysname, sub in EXTRA_SYSTEMS.items():
                ex = find_lang_csvs(data / sub / key, key).get(file_lang)
                if ex is None:
                    continue
                efields, erows = read_csv(ex)
                match = [r for r in erows if r.get("index") in picked_idx]
                bad = [r["index"] for r in match
                       if r.get("prompt") != next(p["prompt"] for p in picked if p["index"] == r["index"])]
                if len(match) != len(picked):
                    problems.append(f"{ds}/{lang} {sysname}: only {len(match)}/{len(picked)} items found")
                if bad:
                    problems.append(f"{ds}/{lang} {sysname}: {len(bad)} items have a different prompt "
                                    f"than Gemini (different prompt template?)")
                write_csv(out / "systems" / sysname / "afrobench" / key / sysname / ex.name, efields, match)

            for r in picked:
                selection.append({
                    "item_id": f"{key}_{file_lang}_{r['index']}",
                    "dataset": ds, "key": key, "lang": file_lang,
                    "index": r["index"], "prompt_no": r.get("prompt_no", ""),
                    "target": r["target"], "prompt": r["prompt"],
                    "gemini_csv": str(src), "gemini_filename": src.name,
                })
            items = [s for s in selection if s["key"] == key and s["lang"] == file_lang]
            for i in range(0, len(items), bsize):
                batches.append(items[i:i + bsize])

    if problems:
        print("PROBLEMS (fix or report these before generating):")
        for p in problems:
            print("  -", p)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "selection.csv", list(selection[0].keys()), selection)

    bdir = out / "batches"
    bdir.mkdir(parents=True, exist_ok=True)
    (out / "replies").mkdir(exist_ok=True)
    manifest = []
    for b, items in enumerate(batches, 1):
        name = f"batch_{b:03d}_{items[0]['key']}_{items[0]['lang']}"
        text = BATCH_HEADER.format(n=len(items))
        for it in items:
            text += f"===== TASK {it['item_id']} =====\n{it['prompt']}\n\n"
        text += "===== END OF TASKS =====\n"
        (bdir / f"{name}.txt").write_text(text, encoding="utf-8")
        manifest.append({"batch": name, "n_items": len(items),
                         "item_ids": " ".join(i["item_id"] for i in items)})
    write_csv(out / "batches_manifest.csv", ["batch", "n_items", "item_ids"], manifest)

    print(f"\nSelected {len(selection)} items -> {out/'selection.csv'}")
    print(f"Wrote {len(batches)} chat batches -> {bdir}")
    by = {}
    for s in selection:
        by.setdefault(s["dataset"], 0)
        by[s["dataset"]] += 1
    for k, v in by.items():
        print(f"  {k:10s} {v} items")


if __name__ == "__main__":
    main()

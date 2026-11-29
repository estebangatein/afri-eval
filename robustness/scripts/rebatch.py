#!/usr/bin/env python3
"""
Rebuild the chat batches with larger sizes WITHOUT changing the selected items.

Reads <run>/selection.csv (the 1,000 items picked by make_batches.py) and
rewrites <run>/batches/ and <run>/batches_manifest.csv. Batches may mix
languages within a dataset; item order is dataset -> language -> index.

    python3 rebatch.py --run ~/claude_robustness/run1

Old batch files are moved to <run>/batches_old/ (nothing is deleted).
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_batches import BATCH_HEADER  # same instruction text

SIZES = {"afrixnli": 100, "afrisenti": 100, "mafand": 50, "afrimgsm": 50, "xlsum": 50}
ORDER = ["afrixnli", "afrisenti", "mafand", "afrimgsm", "xlsum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run).expanduser()

    with open(run / "selection.csv", encoding="utf-8", newline="") as f:
        sel = list(csv.DictReader(f))
    replies = run / "replies"
    if replies.exists() and any(replies.iterdir()):
        sys.exit("replies/ is not empty: rebatching now would mismatch saved replies.")

    bdir = run / "batches"
    if bdir.exists():
        old = run / "batches_old"
        if old.exists():
            sys.exit("batches_old/ already exists; move it away first.")
        shutil.move(str(bdir), str(old))
        shutil.move(str(run / "batches_manifest.csv"), str(old / "batches_manifest.csv"))
    bdir.mkdir()

    manifest, b = [], 0
    for key in ORDER:
        items = sorted((s for s in sel if s["key"] == key),
                       key=lambda s: (s["lang"], int(s["index"])))
        size = SIZES[key]
        for i in range(0, len(items), size):
            chunk = items[i:i + size]
            b += 1
            langs = "-".join(sorted({c["lang"] for c in chunk}))
            name = f"batch_{b:02d}_{key}_{langs}"
            text = BATCH_HEADER.format(n=len(chunk))
            for it in chunk:
                text += f"===== TASK {it['item_id']} =====\n{it['prompt']}\n\n"
            text += "===== END OF TASKS =====\n"
            (bdir / f"{name}.txt").write_text(text, encoding="utf-8")
            manifest.append({"batch": name, "n_items": len(chunk),
                             "item_ids": " ".join(c["item_id"] for c in chunk)})
    with open(run / "batches_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["batch", "n_items", "item_ids"])
        w.writeheader()
        w.writerows(manifest)
    total = sum(m["n_items"] for m in manifest)
    print(f"Wrote {len(manifest)} batches covering {total} items -> {bdir}")
    for m in manifest:
        print(f"  {m['batch']}: {m['n_items']} items, "
              f"{(bdir / (m['batch'] + '.txt')).stat().st_size // 1000} KB")


if __name__ == "__main__":
    main()

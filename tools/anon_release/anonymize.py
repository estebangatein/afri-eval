#!/usr/bin/env python3
"""Scrub author-identifying strings from a release folder, in place.

Usage:  python3 anonymize.py <release_dir> [--check-only]

Keep THIS FILE OUTSIDE the release repo: it lists the very strings it removes.
- Code/docs (.py .sh .sbatch .md .txt .ipynb .tex .cfg .yaml ...): full scrub.
- Data (.jsonl .json .csv .tsv): only paths, user names, hosts, emails, account
  ids (so model outputs and benchmark text are never altered).
Then it audits every text file and prints any remaining hit. Exit code 1 if a
STRONG term remains.
"""
import re, sys, os, gzip
from pathlib import Path

# (pattern, replacement) applied to EVERY text file, data included
COMMON = [
    (r"/scratch-shared/[A-Za-z0-9_.-]+", "<DATA_ROOT>"),
    (r"/projects/[A-Za-z0-9_./-]+", "<PROJECT_DIR>"),
    (r"/gpfs/[^\s\"',)]+", "<PATH>"),
    (r"/home/[A-Za-z0-9_.-]+", "~"),
    (r"/Users/[A-Za-z0-9_.-]+", "~"),
    (r"(?i)[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.(?:[A-Za-z0-9-]+\.)*(?:nl|surf\.nl|com|org|edu|eu)\b", "<EMAIL>"),
    (r"(?i)\b[\w.-]*\.surf\.nl\b", "<HPC_HOST>"),
    (r"(?i)\b(?:doornode|int\d|tcn\d+|gcn\d+)(?:\.hpcv)?\b", "<NODE>"),
    (r"(?i)github\.com/estebangatein/[\w.-]+", "<ANONYMOUS_REPO>"),
    (r"(?i)estebangatein", "anonymous"),
    (r"(?i)\begatein\b", "user"),
    (r"(?i)\bgisr\d+\b", "<ACCOUNT>"),
]
# extra replacements for code / docs only (never touch data text)
DOCS = [
    (r"(?i)esteban[ ._-]?gatein", "Anonymous"),
    (r"(?i)\besteban\b", "Anonymous"),
    (r"(?i)\bgatein\b", "Anonymous"),
    (r"(?i)clemencia[ ]+siro", "Anonymous"),
    (r"(?i)\bclemencia\b|\bclem\b", "Anonymous"),
    (r"\bSiro\b", "Anonymous"),
    (r"(?i)snellius_pipeline", "pipeline"),
    (r"(?i)Snellius HPC", "an HPC cluster"),
    (r"(?i)the snellius", "the HPC"),
    (r"(?i)\bon snellius\b", "on the cluster"),
    (r"(?i)\bsnellius\b", "HPC cluster"),
    (r"(?i)\(SURF\)|\bSURF\b", ""),
    (r"(?i)University of Amsterdam", "Anonymous University"),
    (r"\bUvA\b", "Anonymous University"),
    (r"\bCWI\b", "Anonymous Institute"),
    (r"(?i)StudentID:?\s*\**\d+\**", "StudentID: <ID>"),
    (r"(?i)\bthe Netherlands\b|\bNetherlands\b", "<COUNTRY>"),
    (r"(?i)\bAmsterdam\b", "<CITY>"),
    (r"(?i)--partition=(gpu_h100|gpu_a100|staging|genoa|rome)", "--partition=<PARTITION>"),
]
DATA_EXT = {".jsonl", ".json", ".csv", ".tsv"}
TEXT_EXT = DATA_EXT | {".py", ".sh", ".sbatch", ".md", ".txt", ".ipynb", ".tex",
                       ".cfg", ".yaml", ".yml", ".toml", ".ini", ".bib", ".gitignore", ""}

# audit patterns: data files only get the "technical" ones (a news article may
# legitimately mention a person called Esteban or someone surfing)
STRONG_DATA = re.compile(r"(?i)estebangatein|egatein|surf\.nl|scratch-shared|doornode|"
                         r"gisr\d+|uva\.nl|/home/\w|/gpfs/")
STRONG_DOCS = re.compile(STRONG_DATA.pattern + r"|(?i:esteban|gatein|snellius|clemencia|"
                         r"University of Amsterdam)|\bSURF\b|\bCWI\b|\bUvA\b|StudentID:\s*\**\d")
WEAK = re.compile(r"(?i)\bNetherlands\b|\bAmsterdam\b|\bDutch\b|\bSiro\b|\besteban\b|\bsnellius\b")

B64 = re.compile(r'("image/(?:png|jpeg|svg\+xml)":\s*)"(?:[^"\\]|\\.)*"')

def sub_outside_b64(pat, rep, t):
    """Apply re.sub everywhere except inside embedded notebook images."""
    out, last = [], 0
    for m in B64.finditer(t):
        out.append(re.sub(pat, rep, t[last:m.start()])); out.append(m.group(0)); last = m.end()
    out.append(re.sub(pat, rep, t[last:]))
    return "".join(out)

DATA_DIRS = {"data", "run1", "batches", "replies", "systems", "judge_outputs", "results"}

def is_data(p):
    return (p.suffix.lower() in DATA_EXT or p.name.endswith(".gz")
            or any(part in DATA_DIRS for part in p.relative_to(ROOT).parts))

def read(p):
    if p.name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8", errors="surrogateescape") as f: return f.read()
    return p.read_text(encoding="utf-8", errors="surrogateescape")

def write(p, t):
    if p.name.endswith(".gz"):
        with gzip.open(p, "wt", encoding="utf-8", errors="surrogateescape") as f: f.write(t)
    else:
        p.write_text(t, encoding="utf-8", errors="surrogateescape")

def is_text(p):
    if p.name.endswith(".jsonl.gz") or p.name.endswith(".csv.gz"): return True
    if p.suffix.lower() not in TEXT_EXT: return False
    try:
        with open(p, "rb") as f: return b"\0" not in f.read(8192)
    except OSError: return False

ROOT = None

def main():
    global ROOT
    root = ROOT = Path(sys.argv[1]).resolve(); check_only = "--check-only" in sys.argv
    # 1. rename files/dirs that carry identifying names
    if not check_only:
        for p in sorted(root.rglob("*"), key=lambda x: -len(x.parts)):
            if ".git" in p.parts: continue
            new = re.sub(r"(?i)snellius_pipeline", "pipeline", p.name)
            new = re.sub(r"(?i)snellius", "hpc", new)
            if new != p.name: p.rename(p.with_name(new))
    changed = 0; strong_hits = []; weak_hits = {}
    files = [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts and is_text(p)]
    for p in files:
        t = read(p); orig = t
        if not check_only:
            for pat, rep in COMMON + ([] if is_data(p) else DOCS):
                t = sub_outside_b64(pat, rep, t)
            if t != orig: write(p, t); changed += 1
        scan = B64.sub(r'\1"<img>"', t)
        strong = STRONG_DATA if is_data(p) else STRONG_DOCS
        for m in strong.finditer(scan):
            strong_hits.append((p.relative_to(root), scan[max(0, m.start()-40):m.end()+40].replace("\n", " ")))
        for m in WEAK.finditer(scan):
            weak_hits.setdefault(str(p.relative_to(root)), []).append(m.group(0))
    print(f"Scanned {len(files)} text files, modified {changed}.")
    if weak_hits:
        print(f"\nWeak terms (usually inside benchmark text, e.g. news articles; fine to keep) in {len(weak_hits)} files:")
        for f, h in list(weak_hits.items())[:15]: print(f"  {f}: {sorted(set(h))}")
    if strong_hits:
        print(f"\n!! {len(strong_hits)} STRONG hits remain - fix before pushing:")
        for f, ctx in strong_hits[:40]: print(f"  {f}: ...{ctx}...")
        sys.exit(1)
    print("\nOK: no strong identifying terms left.")

if __name__ == "__main__":
    main()

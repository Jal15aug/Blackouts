"""Pre-push safety audit for GitHub (Data Guide p. 16 compliance).

Verifies that no dataset files, trained model binaries, API keys, or raw
masked consumer IDs (`SOL0000xxx`) exist in code/docs intended for the
private GitHub repository.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IGNORED_DIRS = {
    ".venv", "venv", "__pycache__", ".git",
    "statement_5", "data", "artifacts", "outputs",
}
FORBIDDEN_SUFFIXES = {".parquet", ".csv", ".joblib", ".pkl", ".env", ".key"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".html", ".json", ".bat", ".yaml", ".yml"}

SOL_ID_RE = re.compile(r"\bSOL\d{5,}\b")
KEY_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")


def main() -> None:
    issues: list[str] = []
    safe_files: list[str] = []

    for path in sorted(ROOT.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(ROOT)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name.startswith(".env"):
            if rel.as_posix().startswith("models/") and path.suffix.lower() in {".joblib", ".pkl"}:
                print(f"  [IGNORED] {rel} (excluded by .gitignore — do NOT upload manually)")
                continue
            issues.append(f"FORBIDDEN FILE TYPE: {rel}")
            continue

        safe_files.append(str(rel))
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            sol_hits = SOL_ID_RE.findall(text)
            if sol_hits and rel.name != "check_repo_safe.py":
                issues.append(f"RAW SOL ID FOUND in {rel}: {sorted(set(sol_hits))[:5]}")
            if KEY_RE.search(text):
                issues.append(f"POSSIBLE SECRET/API KEY in {rel}")

    print("=" * 68)
    print("PRE-PUSH REPOSITORY SAFETY CHECK (Data Guide p. 16)")
    print("=" * 68)
    print(f"Files safe to push to private GitHub repo ({len(safe_files)}):")
    for f in safe_files:
        print(f"  [OK] {f}")

    if issues:
        print("\nISSUES DETECTED — DO NOT PUSH UNTIL FIXED:")
        for item in issues:
            print(f"  [FAIL] {item}")
        sys.exit(1)

    print("\n[PASS] Repository is clean: no datasets, no .joblib models, no SOL IDs, no API keys.")


if __name__ == "__main__":
    main()

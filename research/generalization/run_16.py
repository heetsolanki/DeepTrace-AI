"""Run Experiment 16 from start to finish.

In the VS Code terminal, from the repository root:

    .\\venv\\Scripts\\python.exe -m research.generalization.run_16

It stops at the first problem. Starting it again continues where it stopped.
It commits research files on a separate branch and never pushes. The
application, its model and its thresholds are not touched.
"""

import ctypes
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data" / "generalization" / "exp16_run.log"
RESULTS = ROOT / "research" / "generalization" / "results" / "exp16"
MODERN = ROOT / "data" / "modern_diagnostic"
BRANCH = "research/experiment-16"
FOLDER = "research/generalization"
MODULE = "research.generalization.training."


def say(text):
    print(text, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def run(title, command):
    say(f"\n=== {title} ({datetime.now():%H:%M})")
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
    )
    for line in process.stdout:
        say(line.rstrip())
    if process.wait() != 0:
        say(f"\nSTOPPED at: {title}. Nothing after this step was run.")
        sys.exit(1)


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        say(f"STOPPED: git {args[0]} failed.\n{result.stderr}")
        sys.exit(1)
    return result.stdout.strip()


def commit(message):
    """Commit only the research folder, on the experiment's own branch."""
    if git("diff", "--cached", "--name-only"):
        say("STOPPED: other files are already staged in Git. Commit or unstage them first.")
        sys.exit(1)
    if git("branch", "--show-current") != BRANCH:
        exists = git("branch", "--list", BRANCH)
        git("checkout", *([] if exists else ["-b"]), BRANCH)
    git("add", "--", FOLDER)
    if git("diff", "--cached", "--name-only"):
        git("commit", "-m", message)
        say(f"Committed on {BRANCH}: {message}")


def has_images():
    def count(folder):
        return sum(p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} for p in folder.rglob("*"))
    if not (MODERN / "real").is_dir() or not count(MODERN / "real"):
        return False
    return any(count(f) for f in MODERN.iterdir() if f.is_dir() and f.name != "real")


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    say(f"\n######## {datetime.now():%Y-%m-%d %H:%M} ########")
    if os.name == "nt":  # keep the computer awake until this window closes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    python = sys.executable
    if (RESULTS / "summary.json").exists():
        say("Experiment 16 is already scored.")
    else:
        run("Tests", [python, "-m", "pytest", f"{FOLDER}/tests", "-q"])
        commit("research: record Experiment 15 and add Experiment 16")
        run("Preflight", [python, "-m", MODULE + "robust", "--preflight"])
        run("Training", [python, "-m", MODULE + "robust", "--train"])
        run("Scoring", [python, "-m", MODULE + "robust", "--score"])
    if has_images():
        run("Current AI tools", [python, "-m", MODULE + "score_modern"])
    else:
        say("\nCurrent AI tools: skipped, because data/modern_diagnostic has no images yet.")
    commit("research: add Experiment 16 results")
    say("\nALL DONE")


if __name__ == "__main__":
    main()

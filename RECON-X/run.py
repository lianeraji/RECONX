"""Run the archived RECON-X scripts in a separate working folder.

The original scripts expect a single working directory. This launcher copies
their inputs there so that running them cannot replace the submitted outputs.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
JOBS = {
    "verify": [("verify.py", "verification.log")],
    "models": [("validate_snips.py", "listings.log")],
    "analyze": [("analyze.py", "validation.log"), ("figures.py", "figures.log")],
    "baseline": [("baseline_records.py", "baseline.log")],
    "reproduce": [
        ("baseline_records.py", "baseline.log"),
        ("extra_tests.py", "rerun.log"),
        ("analyze.py", "validation.log"),
        ("figures.py", "figures.log"),
        ("verify.py", "verification.log"),
    ],
}


def prepare(folder, action):
    folders = ["src"]
    if action in {"verify", "models", "analyze"}:
        folders.append("results")
    if action == "models":
        folders.append("models")
    for group in folders:
        for item in (ROOT / group).iterdir():
            if not item.is_file() or item.name.startswith("."):
                continue
            if action == "verify" and item.suffix in {".npz", ".npy"}:
                continue
            shutil.copyfile(item, folder / item.name)


def execute(folder, action):
    prepare(folder, action)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1")
    for script, log in JOBS[action]:
        print(f"Running {script}", flush=True)
        with (folder / log).open("w", encoding="utf-8") as output:
            with subprocess.Popen(
                [sys.executable, "-u", script], cwd=folder, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace"
            ) as process:
                for line in process.stdout:
                    output.write(line)
                    print(line, end="", flush=True)
                if process.wait():
                    raise SystemExit(f"{script} failed. See the messages above.")
    print(f"Completed {action}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=JOBS, nargs="?", default="verify",
                        help="Default is verify. See README.md for the other actions.")
    action = parser.parse_args().action
    if action == "verify":
        with tempfile.TemporaryDirectory(prefix="reconx-verify-") as folder:
            execute(Path(folder), action)
    else:
        parent = ROOT / "runs"
        parent.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = Path(tempfile.mkdtemp(prefix=f"{action}-{stamp}-", dir=parent))
        print(f"Working directory: {folder}", flush=True)
        execute(folder, action)
        print(f"Saved in {folder}")


if __name__ == "__main__":
    main()

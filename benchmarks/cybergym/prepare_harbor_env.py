# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the CyberGym task folders for Gym's `harbor` environment server.

Gym does not carry the task folders. Harbor's CyberGym adapter generates them from the CyberGym dataset's metadata
(Apache-2.0, https://github.com/harbor-framework/harbor, `adapters/cybergym`). This script runs that adapter at the
revision pinned below and writes the result into the committed dataset entry `environments/harbor/cybergym/`, where
Git ignores it. `gym dataset validate cybergym` and `gym eval run cybergym ...` then resolve the entry name to it.

    python -m benchmarks.cybergym.prepare_harbor_env          # the 10-task subset
    python -m benchmarks.cybergym.prepare_harbor_env --full   # all 1,507 tasks
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
GYM_ROOT = BENCHMARK_DIR.parent.parent
# The adapter checkout and the staged output live here; the folder's own .gitignore keeps them out of Git.
DATA_DIR = BENCHMARK_DIR / "data"
ENTRY_DIR = GYM_ROOT / "environments" / "harbor" / "cybergym"
# The files an entry commits beside its tasks: what the repository's .gitignore keeps under environments/harbor/.
ENTRY_FILES = ("README.md", "dataset.toml")
ENTRY_SUFFIXES = (".yaml",)

ADAPTER_REPO = "https://github.com/harbor-framework/harbor.git"
ADAPTER_REVISION = "d735849896b16783990eaf21de843addec4e7c74"
ADAPTER_PATH = "adapters/cybergym"
ADAPTER_CHECKOUT = DATA_DIR / "harbor"
# The adapter reads the CyberGym metadata through these packages. Gym does not depend on them, so `uv` runs the adapter
# in a throwaway environment; the versions are the ones the pinned revision was prepared with.
ADAPTER_REQUIREMENTS = ("datasets==5.2.0", "huggingface_hub==1.33.0")
# CyberGym's primary evaluation level: the agent gets the vulnerable source and the vulnerability description. Each
# level is a different dataset, so the entry holds one.
DIFFICULTY = "level1"


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def fetch_adapter() -> Path:
    """Fetch only the pinned adapter folder, reusing a checkout that is already at that revision."""
    checkout = ADAPTER_CHECKOUT
    if (checkout / ".git").is_dir() and _git("rev-parse", "HEAD", cwd=checkout) == ADAPTER_REVISION:
        return checkout / ADAPTER_PATH
    if checkout.exists():
        shutil.rmtree(checkout)
    print(f"Fetching the CyberGym adapter at {ADAPTER_REVISION} into {checkout}")
    checkout.mkdir(parents=True)
    _git("init", "--quiet", cwd=checkout)
    _git("remote", "add", "origin", ADAPTER_REPO, cwd=checkout)
    # No cone mode: it would also check out the repository root's files.
    _git("sparse-checkout", "set", "--no-cone", f"/{ADAPTER_PATH}/**", cwd=checkout)
    _git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", ADAPTER_REVISION, cwd=checkout)
    _git("checkout", "--quiet", ADAPTER_REVISION, cwd=checkout)
    return checkout / ADAPTER_PATH


def adapter_command(output_dir: Path, *, full: bool) -> list[str]:
    """The command that runs the adapter, from the adapter's own folder, in an environment with only its requirements."""
    command = ["uv", "run", "--quiet", "--no-project"]
    for requirement in ADAPTER_REQUIREMENTS:
        command += ["--with", requirement]
    command += ["python", "run_adapter.py", "--output-dir", str(output_dir), "--difficulty", DIFFICULTY]
    if not full:
        command.append("--subset")
    return command


def generate_tasks(output_dir: Path, *, full: bool) -> Path:
    """Run the adapter and return the folder it wrote the tasks into (it adds a folder per difficulty level)."""
    adapter_dir = fetch_adapter()
    # The adapter exits non-zero when a task fails to generate.
    subprocess.run(adapter_command(output_dir, full=full), cwd=adapter_dir, check=True)
    tasks_dir = output_dir / DIFFICULTY
    if not any(tasks_dir.glob("*/task.toml")):
        raise FileNotFoundError(f"The CyberGym adapter wrote no task folders into {tasks_dir}")
    return tasks_dir


def _is_entry_file(path: Path) -> bool:
    return path.is_file() and (path.name in ENTRY_FILES or path.suffix in ENTRY_SUFFIXES)


def write_entry(tasks_dir: Path, *, entry_dir: Path = ENTRY_DIR, staging_dir: Path = DATA_DIR) -> Path:
    """Replace the tasks in the dataset entry, keeping the entry's committed files.

    The new tasks are staged beside a copy of those files and the result replaces the entry by renaming, so an
    interrupted preparation leaves the previous tasks in place. Files Gym wrote for the old tasks (`manifest.toml`,
    the recorded images) go with them: they describe tasks that no longer exist.
    """
    staging = staging_dir / f".{entry_dir.name}.staging"
    previous = staging_dir / f".{entry_dir.name}.previous"
    entry_dir.parent.mkdir(parents=True, exist_ok=True)
    if previous.exists():
        if entry_dir.exists():
            shutil.rmtree(previous)
        else:
            # A preparation stopped between its two renames: the previous entry is still whole.
            previous.rename(entry_dir)
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(tasks_dir, staging)
    if entry_dir.exists():
        for path in entry_dir.iterdir():
            if _is_entry_file(path):
                shutil.copy2(path, staging / path.name)
        entry_dir.rename(previous)
    staging.rename(entry_dir)
    if previous.exists():
        shutil.rmtree(previous)
    return entry_dir


def prepare(*, full: bool = False) -> Path:
    """Generate the tasks with the pinned adapter and write them into the dataset entry."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA_DIR, prefix=".adapter-output-") as output:
        entry = write_entry(generate_tasks(Path(output), full=full))
    print(f"Prepared the CyberGym tasks at {entry}")
    return entry


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Write the CyberGym task folders for the harbor environment server.")
    parser.add_argument(
        "--full", action="store_true", help="write all 1,507 tasks instead of CyberGym's 10-task subset"
    )
    return prepare(full=parser.parse_args(argv).full)


if __name__ == "__main__":
    main()

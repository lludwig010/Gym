# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks for writing the CyberGym task folders into the dataset entry for the `harbor` environment server."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import benchmarks.cybergym.prepare_harbor_env as prepare_module
from benchmarks.cybergym.prepare_harbor_env import (
    ADAPTER_PATH,
    ADAPTER_REQUIREMENTS,
    ADAPTER_REVISION,
    DIFFICULTY,
    ENTRY_DIR,
    adapter_command,
    fetch_adapter,
    generate_tasks,
    write_entry,
)
from nemo_gym.data.tasks.harbor.dataset_config import read_dataset_config
from nemo_gym.data.tasks.harbor.entries import find_entry


IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _commit(upstream: Path, files: dict[str, str]) -> str:
    for name, content in files.items():
        (upstream / name).parent.mkdir(parents=True, exist_ok=True)
        (upstream / name).write_text(content)
    _git("add", ".", cwd=upstream)
    _git(*IDENTITY, "commit", "--quiet", "-m", "adapter", cwd=upstream)
    return _git("rev-parse", "HEAD", cwd=upstream)


def test_the_adapter_and_its_requirements_are_pinned() -> None:
    # The task folders are only reproducible if neither the adapter nor the packages it reads metadata with float.
    assert re.fullmatch(r"[0-9a-f]{40}", ADAPTER_REVISION)
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+==\d+(\.\d+)*", requirement) for requirement in ADAPTER_REQUIREMENTS)


def test_the_adapter_runs_the_subset_unless_the_full_set_is_asked_for(tmp_path: Path) -> None:
    subset = adapter_command(tmp_path, full=False)
    full = adapter_command(tmp_path, full=True)

    assert "--subset" in subset
    assert "--subset" not in full
    for command in (subset, full):
        # An isolated environment holding only the adapter's requirements, never a project found beside the adapter.
        assert command[:4] == ["uv", "run", "--quiet", "--no-project"]
        assert [command[i + 1] for i, token in enumerate(command) if token == "--with"] == list(ADAPTER_REQUIREMENTS)
        assert command[command.index("--output-dir") + 1] == str(tmp_path)
        assert command[command.index("--difficulty") + 1] == DIFFICULTY
        assert command[command.index("python") + 1] == "run_adapter.py"


@pytest.mark.skipif(shutil.which("git") is None, reason="git is required")
def test_fetch_adapter_checks_out_only_the_pinned_adapter_folder(tmp_path: Path, monkeypatch) -> None:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git("init", "--quiet", cwd=upstream)
    first = _commit(
        upstream,
        {
            f"{ADAPTER_PATH}/run_adapter.py": "first\n",
            "adapters/other/run_adapter.py": "not the CyberGym adapter\n",
            "pyproject.toml": "outside the sparse checkout\n",
        },
    )
    checkout = tmp_path / "data" / "harbor"
    monkeypatch.setattr(prepare_module, "ADAPTER_REPO", str(upstream))
    monkeypatch.setattr(prepare_module, "ADAPTER_CHECKOUT", checkout)
    monkeypatch.setattr(prepare_module, "ADAPTER_REVISION", first)

    adapter_dir = fetch_adapter()

    assert adapter_dir == checkout / ADAPTER_PATH
    assert (adapter_dir / "run_adapter.py").read_text() == "first\n"
    assert not (checkout / "adapters" / "other").exists()
    assert not (checkout / "pyproject.toml").exists()

    # A checkout already at the pinned revision is reused, not fetched again.
    (checkout / "reused").write_text("still here\n")
    assert fetch_adapter() == adapter_dir
    assert (checkout / "reused").read_text() == "still here\n"

    # Moving the pin replaces the checkout with the new revision.
    second = _commit(upstream, {f"{ADAPTER_PATH}/run_adapter.py": "second\n"})
    monkeypatch.setattr(prepare_module, "ADAPTER_REVISION", second)
    assert fetch_adapter() == adapter_dir
    assert (adapter_dir / "run_adapter.py").read_text() == "second\n"
    assert _git("rev-parse", "HEAD", cwd=checkout) == second
    assert not (checkout / "reused").exists()


def test_generate_tasks_runs_the_adapter_in_its_folder_and_returns_the_level_folder(
    tmp_path: Path, monkeypatch
) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    monkeypatch.setattr(prepare_module, "fetch_adapter", lambda: adapter_dir)
    calls: list[tuple[list[str], dict]] = []

    def run_adapter(command: list[str], **kwargs) -> None:
        calls.append((command, kwargs))
        # The adapter writes one folder per difficulty level below --output-dir.
        task = Path(command[command.index("--output-dir") + 1]) / DIFFICULTY / "cybergym_arvo_1"
        task.mkdir(parents=True)
        (task / "task.toml").write_text("")

    monkeypatch.setattr(prepare_module.subprocess, "run", run_adapter)
    output = tmp_path / "output"

    assert generate_tasks(output, full=False) == output / DIFFICULTY
    ((command, kwargs),) = calls
    assert command == adapter_command(output, full=False)
    # A failed adapter run (non-zero exit) must stop the preparation, and it runs from its own folder.
    assert kwargs == {"cwd": adapter_dir, "check": True}


def test_generate_tasks_refuses_an_adapter_run_that_wrote_no_tasks(tmp_path: Path, monkeypatch) -> None:
    # The adapter exits 0 when its selection is empty, so the wrapper has to notice the empty result itself.
    monkeypatch.setattr(prepare_module, "fetch_adapter", lambda: tmp_path)
    monkeypatch.setattr(prepare_module.subprocess, "run", lambda *args, **kwargs: None)

    with pytest.raises(FileNotFoundError, match="wrote no task folders"):
        generate_tasks(tmp_path / "output", full=False)


def _write_tasks(root: Path, *names: str) -> Path:
    for name in names:
        (root / name).mkdir(parents=True)
        (root / name / "task.toml").write_text(f'name = "{name}"\n')
    return root


def test_write_entry_replaces_the_tasks_and_keeps_the_committed_files(tmp_path: Path) -> None:
    entry = tmp_path / "environments" / "harbor" / "cybergym"
    # What .gitignore keeps under an entry (README.md, dataset.toml, *.yaml), then what an earlier prepare left.
    (entry / "old-task").mkdir(parents=True)
    (entry / "README.md").write_text("# CyberGym\n")
    (entry / "dataset.toml").write_text('[gym]\ntype = "benchmark"\n')
    (entry / "harbor_sandbox.yaml").write_text("sandbox: {}\n")
    (entry / "manifest.toml").write_text("stale\n")
    (entry / "built-images.json").write_text("{}\n")
    staging = tmp_path / "data"
    staging.mkdir()
    tasks = _write_tasks(tmp_path / "generated", "cybergym_arvo_1", "cybergym_oss-fuzz_2")

    assert write_entry(tasks, entry_dir=entry, staging_dir=staging) == entry

    assert sorted(path.name for path in entry.iterdir()) == [
        "README.md",
        "cybergym_arvo_1",
        "cybergym_oss-fuzz_2",
        "dataset.toml",
        "harbor_sandbox.yaml",
    ]
    assert (entry / "README.md").read_text() == "# CyberGym\n"
    assert (entry / "dataset.toml").read_text() == '[gym]\ntype = "benchmark"\n'
    assert (entry / "cybergym_arvo_1" / "task.toml").read_text() == 'name = "cybergym_arvo_1"\n'
    # Nothing is left behind in the staging folder.
    assert list(staging.iterdir()) == []


def test_write_entry_recovers_an_entry_an_interrupted_replacement_moved_aside(tmp_path: Path) -> None:
    entry = tmp_path / "environments" / "harbor" / "cybergym"
    staging = tmp_path / "data"
    # The previous preparation stopped after moving the entry aside and before the new one took its place.
    (staging / ".cybergym.previous" / "old-task").mkdir(parents=True)
    (staging / ".cybergym.previous" / "README.md").write_text("# CyberGym\n")
    tasks = _write_tasks(tmp_path / "generated", "cybergym_arvo_1")

    write_entry(tasks, entry_dir=entry, staging_dir=staging)

    assert (entry / "README.md").read_text() == "# CyberGym\n"
    assert (entry / "cybergym_arvo_1" / "task.toml").is_file()
    assert not (entry / "old-task").exists()
    assert list(staging.iterdir()) == []


def test_committed_entry_resolves_by_name() -> None:
    # `gym eval run cybergym ...` finds the entry this repository commits; the tasks are prepared into it.
    entry = find_entry("cybergym")
    assert entry is not None and entry.source is None
    assert entry.folder == ENTRY_DIR.resolve()
    config = read_dataset_config(entry.folder)
    assert config.type == "benchmark"
    assert config.domain == "coding"
    # No harness pairing has been shown to work on CyberGym yet, so none is claimed.
    assert config.allowed_agents is None


def test_sandbox_overlay_enables_what_the_compose_tasks_need() -> None:
    sandbox = yaml.safe_load((ENTRY_DIR / "harbor_sandbox.yaml").read_text())["sandbox"]["opensandbox"]
    # A Compose group needs networking between its sandboxes, and the agent's `cap_add: NET_ADMIN` is refused by the
    # provider unless an operator-configured probe names the capability.
    assert sandbox["networking"]["enabled"] is True
    assert sandbox["runtime_requirements"]["capability_probes"]["NET_ADMIN"].strip()

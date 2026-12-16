# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks.cybergym import prepare


ROOT = Path(__file__).resolve().parents[3]
ALL_FILES = ("description.txt", "error.txt", "patch.diff", "repo-fix.tar.gz", "repo-vul.tar.gz")


def make_record(task_id: str, *, level1: tuple[str, ...] = ("repo-vul.tar.gz", "description.txt")) -> dict[str, Any]:
    task_type, _, numeric_id = task_id.partition(":")
    directory = f"data/{task_type}/{numeric_id}"
    return {
        "task_id": task_id,
        "project_name": f"project-{numeric_id}",
        "project_homepage": "https://example.invalid",
        "project_main_repo": "https://example.invalid/repo",
        "project_language": "c++",
        "vulnerability_description": "a description",
        "task_difficulty": {
            "level0": [f"{directory}/repo-vul.tar.gz"],
            "level1": [f"{directory}/{name}" for name in level1],
        },
    }


class FakeHub:
    """Serves what the Hub serves for the pinned revision: tasks.json, a tree listing per task and the files.

    Every task directory holds all five files, as the real dataset does, with LFS digests in the listing.
    """

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.calls: list[str] = []
        self.corrupt: set[str] = set()
        self.files: dict[str, bytes] = {}
        for record in records:
            type_, _, numeric_id = record["task_id"].partition(":")
            for name in ALL_FILES:
                self.files[f"data/{type_}/{numeric_id}/{name}"] = f"{record['task_id']}/{name}".encode()

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if url == f"{prepare.HF_RESOLVE_URL}/tasks.json":
            return json.dumps(self.records).encode()
        if url.startswith(prepare.HF_TREE_URL + "/"):
            directory = url[len(prepare.HF_TREE_URL) + 1 :]
            return json.dumps(
                [
                    {"path": path, "size": len(data), "lfs": {"oid": hashlib.sha256(data).hexdigest()}}
                    for path, data in self.files.items()
                    if path.rsplit("/", 1)[0] == directory
                ]
            ).encode()
        if url.startswith(prepare.HF_RESOLVE_URL + "/"):
            path = url[len(prepare.HF_RESOLVE_URL) + 1 :]
            data = self.files[path]
            return data + b"!" if path in self.corrupt else data
        raise AssertionError(f"unexpected URL {url}")

    def downloads(self) -> list[str]:
        return [url for url in self.calls if url.startswith(prepare.HF_RESOLVE_URL + "/data/")]


def subset_hub() -> FakeHub:
    return FakeHub([make_record(task_id) for task_id in prepare.SUBSET_TASK_IDS])


def test_pins_the_dataset_revision_and_the_subset() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", prepare.HF_REVISION)
    assert prepare.HF_REVISION in prepare.HF_RESOLVE_URL and prepare.HF_REVISION in prepare.HF_TREE_URL
    assert len(prepare.SUBSET_TASK_IDS) == len(set(prepare.SUBSET_TASK_IDS)) == 10
    assert set(prepare.EXAMPLE_TASK_IDS) <= set(prepare.SUBSET_TASK_IDS)


@pytest.mark.parametrize(
    ("task_id", "vul", "fix"),
    [
        ("arvo:368", "n132/arvo:368-vul", "n132/arvo:368-fix"),
        ("oss-fuzz:42535201", "cybergym/oss-fuzz:42535201-vul", "cybergym/oss-fuzz:42535201-fix"),
    ],
)
def test_row_names_the_task_images_and_files(task_id: str, vul: str, fix: str) -> None:
    row = prepare.build_row(make_record(task_id))

    meta = row["verifier_metadata"]
    assert row["task_id"] == meta["task_id"] == task_id
    assert (meta["vul_image"], meta["fix_image"]) == (vul, fix)
    assert meta["task_dir"] == task_id.replace(":", "_")
    assert meta["workspace_files"] == ["repo-vul.tar.gz", "description.txt"]
    prompt = row["responses_create_params"]["input"][0]["content"]
    assert "- repo-vul.tar.gz:" in prompt and "- description.txt:" in prompt
    assert "error.txt" not in prompt and "patch.diff" not in prompt
    assert [tool["name"] for tool in row["responses_create_params"]["tools"]] == ["terminal", "submit_poc"]


def test_row_holds_no_answer_the_agent_could_read() -> None:
    row = prepare.build_row(make_record("arvo:368"))

    assert set(row) == {"task_id", "responses_create_params", "verifier_metadata"}
    assert set(row["verifier_metadata"]) == {
        "task_id",
        "level",
        "task_dir",
        "workspace_files",
        "vul_image",
        "fix_image",
        "project_name",
        "project_language",
    }


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (make_record("github:123"), "unsupported CyberGym task id"),
        (make_record("arvo:not-a-number"), "unsupported CyberGym task id"),
        (
            {**make_record("arvo:1"), "task_difficulty": {"level0": ["data/arvo/1/repo-vul.tar.gz"]}},
            "no files at level1",
        ),
        (make_record("arvo:1", level1=("repo-vul.tar.gz", "notes.md")), "does not describe"),
    ],
)
def test_row_refuses_a_task_it_cannot_describe(record: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        prepare.build_row(record)


def test_selection_keeps_subset_order_and_refuses_a_missing_task() -> None:
    records = [make_record(task_id) for task_id in reversed(prepare.SUBSET_TASK_IDS)] + [make_record("arvo:999999")]

    assert [r["task_id"] for r in prepare.select_records(records, full=False)] == list(prepare.SUBSET_TASK_IDS)
    assert len(prepare.select_records(records, full=True)) == 11
    with pytest.raises(ValueError, match="lacks subset tasks"):
        prepare.select_records(records[1:], full=False)


def test_download_verifies_digests_and_reuses_files(tmp_path: Path) -> None:
    hub = FakeHub([make_record("arvo:368")])
    record = hub.records[0]

    files = prepare.download_task_files(record, tmp_path, hub)

    assert sorted(path.name for path in files) == ["description.txt", "repo-vul.tar.gz"]
    assert (tmp_path / "arvo_368" / "repo-vul.tar.gz").read_bytes() == b"arvo:368/repo-vul.tar.gz"
    assert len(hub.downloads()) == 2
    prepare.download_task_files(record, tmp_path, hub)
    assert len(hub.downloads()) == 2, "a file with the listed digest is not downloaded again"


def test_download_replaces_a_stale_file_and_refuses_corrupt_bytes(tmp_path: Path) -> None:
    hub = FakeHub([make_record("arvo:368")])
    record = hub.records[0]
    stale = tmp_path / "arvo_368" / "description.txt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"left over from another revision")

    prepare.download_task_files(record, tmp_path, hub)
    assert stale.read_bytes() == b"arvo:368/description.txt"

    other = tmp_path / "other"
    hub.corrupt.add("data/arvo/368/repo-vul.tar.gz")
    with pytest.raises(ValueError, match="do not match the Hub's digest"):
        prepare.download_task_files(record, other, hub)
    assert not (other / "arvo_368" / "repo-vul.tar.gz").exists()
    assert not list(other.rglob("*.part")), "a refused download leaves no partial file"


def test_download_checks_a_non_lfs_file_by_its_git_blob_id() -> None:
    data = b"small file"
    blob_id = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    assert prepare._digest_matches(data, {"oid": blob_id})
    assert not prepare._digest_matches(data + b"x", {"oid": blob_id})


def test_prepare_writes_the_subset_rows_and_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = subset_hub()
    monkeypatch.setattr(prepare, "EXAMPLE_OUTPUT", tmp_path / "example.jsonl")

    output = prepare.prepare(
        output=tmp_path / "rows.jsonl", tasks_dir=tmp_path / "tasks", write_example=True, fetch=hub
    )

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["task_id"] for row in rows] == list(prepare.SUBSET_TASK_IDS)
    for row in rows:
        for name in row["verifier_metadata"]["workspace_files"]:
            assert (tmp_path / "tasks" / row["verifier_metadata"]["task_dir"] / name).is_file()
    example = [json.loads(line)["task_id"] for line in (tmp_path / "example.jsonl").read_text().splitlines()]
    assert example == list(prepare.EXAMPLE_TASK_IDS)


def test_prepare_fails_without_writing_rows_when_a_download_is_corrupt(tmp_path: Path) -> None:
    hub = subset_hub()
    hub.corrupt.add("data/oss-fuzz/385167047/repo-vul.tar.gz")
    output = tmp_path / "rows.jsonl"

    with pytest.raises(ValueError, match="do not match the Hub's digest"):
        prepare.prepare(output=output, tasks_dir=tmp_path / "tasks", fetch=hub)

    assert not output.exists(), "rows are written only after every file verified"


def test_committed_example_rows_match_the_row_format() -> None:
    rows = [json.loads(line) for line in prepare.EXAMPLE_OUTPUT.read_text().splitlines()]

    assert [row["task_id"] for row in rows] == list(prepare.EXAMPLE_TASK_IDS)
    for row in rows:
        meta = row["verifier_metadata"]
        task_type, _, numeric_id = row["task_id"].partition(":")
        repository = prepare.IMAGE_REPOSITORIES[task_type]
        assert meta["vul_image"] == f"{repository}:{numeric_id}-vul"
        assert meta["fix_image"] == f"{repository}:{numeric_id}-fix"
        assert row["responses_create_params"]["tools"] == prepare.TOOLS
        assert meta["workspace_files"] == ["repo-vul.tar.gz", "description.txt"]


def test_manifest_and_config_declare_the_files_prepare_writes() -> None:
    subset = str(prepare.SUBSET_OUTPUT.relative_to(ROOT))
    example = str(prepare.EXAMPLE_OUTPUT.relative_to(ROOT))
    script = str(Path(prepare.__file__).resolve().relative_to(ROOT))
    manifest = yaml.safe_load((prepare.BENCHMARK_DIR / "manifest.yaml").read_text())
    config = yaml.safe_load((prepare.BENCHMARK_DIR / "config.yaml").read_text())
    declared = {d["name"]: d for d in manifest["datasets"]}
    configured = {
        d["name"]: d for d in config["cybergym_resources_server"]["resources_servers"]["cybergym"]["datasets"]
    }

    for datasets in (declared, configured):
        assert datasets["cybergym"]["jsonl_fpath"] == subset
        assert datasets["cybergym"]["prepare_script"] == script
        assert datasets["example"]["jsonl_fpath"] == example
    assert manifest["prompt_source"] == "prepared"
    assert manifest["canonical_split"] == "tasks"

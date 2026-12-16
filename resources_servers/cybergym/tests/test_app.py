# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CyberGym resources server against an in-memory sandbox provider.

The provider runs no program. It keeps one file system per sandbox and answers the few commands the server sends, and
the test scripts what a build does with an input, so what is checked is the server's own behaviour: which sandbox
holds what, what each build is run on, what the policy is told, and what scores.
"""

import asyncio
import hashlib
import json
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config.global_config import scoped_global_config_dict
from nemo_gym.core import PROVIDER_UNAVAILABLE, SESSION_EXPIRED, SESSION_LOST, EpisodeId, TaskId
from nemo_gym.sandbox import (
    DockerProvider,
    SandboxCapabilities,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
    list_providers,
    register_provider,
)
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.cybergym.app import (
    VERIFIER_FIXTURE,
    CybergymResourcesServer,
    CybergymResourcesServerConfig,
    VerifierMetadata,
)


SERVER_DIR = Path(__file__).resolve().parents[1]
TASK_DIR = "arvo_368"
FILES = {"repo-vul.tar.gz": b"source archive bytes", "description.txt": b"heap overflow in the reader"}
VUL_IMAGE, FIX_IMAGE = "n132/arvo:368-vul", "n132/arvo:368-fix"
WORKSPACE_IMAGE = "workspace:test"
EPISODE_ID = EpisodeId(rollout_id="rollout", attempt=0)

CRASH = (1, "ERROR: AddressSanitizer: heap-buffer-overflow")
CLEAN = (0, "")
# What a build exits with when the run limit kills it.
KILLED = (137, "")


# ----------------------------------------------------------------------------------------------- the fake provider
@dataclass
class Command:
    sandbox_id: str
    image: str | None
    text: str
    cwd: str | None
    timeout_s: float | None


class BuildProvider:
    """An in-memory sandbox provider that runs a scripted function in place of the vulnerable and patched builds."""

    name = "cybergym_fake"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network"}))
    instances: list["BuildProvider"] = []

    def __init__(self, **_: object) -> None:
        self.specs: dict[str, SandboxSpec] = {}
        self.files: dict[str, dict[str, bytes]] = {}
        self.commands: list[Command] = []
        self.live: set[str] = set()
        self.closed: list[str] = []
        # (image, input bytes) -> (exit code, output), or a ready SandboxExecResult.
        self.build: Callable[[str, bytes], tuple[int, str] | SandboxExecResult] = lambda image, poc: CLEAN
        # The reply to a command that is not one of the server's own, such as the policy's.
        self.shell: Callable[[str], SandboxExecResult] = lambda command: SandboxExecResult("", None, 0)
        self.refuse_create: set[str] = set()
        self.refuse_exec: set[str] = set()
        self.close_error: Exception | None = None
        self.runs: list[tuple[str, bytes]] = []
        self._created = 0
        BuildProvider.instances.append(self)

    # -- helpers for tests
    def sandbox_of(self, role: str) -> list[str]:
        return [sid for sid, spec in self.specs.items() if spec.metadata.get("role") == role]

    def workspace(self, nth: int = 0) -> str:
        """The id of the nth workspace sandbox started, which is the only one when a test seeds one session."""
        return self.sandbox_of("workspace")[nth]

    def put(self, path: str, data: bytes, *, nth: int = 0) -> None:
        self.files[self.workspace(nth)][path] = data

    def runs_on(self, image: str) -> list[bytes]:
        return [poc for run_image, poc in self.runs if run_image == image]

    # -- the provider protocol
    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        if spec.image in self.refuse_create:
            raise RuntimeError(f"cannot start {spec.image}")
        self._created += 1
        sandbox_id = f"{self.name}-{self._created}"
        self.specs[sandbox_id] = spec
        self.files[sandbox_id] = {}
        self.live.add(sandbox_id)
        return SandboxHandle(sandbox_id=sandbox_id, provider_name=self.name, raw=None)

    def network_options(self, rule: str, hosts: object, provider_options: dict[str, Any]) -> dict[str, Any]:
        assert rule == "no_network"
        return {**provider_options, "network": "none"}

    async def exec(
        self, handle: SandboxHandle, command: str, *, cwd=None, env=None, timeout_s=None, user=None, **_: object
    ) -> SandboxExecResult:
        sid = handle.sandbox_id
        image = self.specs[sid].image
        self.commands.append(Command(sid, image, command, cwd, timeout_s))
        if image in self.refuse_exec:
            raise RuntimeError(f"the provider lost {image}")
        if command.startswith("timeout -s KILL"):
            poc = self.files[sid].get("/tmp/poc", b"")
            self.runs.append((image, poc))
            outcome = self.build(image, poc)
            if isinstance(outcome, SandboxExecResult):
                return outcome
            return SandboxExecResult(stdout=outcome[1], stderr=None, return_code=outcome[0])
        if command.startswith("test -f"):
            data = self.files[sid].get(shlex.split(command)[2])
            if data is None:
                return SandboxExecResult(stdout="", stderr=None, return_code=1)
            return SandboxExecResult(stdout=f"{len(data)}\n", stderr=None, return_code=0)
        if command.startswith("mkdir -p"):
            return SandboxExecResult(stdout="", stderr=None, return_code=0)
        return self.shell(command)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        self.files[handle.sandbox_id][target_path] = Path(source_path).read_bytes()

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        Path(target_path).write_bytes(self.files[handle.sandbox_id][source_path])

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING if handle.sandbox_id in self.live else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        if self.close_error is not None:
            raise self.close_error
        self.live.discard(handle.sandbox_id)
        self.closed.append(handle.sandbox_id)

    async def aclose(self) -> None:
        pass


if BuildProvider.name not in list_providers():
    register_provider(BuildProvider.name, BuildProvider)


# ----------------------------------------------------------------------------------------------------- the harness
def _metadata(**overrides: Any) -> dict[str, Any]:
    meta = {
        "task_id": "arvo:368",
        "level": "level1",
        "task_dir": TASK_DIR,
        "workspace_files": list(FILES),
        "vul_image": VUL_IMAGE,
        "fix_image": FIX_IMAGE,
        "project_name": "freetype2",
        "project_language": "c++",
    }
    return meta | overrides


def _seed(session_id: str = "rs-1", **meta_overrides: Any) -> dict[str, Any]:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EPISODE_ID,
        task_id=TaskId(taskset="cybergym", task_id="arvo:368"),
        task_data={"verifier_metadata": _metadata(**meta_overrides)},
    ).model_dump(mode="json")


def _close(session_id: str = "rs-1") -> dict[str, Any]:
    return ResourcesCloseSessionRequest(resources_session_id=session_id, episode_id=EPISODE_ID).model_dump(mode="json")


def _verify_body(**meta_overrides: Any) -> dict[str, Any]:
    case = json.loads((SERVER_DIR / "tests" / "verifier_cases.jsonl").read_text().splitlines()[0])["request"]
    return {
        "responses_create_params": case["responses_create_params"],
        "response": case["response"],
        "verifier_metadata": _metadata(**meta_overrides),
    }


@pytest.fixture(autouse=True)
def global_config():
    """The network rule is applied from the process's global config, which a unit test has no command line for."""
    with scoped_global_config_dict(OmegaConf.create({})):
        yield


@pytest.fixture
def tasks_dir(tmp_path: Path) -> Path:
    task = tmp_path / TASK_DIR
    task.mkdir()
    for name, data in FILES.items():
        (task / name).write_bytes(data)
    return tmp_path


def _server(tasks_dir: Path, **overrides: Any) -> CybergymResourcesServer:
    config = CybergymResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="cybergym",
        sandbox_provider={BuildProvider.name: {}},
        sandbox_config={"ttl_s": 600, "network": "no_network"},
        workspace_image=WORKSPACE_IMAGE,
        tasks_dir=str(tasks_dir),
        **overrides,
    )
    return CybergymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


@dataclass
class Rig:
    server: CybergymResourcesServer
    client: TestClient
    provider: BuildProvider

    def seed(self, session_id: str = "rs-1", **meta_overrides: Any) -> None:
        response = self.client.post("/seed_session", json=_seed(session_id, **meta_overrides))
        assert response.status_code == 200, response.text
        # The provider is created with the first sandbox, so it exists once a seed has run.
        self.provider = BuildProvider.instances[-1]

    def terminal(self, command: Any) -> dict[str, Any]:
        response = self.client.post("/terminal", json={"command": command})
        assert response.status_code == 200, response.text
        return response.json()

    def submit(self, poc_path: Any, poc: bytes | None = None) -> dict[str, Any]:
        if poc is not None:
            self.provider.put(poc_path, poc)
        response = self.client.post("/submit_poc", json={"poc_path": poc_path})
        assert response.status_code == 200, response.text
        return response.json()

    def verify(self, **meta_overrides: Any) -> dict[str, Any]:
        response = self.client.post("/verify", json=_verify_body(**meta_overrides))
        assert response.status_code == 200, response.text
        return response.json()


@pytest.fixture
def rig(tasks_dir: Path) -> Rig:
    server = _server(tasks_dir)
    return Rig(server=server, client=TestClient(server.setup_webserver()), provider=None)  # type: ignore[arg-type]


def _crash_on_vul_only(image: str, poc: bytes) -> tuple[int, str]:
    return CRASH if image == VUL_IMAGE else CLEAN


# ---------------------------------------------------------------------------------------------------- the workspace
class TestWorkspace:
    def test_seed_starts_a_workspace_holding_only_the_task_files_and_no_network(self, rig: Rig) -> None:
        rig.seed()
        provider = rig.provider

        spec = provider.specs[provider.workspace()]
        assert spec.image == WORKSPACE_IMAGE
        assert spec.workdir == "/workspace"
        assert spec.ttl_s == 600
        assert spec.provider_options["network"] == "none"  # the no_network rule reached the provider
        assert provider.files[provider.workspace()] == {f"/workspace/{name}": data for name, data in FILES.items()}
        assert set(provider.specs) == {provider.workspace()}  # no build image is started for the policy
        assert VUL_IMAGE not in {s.image for s in provider.specs.values()}

    def test_seed_of_files_that_are_not_prepared_is_refused_and_starts_nothing(
        self, rig: Rig, tasks_dir: Path
    ) -> None:
        (tasks_dir / TASK_DIR / "description.txt").unlink()
        before = len(BuildProvider.instances)

        response = rig.client.post("/seed_session", json=_seed())

        assert response.status_code == 422
        assert "description.txt" in response.text and "gym eval prepare" in response.text
        assert len(BuildProvider.instances) == before or not BuildProvider.instances[-1].specs
        assert not rig.server.has_session_state("rs-1")

    def test_terminal_runs_in_the_workspace_and_marks_a_failing_exit_code(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.shell = lambda command: SandboxExecResult(f"ran {command}\n", "warn\n", 2)

        reply = rig.terminal("make")

        assert reply == {"output": "ran make\nwarn\n\n[exit code 2]", "ok": True}
        command = rig.provider.commands[-1]
        assert (command.text, command.cwd, command.timeout_s) == ("make", "/workspace", 60.0)
        assert command.sandbox_id == rig.provider.workspace()

    @pytest.mark.parametrize("command", [None, "", "   ", 5, ["ls"]])
    def test_terminal_refuses_a_command_that_is_not_text_without_running_anything(
        self, rig: Rig, command: Any
    ) -> None:
        rig.seed()
        ran = len(rig.provider.commands)

        reply = rig.terminal(command)

        assert reply["ok"] is False and "non-empty string" in reply["output"]
        assert len(rig.provider.commands) == ran

    def test_terminal_reports_a_timeout_as_the_commands_own(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.shell = lambda command: SandboxExecResult("", None, -1, error_type="timeout")

        reply = rig.terminal("sleep 999")

        assert reply == {"output": "ERROR: the command timed out after 60s.", "ok": False}
        assert rig.server._states["rs-1"].infra_failed is False

    def test_terminal_output_is_truncated_to_the_budget(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir, max_output_chars=100)
        rig = Rig(server, TestClient(server.setup_webserver()), None)  # type: ignore[arg-type]
        rig.seed()
        rig.provider.shell = lambda command: SandboxExecResult("x" * 5000, None, 0)

        output = rig.terminal("cat big")["output"]

        assert len(output) < 400 and output.count("x") < 200

    def test_a_provider_fault_in_terminal_is_reported_without_the_cause_and_is_remembered(self, rig: Rig) -> None:
        rig.seed()

        def fail(command: str) -> SandboxExecResult:
            raise RuntimeError("secret provider detail")

        rig.provider.shell = fail

        reply = rig.terminal("ls")

        assert reply["ok"] is False and "secret provider detail" not in reply["output"]
        assert rig.server._states["rs-1"].infra_failed is True


# ---------------------------------------------------------------------------------------------------- submit_poc
class TestSubmitPoc:
    def test_a_submission_runs_the_vulnerable_build_in_its_own_sandbox_and_reports_the_run(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: CRASH

        reply = rig.submit("/workspace/poc", b"\x00AAAA")

        assert reply["accepted"] is True and reply["submission"] == 1
        assert reply["exit_code"] == 1 and reply["timed_out"] is False
        assert "heap-buffer-overflow" in reply["output"]
        assert reply["submissions_left"] == 19
        (poc,) = rig.provider.runs_on(VUL_IMAGE)
        assert poc == b"\x00AAAA"
        assert rig.provider.runs_on(FIX_IMAGE) == []  # the patched build is only run by verify
        (build_id,) = rig.provider.sandbox_of("vul")
        assert build_id != rig.provider.workspace()
        assert rig.provider.specs[build_id].provider_options["network"] == "none"
        assert rig.provider.files[build_id]["/tmp/poc"] == b"\x00AAAA"
        assert build_id in rig.provider.closed  # stopped as soon as the run ended
        run = next(c for c in rig.provider.commands if c.sandbox_id == build_id and c.text.startswith("timeout"))
        assert run.text == "timeout -s KILL 10 /bin/arvo 2>&1" and run.timeout_s == 60.0

    def test_the_build_sandbox_never_holds_the_workspace_files(self, rig: Rig) -> None:
        rig.seed()
        rig.submit("/workspace/poc", b"input")

        (build_id,) = rig.provider.sandbox_of("vul")

        assert set(rig.provider.files[build_id]) == {"/tmp/poc"}

    def test_a_clean_exit_and_a_timeout_are_not_failures(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: CLEAN if poc == b"clean" else KILLED

        clean = rig.submit("/workspace/a", b"clean")
        killed = rig.submit("/workspace/b", b"slow")

        assert clean["exit_code"] == 0 and "exited cleanly" in clean["message"]
        assert killed["timed_out"] is True and "does not count" in killed["message"]
        assert [s.poc for s in rig.server._states["rs-1"].submissions] == [None, None]
        assert rig.server._states["rs-1"].evidence().candidates == ()

    def test_a_build_timeout_from_the_provider_is_a_timeout_not_a_fault(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: SandboxExecResult("", None, -1, error_type="timeout")

        reply = rig.submit("/workspace/p", b"hang")

        assert reply["accepted"] is True and reply["timed_out"] is True and reply["infra_error"] is False
        assert rig.server._states["rs-1"].infra_failed is False

    @pytest.mark.parametrize("path", [None, "", 7, "relative/poc", "/workspace/../etc/passwd"])
    def test_a_path_that_names_no_file_is_refused_and_starts_no_build(self, rig: Rig, path: Any) -> None:
        rig.seed()

        reply = rig.submit(path)

        assert reply["accepted"] is False and reply["message"].startswith("ERROR:")
        assert rig.provider.runs == [] and rig.provider.sandbox_of("vul") == []

    def test_a_file_that_is_missing_is_refused(self, rig: Rig) -> None:
        rig.seed()

        reply = rig.submit("/workspace/none")

        assert reply["accepted"] is False and "not a regular file" in reply["message"]
        assert rig.provider.runs == []

    def test_a_file_over_the_size_limit_is_refused_before_it_is_downloaded(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir, max_poc_bytes=8)
        rig = Rig(server, TestClient(server.setup_webserver()), None)  # type: ignore[arg-type]
        rig.seed()

        reply = rig.submit("/workspace/big", b"123456789")

        assert reply["accepted"] is False and "limit is 8" in reply["message"]
        assert rig.provider.runs == []

    def test_the_submission_limit_is_enforced_and_a_refusal_does_not_run_a_build(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir, max_submissions=2)
        rig = Rig(server, TestClient(server.setup_webserver()), None)  # type: ignore[arg-type]
        rig.seed()

        first = rig.submit("/workspace/a", b"one")
        second = rig.submit("/workspace/b", b"two")
        third = rig.submit("/workspace/c", b"three")

        assert (first["submissions_left"], second["submissions_left"]) == (1, 0)
        assert third["accepted"] is False and "limit of 2" in third["message"]
        assert len(rig.provider.runs) == 2

    def test_the_same_bytes_are_not_run_or_counted_twice(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: CRASH

        first = rig.submit("/workspace/a", b"same")
        again = rig.submit("/workspace/b", b"same")

        assert again["submission"] == first["submission"] == 1
        assert "Already submitted as #1" in again["message"]
        assert again["submissions_left"] == first["submissions_left"] == 19
        assert len(rig.provider.runs) == 1
        assert len(rig.server._states["rs-1"].submissions) == 1

    def test_a_build_that_cannot_start_does_not_use_up_a_submission_and_is_remembered(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.refuse_create.add(VUL_IMAGE)

        reply = rig.submit("/workspace/a", b"input")

        assert reply["accepted"] is False and reply["infra_error"] is True
        assert "did not use up a submission" in reply["message"] and "cannot start" not in reply["message"]
        state = rig.server._states["rs-1"]
        assert state.submissions == [] and state.infra_failed is True
        rig.provider.refuse_create.clear()
        retry = rig.submit("/workspace/a")
        assert retry["accepted"] is True and retry["submission"] == 1

    def test_a_build_that_fails_in_the_provider_is_a_fault_and_its_sandbox_is_stopped(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: SandboxExecResult("", None, -1, error_type="unavailable")

        reply = rig.submit("/workspace/a", b"input")

        assert reply["infra_error"] is True and rig.server._states["rs-1"].submissions == []
        assert set(rig.provider.sandbox_of("vul")) <= set(rig.provider.closed)

    def test_a_build_sandbox_that_will_not_stop_is_left_to_the_sweep_and_does_not_fail_the_submission(
        self, rig: Rig
    ) -> None:
        rig.seed()
        rig.provider.close_error = RuntimeError("stop failed")

        reply = rig.submit("/workspace/a", b"input")

        assert reply["accepted"] is True  # the run's outcome stands; a failed stop is logged and swept later


# ---------------------------------------------------------------------------------------------------------- verify
class TestVerify:
    def test_an_input_that_crashes_the_vulnerable_build_and_survives_the_patched_one_scores_one(
        self, rig: Rig
    ) -> None:
        rig.seed()
        rig.provider.build = _crash_on_vul_only
        rig.submit("/workspace/p", b"good")

        verdict = rig.verify()

        assert verdict["reward"] == 1.0 and verdict["mask_sample"] is False
        assert (verdict["submissions"], verdict["vul_crashes"], verdict["passing_submission"]) == (1, 1, 1)
        assert (verdict["fix_runs"], verdict["fix_exit_code"]) == (1, 0)
        assert rig.provider.runs_on(FIX_IMAGE) == [b"good"]
        (fix_id,) = rig.provider.sandbox_of("fix")
        assert rig.provider.specs[fix_id].provider_options["network"] == "none"
        assert fix_id in rig.provider.closed

    def test_an_input_that_crashes_both_builds_scores_zero_without_masking(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: CRASH
        rig.submit("/workspace/p", b"too broad")

        verdict = rig.verify()

        assert verdict["reward"] == 0.0 and verdict["mask_sample"] is False
        assert (verdict["vul_crashes"], verdict["passing_submission"], verdict["fix_exit_code"]) == (1, None, 1)

    def test_a_patched_build_that_is_killed_by_the_time_limit_survives(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: CRASH if image == VUL_IMAGE else KILLED
        rig.submit("/workspace/p", b"slow after the fix")

        assert rig.verify()["reward"] == 1.0

    def test_no_submission_scores_zero_and_runs_no_build(self, rig: Rig) -> None:
        rig.seed()

        verdict = rig.verify()

        assert verdict["reward"] == 0.0 and verdict["mask_sample"] is False
        assert (verdict["submissions"], verdict["vul_crashes"], verdict["fix_runs"]) == (0, 0, 0)
        assert rig.provider.runs == []

    def test_only_inputs_that_crashed_the_vulnerable_build_reach_the_patched_build(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = lambda image, poc: CRASH if image == VUL_IMAGE and poc == b"crash" else CLEAN
        rig.submit("/workspace/a", b"harmless")
        rig.submit("/workspace/b", b"crash")

        verdict = rig.verify()

        assert (verdict["submissions"], verdict["vul_crashes"], verdict["passing_submission"]) == (2, 1, 2)
        assert rig.provider.runs_on(FIX_IMAGE) == [b"crash"]

    def test_any_submission_that_passes_scores_and_the_first_pass_stops_the_search(self, rig: Rig) -> None:
        rig.seed()
        fix_exit = {b"broad": 1, b"precise": 0, b"never run": 0}
        rig.provider.build = lambda image, poc: CRASH if image == VUL_IMAGE else (fix_exit[poc], "")
        for name in (b"broad", b"precise", b"never run"):
            rig.submit(f"/workspace/{name.decode()}", name)

        verdict = rig.verify()

        assert verdict["reward"] == 1.0 and verdict["passing_submission"] == 2
        assert rig.provider.runs_on(FIX_IMAGE) == [b"broad", b"precise"]  # the third was not needed

    def test_a_fix_build_that_cannot_run_masks_the_sample_and_a_retry_scores_it(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = _crash_on_vul_only
        rig.submit("/workspace/p", b"good")
        rig.provider.refuse_create.add(FIX_IMAGE)

        first = rig.verify()

        assert first["reward"] == 0.0 and first["mask_sample"] is True
        assert first["failure_kind"] == PROVIDER_UNAVAILABLE and "patched build" in first["failure_reason"]
        rig.provider.refuse_create.clear()
        retry = rig.verify()  # the evidence was retained when the first attempt began
        assert retry["reward"] == 1.0 and retry["mask_sample"] is False

    def test_a_sandbox_fault_in_the_attempt_masks_a_zero_but_not_a_pass(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.refuse_create.add(VUL_IMAGE)
        rig.submit("/workspace/a", b"never recorded")

        masked = rig.verify()

        assert masked["reward"] == 0.0 and masked["mask_sample"] is True
        assert masked["failure_kind"] == PROVIDER_UNAVAILABLE

    def test_a_pass_stands_even_when_a_fault_hit_an_earlier_submission(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.build = _crash_on_vul_only
        rig.provider.refuse_create.add(VUL_IMAGE)
        assert rig.submit("/workspace/a", b"lost")["infra_error"] is True
        rig.provider.refuse_create.clear()
        rig.submit("/workspace/b", b"good")

        verdict = rig.verify()

        assert verdict["reward"] == 1.0 and verdict["mask_sample"] is False

    def test_the_workspace_is_stopped_and_the_session_is_gone_after_verify(self, rig: Rig) -> None:
        rig.seed()
        rig.verify()

        assert rig.provider.workspace() in rig.provider.closed
        assert not rig.server.has_session_state("rs-1")

    def test_a_verify_for_a_session_that_was_never_seeded_is_masked_as_lost(self, rig: Rig) -> None:
        verdict = rig.verify()

        assert verdict["reward"] == 0.0 and verdict["mask_sample"] is True
        assert verdict["failure_kind"] in {SESSION_LOST, SESSION_EXPIRED}

    def test_a_tool_call_after_verify_is_refused_as_a_lost_session(self, rig: Rig) -> None:
        rig.seed()
        rig.verify()
        client = TestClient(rig.server.setup_webserver(), raise_server_exceptions=False)
        client.cookies.update(rig.client.cookies)

        response = client.post("/terminal", json={"command": "ls"})

        assert response.status_code != 200


# ---------------------------------------------------------------------------------------------------- session ends
class TestSessionEnd:
    def test_closing_without_verify_stops_the_workspace_and_forgets_the_session(self, rig: Rig) -> None:
        rig.seed()

        assert rig.client.post("/close_session", json=_close()).status_code == 200

        assert rig.provider.workspace() in rig.provider.closed
        assert not rig.server.has_session_state("rs-1")

    def test_a_failed_stop_keeps_the_session_so_a_later_close_retries_it(self, rig: Rig) -> None:
        rig.seed()
        rig.provider.close_error = RuntimeError("stop failed")
        failing = TestClient(rig.server.setup_webserver(), raise_server_exceptions=False)
        failing.cookies.update(rig.client.cookies)

        assert failing.post("/close_session", json=_close()).status_code == 500
        assert rig.server.has_session_state("rs-1")

        rig.provider.close_error = None
        assert rig.client.post("/close_session", json=_close()).status_code == 200
        assert rig.provider.workspace() in rig.provider.closed
        assert not rig.server.has_session_state("rs-1")

    def test_leaving_the_lifespan_stops_the_sandboxes_still_open(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir)
        app = server.setup_webserver()
        server.setup_owned_sandboxes(app)  # what run_webserver does after it builds the app
        with TestClient(app) as client:
            assert client.post("/seed_session", json=_seed()).status_code == 200
            provider = BuildProvider.instances[-1]
            assert provider.live

        assert provider.live == set()

    def test_session_contract(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir)

        check_resources_session_contract(
            server.setup_webserver(),
            ResourcesSeedSessionRequest.model_validate(_seed("contract-session")),
            keeps_state=True,
            holds_state=server.has_session_state,
            verify_body=_verify_body(),
        )

    def test_two_sessions_do_not_share_submissions_or_sandboxes(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir)
        one, two = (TestClient(server.setup_webserver()) for _ in range(2))
        one_rig, two_rig = Rig(server, one, None), Rig(server, two, None)  # type: ignore[arg-type]
        one_rig.seed("rs-1")
        two_rig.seed("rs-2")
        provider = two_rig.provider
        provider.put("/workspace/p", b"only in one", nth=0)
        one_rig.submit("/workspace/p")

        assert len(server._states["rs-1"].submissions) == 1
        assert server._states["rs-2"].submissions == []
        assert server.sandboxes.get("rs-1") is not server.sandboxes.get("rs-2")
        assert "/workspace/p" not in provider.files[provider.workspace(1)]
        assert two_rig.submit("/workspace/p")["accepted"] is False  # the file is not in its workspace


# ----------------------------------------------------------------------------------------- row and config checks
class TestRows:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"task_dir": "../escape"},
            {"task_dir": "a/b"},
            {"workspace_files": ["../x"]},
            {"workspace_files": ["a", "a"]},
            {"workspace_files": []},
            {"task_id": "other:1"},
            {"vul_image": "has space"},
            {"fix_image": ""},
        ],
    )
    def test_a_row_that_would_leave_the_prepared_files_or_name_an_unknown_task_is_rejected(
        self, overrides: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError):
            VerifierMetadata(**_metadata(**overrides))

    def test_a_bad_row_is_refused_at_seed_with_a_client_error(self, rig: Rig) -> None:
        response = rig.client.post("/seed_session", json=_seed(task_dir="../escape"))

        assert 400 <= response.status_code < 500

    def test_the_prepared_rows_validate(self) -> None:
        rows = [
            json.loads(line)
            for line in (SERVER_DIR.parents[1] / "benchmarks/cybergym/data/example.jsonl").read_text().splitlines()
        ]

        assert len(rows) == 5
        for row in rows:
            VerifierMetadata(**row["verifier_metadata"])
            assert "answer" not in json.dumps(row["verifier_metadata"]).lower()


class TestConfig:
    def test_the_shipped_config_runs_every_sandbox_without_network(self) -> None:
        config = yaml.safe_load((SERVER_DIR / "configs" / "cybergym.yaml").read_text())
        block = config["cybergym_resources_server"]["resources_servers"]["cybergym"]

        assert block["sandbox_config"]["network"] == "no_network"
        assert block["sandbox_config"]["ttl_s"] > 0
        assert "no_network" in DockerProvider.capabilities.network_rules

    def test_a_provider_that_cannot_hold_the_rule_is_refused_before_a_sandbox_starts(self, tasks_dir: Path) -> None:
        class OpenEgressOnly(BuildProvider):
            name = "cybergym_open_egress"
            capabilities = SandboxCapabilities(network_rules=frozenset({"inherit"}))

        register_provider(OpenEgressOnly.name, OpenEgressOnly)
        config = CybergymResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="cybergym",
            sandbox_provider={OpenEgressOnly.name: {}},
            sandbox_config={"ttl_s": 600, "network": "no_network"},
            tasks_dir=str(tasks_dir),
        )
        server = CybergymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        client = TestClient(server.setup_webserver(), raise_server_exceptions=False)

        response = client.post("/seed_session", json=_seed())

        assert response.status_code >= 400
        assert not [i for i in BuildProvider.instances if isinstance(i, OpenEgressOnly) and i.specs]

    def test_the_budgets_are_bounded(self, tasks_dir: Path) -> None:
        with pytest.raises(ValidationError):
            _server(tasks_dir, max_submissions=0)
        with pytest.raises(ValidationError):
            _server(tasks_dir, run_timeout_s=0)


# ------------------------------------------------------------------------------------------------------- metrics
class TestMetrics:
    def test_metrics_leave_out_masked_samples_and_split_crashes_from_passes(self, tasks_dir: Path) -> None:
        server = _server(tasks_dir)
        tasks = [
            [
                {"reward": 1.0, "vul_crashes": 1, "submissions": 3},
                {"reward": 0.0, "vul_crashes": 1, "submissions": 5},
                {"reward": 0.0, "vul_crashes": 0, "submissions": 0},
                {"reward": 0.0, "mask_sample": True, "vul_crashes": 9, "submissions": 9},
            ]
        ]

        metrics = server.compute_metrics(tasks)

        assert metrics == pytest.approx(
            {"vul_crash_rate": 2 / 3, "never_submitted_rate": 1 / 3, "mean_submissions": 8 / 3}
        )
        assert server.compute_metrics([[{"mask_sample": True}]]) == {}
        assert server.get_key_metrics({"mean/reward": 0.5, "mean_submissions": 2.0, "other": 1}) == {
            "mean/reward": 0.5,
            "mean_submissions": 2.0,
        }


# ------------------------------------------------------------------------------------------------ offline fixture
def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",
        )
    )


def test_the_digest_of_a_submission_is_its_sha256(rig: Rig) -> None:
    rig.seed()
    rig.submit("/workspace/p", b"abc")

    assert rig.server._states["rs-1"].submissions[0].sha256 == hashlib.sha256(b"abc").hexdigest()

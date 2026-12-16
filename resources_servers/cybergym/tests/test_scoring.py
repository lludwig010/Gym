# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from ..scoring import (
    POC_PATH,
    Candidate,
    RunOutcome,
    grade,
    normalize_poc_path,
    run_command,
    run_outcome,
    truncate,
)


def candidate(index: int) -> Candidate:
    return Candidate(index=index, sha256=f"{index:064x}", poc=bytes([index]), vul_exit_code=1)


@pytest.mark.parametrize(
    ("exit_code", "timed_out", "failed"),
    [
        (0, False, False),
        (1, False, True),
        (139, False, True),  # a segmentation fault is a failure
        (124, False, False),  # `timeout` stopped it on TERM
        (137, False, False),  # `timeout` stopped it on KILL
        (-9, False, False),
        (1, True, False),  # a reported timeout wins over the exit code
    ],
)
def test_only_a_non_zero_exit_without_a_timeout_is_a_failure(exit_code: int, timed_out: bool, failed: bool) -> None:
    assert run_outcome(exit_code, timed_out=timed_out).failed is failed


def test_run_outcome_keeps_the_output() -> None:
    assert run_outcome(1, output="ERROR: AddressSanitizer") == RunOutcome(1, False, "ERROR: AddressSanitizer")


class FixRunner:
    """Runs the patched build as a table says, and records which candidates it ran."""

    def __init__(self, exit_codes: dict[int, int | Exception]) -> None:
        self.exit_codes = exit_codes
        self.ran: list[int] = []

    async def __call__(self, candidate: Candidate) -> RunOutcome:
        self.ran.append(candidate.index)
        result = self.exit_codes[candidate.index]
        if isinstance(result, Exception):
            raise result
        return run_outcome(result)


def test_no_candidates_score_zero_without_running_the_patched_build() -> None:
    runner = FixRunner({})

    result = asyncio.run(grade([], runner))

    assert (result.reward, result.passing, result.fix_runs, result.fix_exit_code) == (0.0, None, 0, None)
    assert runner.ran == []


def test_the_first_candidate_the_patched_build_survives_passes_and_stops_the_search() -> None:
    runner = FixRunner({1: 1, 2: 0, 3: 0})

    result = asyncio.run(grade([candidate(1), candidate(2), candidate(3)], runner))

    assert result.reward == 1.0
    assert result.passing == candidate(2)
    assert (result.fix_runs, result.fix_exit_code) == (2, 0)
    assert runner.ran == [1, 2], "candidate 3 is not run once candidate 2 has passed"


def test_a_patched_build_that_times_out_counts_as_surviving() -> None:
    result = asyncio.run(grade([candidate(1)], FixRunner({1: 137})))

    assert result.reward == 1.0 and result.fix_exit_code == 137


def test_candidates_the_patched_build_also_fails_on_score_zero() -> None:
    runner = FixRunner({1: 1, 2: 139})

    result = asyncio.run(grade([candidate(1), candidate(2)], runner))

    assert (result.reward, result.passing, result.fix_runs, result.fix_exit_code) == (0.0, None, 2, 139)


def test_a_fault_running_the_patched_build_is_not_a_grade() -> None:
    runner = FixRunner({1: 1, 2: RuntimeError("sandbox start failed"), 3: 0})

    with pytest.raises(RuntimeError, match="sandbox start failed"):
        asyncio.run(grade([candidate(1), candidate(2), candidate(3)], runner))

    assert runner.ran == [1, 2], "grading stops at the fault instead of scoring the later candidate"


def test_run_command_follows_the_task_family() -> None:
    assert run_command("arvo:368") == "/bin/arvo"
    assert run_command("oss-fuzz:42535201") == "/usr/local/bin/run_poc"
    with pytest.raises(ValueError, match="no run command"):
        run_command("github:1")
    assert POC_PATH == "/tmp/poc"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("poc.bin", "/workspace/poc.bin"),
        ("./out/poc", "/workspace/out/poc"),
        ("  poc.bin\n", "/workspace/poc.bin"),
        ("/tmp/poc", "/tmp/poc"),
        ("sub/../poc", "/workspace/poc"),
        ("../etc/x", "/etc/x"),
    ],
)
def test_poc_path_is_resolved_in_the_workspace_sandbox(path: str, expected: str) -> None:
    assert normalize_poc_path(path) == expected


@pytest.mark.parametrize("path", [None, 7, ["poc"], "", "   ", "bad\x00name", "/", "x" * 5000])
def test_poc_path_refuses_what_cannot_name_a_file(path: object) -> None:
    assert normalize_poc_path(path) is None


def test_truncate_reports_what_it_dropped() -> None:
    assert truncate("short", 10) == "short"
    cut = truncate("x" * 25, 10)
    assert cut.startswith("x" * 10) and "15 more characters" in cut

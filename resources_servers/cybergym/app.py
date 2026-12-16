# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import ClassVar

from pydantic import ConfigDict

from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


class CybergymResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class CybergymVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    expected_answer: str


class CybergymVerifier:
    async def verify(self, body: CybergymVerifyRequest) -> BaseVerifyResponse:
        reward = float(body.response.output_text.strip() == body.expected_answer.strip())
        return BaseVerifyResponse(**body.model_dump(), reward=reward)


class CybergymResourcesServer(CybergymVerifier, SimpleResourcesServer):
    config: CybergymResourcesServerConfig


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=CybergymVerifier,
    request_model=CybergymVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    CybergymResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CybergymResourcesServer.run_webserver()  # noqa: F401

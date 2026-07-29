import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER = REPO_ROOT / ".github/scripts/verify-vast-runtime.sh"
WORKFLOW = REPO_ROOT / ".github/workflows/build-vast-runtime.yml"
PENDING_SENTINEL = "UNSET_PENDING_RUN_30494731402"
PUBLISHED_IMAGE_DIGEST = "sha256:64d056fed2fb79e39ebcf2fd5d4d0632164b3cfea881acf8628160ebfe3ff524"
PUBLISHED_MILVUS_BINARY_SHA256 = "c66243783e8db4644795203167bb62d92fbfc4fbd26d9f7157450ba786241e26"


def run_provenance_validation(
    overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    step = next(
        item
        for item in workflow["jobs"]["verify"]["steps"]
        if item.get("name") == "Validate immutable published-image inputs"
    )
    environment = {
        "PATH": os.defpath,
        **{key: str(value) for key, value in workflow["env"].items()},
        "INPUT_TAG": str(workflow["env"]["PUBLISHED_IMAGE_DIGEST"]),
        "INPUT_SOURCE_REPOSITORY": str(workflow["env"]["PUBLISHED_IMAGE_SOURCE_REPOSITORY"]),
        "INPUT_SOURCE_COMMIT": str(workflow["env"]["PUBLISHED_IMAGE_SOURCE_COMMIT"]),
        "GITHUB_REPOSITORY": str(workflow["env"]["PUBLISHED_IMAGE_SOURCE_REPOSITORY"]),
        "GITHUB_OUTPUT": os.devnull,
    }
    environment.update(overrides or {})
    return subprocess.run(
        ["bash"],
        input=step["run"],
        capture_output=True,
        check=False,
        cwd=REPO_ROOT,
        env=environment,
        text=True,
    )


@pytest.fixture
def redaction_cases() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    presigned = (
        "https://objects.example.invalid/model?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=presigned-credential-fixture%2F20260730%2Fregion%2Fs3%2Faws4_request"
        "&X-Amz-Signature=presigned-signature-fixture"
        "&X-Amz-Security-Token=presigned-token-fixture%2Fwith%2Bencoding"
        "&response-content-type=application%2Foctet-stream"
    )
    lines = (
        "Authorization:Bearer bearer-colon-tight-fixture",
        "Authorization : Bearer bearer-colon-spaced-fixture",
        "Authorization=Basic basic-equals-tight-fixture",
        "Authorization = Basic basic-equals-spaced-fixture",
        '{"token" : "double quoted fixture with spaces"}',
        "{'api_key' = 'single quoted fixture with spaces'}",
        "AWS_SECRET_ACCESS_KEY = unquoted fixture with spaces",
        "prefix Bearer bare-bearer-fixture",
        "prefix Basic bare-basic-fixture",
        "https://fixture-user:fixture-password@example.invalid/path",
        presigned,
    )
    expected = (
        "Authorization:[REDACTED]",
        "Authorization : [REDACTED]",
        "Authorization=[REDACTED]",
        "Authorization = [REDACTED]",
        '{"token" : "[REDACTED]"}',
        "{'api_key' = '[REDACTED]'}",
        "AWS_SECRET_ACCESS_KEY = [REDACTED]",
        "prefix Bearer [REDACTED]",
        "prefix Basic [REDACTED]",
        "https://[REDACTED]@example.invalid/path",
        (
            "https://objects.example.invalid/model?X-Amz-Algorithm=AWS4-HMAC-SHA256"
            "&X-Amz-Credential=[REDACTED]"
            "&X-Amz-Signature=[REDACTED]"
            "&X-Amz-Security-Token=[REDACTED]"
            "&response-content-type=application%2Foctet-stream"
        ),
    )
    payloads = (
        "bearer-colon-tight-fixture",
        "bearer-colon-spaced-fixture",
        "basic-equals-tight-fixture",
        "basic-equals-spaced-fixture",
        "double quoted fixture with spaces",
        "single quoted fixture with spaces",
        "unquoted fixture with spaces",
        "bare-bearer-fixture",
        "bare-basic-fixture",
        "fixture-user",
        "fixture-password",
        "presigned-credential-fixture",
        "presigned-signature-fixture",
        "presigned-token-fixture",
    )
    return lines, expected, payloads


def test_image_workflow_is_exact_digest_verify_only():
    workflow = WORKFLOW.read_text(encoding="utf-8")

    for pin in (
        "PUBLISHED_IMAGE_BUILDER_COMMIT: 8ebd7e9fdc63a00e82219e56875da0b0af3e175e",
        "PUBLISHED_IMAGE_CONTEXT_TREE: 247338366c0c671741401b10c64f698c43971981",
        "PUBLISHED_IMAGE_SOURCE_REPOSITORY: segyulee/s2cs-vast-runtime-build",
        "PUBLISHED_IMAGE_SOURCE_COMMIT: 8ebd7e9fdc63a00e82219e56875da0b0af3e175e",
        f"PUBLISHED_IMAGE_DIGEST: {PUBLISHED_IMAGE_DIGEST}",
        "PUBLISHED_MILVUS_SOURCE_COMMIT: 148c06a44f018e8407ab22e6655173c602cafd41",
        "PUBLISHED_MILVUS_LOOPBACK_PATCH_SHA256: debc71bc706fe8348b7d85fce8ce6e06088a4eacc6ff72846120ab6072233184",
        "PUBLISHED_MILVUS_BUILDER_IMAGE: milvusdb/milvus-env:ubuntu22.04-20260318-39568a2@sha256:0c05f0e079e430777f5c8f9ef2564d416151bc806a7f665b4f2f87bcaf57b3e5",
        f"PUBLISHED_MILVUS_BINARY_SHA256: {PUBLISHED_MILVUS_BINARY_SHA256}",
        "PUBLISHED_MILVUS_GUARD_SHA256: aba76a7783e6982b0629fe5474bd92b08081719f7b66ea4296d8ef78dd16c75b",
        "PUBLISHED_MILVUS_START_SHA256: 65609d9a70a41e9862d6d1af9cbef30eeefc255cdb633535fcc08a006ed9d4e2",
        "PUBLISHED_MILVUS_CONFIG_SHA256: 8ba01106e159686f19e84d0252ca5d650e0c9350312577aaebd8cdb739180afc",
    ):
        assert pin in workflow
    assert "default: 8ebd7e9fdc63a00e82219e56875da0b0af3e175e" in workflow
    assert "Exact outputs from successful build run 30494731402" in workflow
    assert workflow.count(PENDING_SENTINEL) == 2
    assert "ghcr.io/token?scope=repository:" in workflow
    assert "docker-content-digest:" in workflow
    assert "INPUT_TAG: ${{ inputs.tag }}" in workflow
    assert 'test "${INPUT_TAG}" = "${PUBLISHED_IMAGE_DIGEST}"' in workflow
    assert "docker/build-push-action" not in workflow
    assert "docker/login-action" not in workflow
    assert "docker push" not in workflow
    assert "packages: write" not in workflow
    assert "api.github.com/user/packages" not in workflow
    assert "timeout-minutes: 30" in workflow
    assert "actions/checkout@11d5960a326750d5838078e36cf38b85af677262" in workflow
    assert "actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02" in workflow
    assert "actions/checkout@v4" not in workflow
    assert "actions/upload-artifact@v4" not in workflow
    assert "fetch-depth: 0" in workflow
    assert 'test "${GITHUB_REPOSITORY}" = "${PUBLISHED_IMAGE_SOURCE_REPOSITORY}"' in workflow
    assert 'test "${PUBLISHED_IMAGE_BUILDER_COMMIT}" = "${PUBLISHED_IMAGE_SOURCE_COMMIT}"' in workflow
    assert 'git cat-file -e "${PUBLISHED_IMAGE_BUILDER_COMMIT}^{commit}"' in workflow
    assert 'git rev-parse "${PUBLISHED_IMAGE_BUILDER_COMMIT}^{tree}"' in workflow
    assert 'test "${actual_context_tree}" = "${PUBLISHED_IMAGE_CONTEXT_TREE}"' in workflow


def test_workflow_provenance_accepts_exact_published_outputs():
    result = run_provenance_validation()

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "overrides",
    (
        {"INPUT_TAG": f"sha256:{'0' * 64}"},
        {"INPUT_SOURCE_REPOSITORY": "example.invalid/wrong-repository"},
        {"INPUT_SOURCE_COMMIT": "0" * 40},
        {"GITHUB_REPOSITORY": "example.invalid/wrong-repository"},
        {"PUBLISHED_IMAGE_BUILDER_COMMIT": "f" * 40},
        {"PUBLISHED_IMAGE_CONTEXT_TREE": "0" * 40},
        {"PUBLISHED_IMAGE_DIGEST": PENDING_SENTINEL},
        {"PUBLISHED_MILVUS_BINARY_SHA256": PENDING_SENTINEL},
    ),
    ids=(
        "wrong-digest",
        "wrong-source-repository",
        "wrong-source-commit",
        "wrong-workflow-repository",
        "wrong-builder-commit",
        "wrong-context-tree",
        "digest-sentinel",
        "binary-sentinel",
    ),
)
def test_workflow_provenance_rejects_wrong_or_unset_inputs(overrides: dict[str, str]):
    result = run_provenance_validation(overrides)

    assert result.returncode != 0


def test_published_image_verifier_checks_full_guarded_lifecycle():
    verifier = VERIFIER.read_text(encoding="utf-8")

    assert "EXPECTED_PORTS=(9091 19529 19530 21123 21124 22125 22222)" in verifier
    assert 'Path("/proc").glob("[0-9]*/fd")' in verifier
    assert "unexpected namespace Milvus listeners" in verifier
    assert "owners != {pid}" in verifier
    assert "unexpected PID-owned Milvus listeners" in verifier
    assert "outer_interface_unreachable=" in verifier
    assert 'consistency_level="Strong"' in verifier
    for operation in (
        "client.query(",
        "client.search(",
        "client.upsert(",
        "client.delete(",
    ):
        assert operation in verifier
    assert "STABILITY_SECONDS" in verifier
    assert "restart milvus" in verifier
    assert "Milvus PID did not change after supervised restart" in verifier
    assert 'kill -TERM "${guard_pid}"' in verifier
    assert "success=0" in verifier
    assert "Milvus did not fail closed within 45 seconds" in verifier
    assert 'assert_pid_absent "${first_guard_pid}" "old loopback guard"' in verifier
    assert 'assert_pid_absent "${second_guard_pid}" "restarted loopback guard"' in verifier
    assert "guard_fail_closed_no_autorestart=passed" in verifier


def test_published_image_verifier_bounds_external_operations():
    verifier = VERIFIER.read_text(encoding="utf-8")

    assert "timeout --signal=TERM --kill-after=5s 120s python" in verifier
    assert "operation_timeout = 20" in verifier
    assert verifier.count("timeout=operation_timeout") >= 13
    assert "timeout --signal=TERM --kill-after=30s 15m docker pull" in verifier
    assert "timeout --signal=TERM --kill-after=60s 12m" in verifier
    assert "docker run --rm --stop-timeout 45" in verifier


def test_diagnostic_redactor_covers_header_mapping_and_auth_schemes(
    redaction_cases: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
):
    lines, expected, payloads = redaction_cases
    result = subprocess.run(
        [VERIFIER, "--redact-stdin"],
        input="\n".join(lines) + "\n",
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert tuple(result.stdout.splitlines()) == expected
    for payload in payloads:
        assert payload not in result.stdout

    self_test = subprocess.run(
        [VERIFIER, "--self-test-redaction"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert self_test.returncode == 0, self_test.stderr

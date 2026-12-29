"""Deterministic unit tests for scripts/validate_release_tag.py (Part 8)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_release_tag.py"
_SPEC = importlib.util.spec_from_file_location("validate_release_tag", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
evaluate_release = _MOD.evaluate_release

_SHA = "2874688abcdef0123456789".ljust(40, "0")


def test_accepts_stable_semver_and_advances_latest() -> None:
    res = evaluate_release(
        event_name="push",
        git_ref="refs/tags/v0.1.0",
        sha=_SHA,
        existing_tags=[],
    )
    assert res["valid"] is True
    assert res["do_push"] is True
    assert res["is_prerelease"] is False
    assert res["should_update_latest"] is True
    assert res["image_tags"] == ["0.1.0", "sha-2874688", "0.1"]


def test_prerelease_accepted_but_never_advances_latest() -> None:
    res = evaluate_release(
        event_name="push",
        git_ref="refs/tags/v0.2.0-rc.1",
        sha=_SHA,
        existing_tags=["v0.1.0"],
    )
    assert res["valid"] is True
    assert res["is_prerelease"] is True
    assert res["should_update_latest"] is False
    assert "0.2" not in res["image_tags"]


def test_older_stable_patch_does_not_downgrade_latest() -> None:
    res = evaluate_release(
        event_name="push",
        git_ref="refs/tags/v0.1.2",
        sha=_SHA,
        existing_tags=["v0.1.0", "v0.2.0"],
    )
    assert res["valid"] is True
    assert res["do_push"] is True
    assert res["should_update_latest"] is False


def test_rejects_malformed_and_forbidden_tags_and_overrides() -> None:
    for bad in (
        "latest", "stable", "main", "production", "v1", "v1.2", "v1.2.3.4", "v1.2.3-",
        "v1.2.3-foo.1", "../evil", "v01.0.0", "v1.2.3\n", "v1.2.3-rc.01", "v1.2.3+build",
        "v1.2.3; pwd", "v1.2.3" + "0" * 128,
    ):
        res = evaluate_release(
            event_name="workflow_dispatch",
            git_ref="refs/heads/main",
            sha=_SHA,
            dispatch_tag=bad,
            publish_requested=True,
        )
        assert res["valid"] is False, f"Expected rejection for {bad}"
        assert res["do_push"] is False


@pytest.mark.parametrize("event", ["pull_request", "pull_request_target"])
def test_rejects_pull_requests_and_unapproved_branches(event: str) -> None:
    pr = evaluate_release(
        event_name=event,
        git_ref="refs/pull/1/merge",
        sha=_SHA,
    )
    assert pr["valid"] is False and pr["do_push"] is False

    branch = evaluate_release(
        event_name="workflow_dispatch",
        git_ref="refs/heads/feature/unreviewed",
        sha=_SHA,
        dispatch_tag="v0.1.0",
        publish_requested=True,
    )
    assert branch["valid"] is False and branch["do_push"] is False


def test_dry_run_dispatch_without_tag_never_publishes() -> None:
    res = evaluate_release(
        event_name="workflow_dispatch",
        git_ref="refs/heads/main",
        sha=_SHA,
        dispatch_tag="",
        publish_requested=False,
    )
    assert res["valid"] is True
    assert res["do_push"] is False
    assert res["should_update_latest"] is False


def test_revalidate_after_new_stable_tag_and_reverse_completion() -> None:
    tags = ["v1.0.0"]

    def decide(tag):
        return evaluate_release(event_name="push", git_ref=f"refs/tags/{tag}", sha=_SHA, existing_tags=tags)

    assert decide("v1.0.0")["should_update_latest"] is True
    tags.append("v1.1.0")
    assert decide("v1.1.0")["should_update_latest"] is True
    assert decide("v1.0.0")["should_update_latest"] is False
    assert decide("v2.0.0-rc.1")["should_update_latest"] is False
    tags.append("v1.0.1")
    assert "1.0" not in decide("v1.0.0")["image_tags"]


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/tags/v1.0.0"])
def test_dispatch_older_tag_and_reject_conflicting_override(ref) -> None:
    result = evaluate_release(
        event_name="workflow_dispatch", git_ref=ref, dispatch_tag="1.0.0",
        publish_requested=True, sha=_SHA, existing_tags=["v1.0.0", "v1.1.0"],
    )
    assert result["do_push"] and not result["should_update_latest"]
    conflict = evaluate_release(
        event_name="workflow_dispatch", git_ref="refs/tags/v1.1.0", dispatch_tag="v1.0.0",
        publish_requested=True, sha=_SHA,
    )
    assert not conflict["valid"] and not conflict["do_push"]


@pytest.mark.parametrize("resolved", [_SHA, "f" * 40, ""])
@pytest.mark.parametrize("event,ref", [("push", "refs/tags/v1.0.0"), ("workflow_dispatch", "refs/heads/main")])
def test_cli_verifies_peeled_tag_commit(monkeypatch, capsys, resolved, event, ref) -> None:
    monkeypatch.setattr(sys, "argv", [
        "validate_release_tag.py", "--event", event, "--ref", ref, "--sha", _SHA,
        "--expected-sha", _SHA, "--dispatch-tag", "v1.0.0", "--publish", "true",
    ])
    with patch.object(_MOD.subprocess, "run") as run:
        run.return_value = subprocess.CompletedProcess([], 0 if resolved else 1, stdout=resolved + "\n")
        assert _MOD.main() == (0 if resolved == _SHA else 1)
        assert run.call_args.args[0] == ["git", "rev-parse", "--verify", "refs/tags/v1.0.0^{commit}"]
    decision = json.loads(capsys.readouterr().out)
    assert decision["valid"] == decision["do_push"] == (resolved == _SHA)
    assert decision.get("should_update_latest", False) == (resolved == _SHA)


def test_checkout_requires_full_matching_sha() -> None:
    for sha in (_SHA[:7], "f" * 40):
        with pytest.raises(ValueError, match="Checkout SHA mismatch"):
            _MOD.verify_commit(_SHA, sha, None)


def _run_publication(tmp_path, failure="", newer=False):
    """Exercise the actual Bash step using shell doubles for all external release operations."""
    workflow = yaml.safe_load((_SCRIPT.parents[1] / ".github/workflows/release.yml").read_text("utf-8"))
    step = workflow["jobs"]["publish"]["steps"][-1]["run"]
    assert "git fetch --tags --force" in step
    assert "scripts/validate_release_tag.py" in step and "--expected-sha" in step
    doubles = """
    RUNNER_TEMP="$PWD"
    GITHUB_EVENT_NAME=push GITHUB_REF=refs/tags/v1.0.0 EXPECTED_SHA=commit
    INPUT_TAG='' INPUT_PUBLISH='' API_IMAGE=api WEB_IMAGE=web CAND_API=a CAND_WEB=b
    fetches=0
    git() {
      case "$1" in
        fetch) fetches=$((fetches + 1)) ;;
        tag) echo v1.0.0
             if [[ "$NEWER" == yes && $fetches == 2 ]]; then echo v1.1.0; fi ;;
        rev-parse) echo commit ;;
        *) return 1 ;;
      esac
    }
    python3() {
      echo "validate $fetches"
      {
        echo do_push=true
        echo image_tags_csv=1.0.0,sha-abc1234,1.0
        if grep -qx v1.1.0 "$RUNNER_TEMP/existing-tags.txt"; then
          echo should_update_latest=false
        else
          echo should_update_latest=true
        fi
      } >> "$policy"
    }
    docker() {
      if [[ "$1" == push ]]; then
        echo "push $2"
        [[ "$2" != "$FAILURE" ]] || return 17
      fi
    }
    """
    bash = "bash"
    if os.name == "nt":
        bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe")
    return subprocess.run(
        [bash, "-c", doubles + step], cwd=tmp_path, capture_output=True, text=True, check=False,
        env={**os.environ, "FAILURE": failure, "NEWER": "yes" if newer else "no"},
    )


@pytest.mark.parametrize("failed", ["api:1.0.0", "web:1.0.0", "api:latest", "web:latest"])
def test_publish_failure_and_idempotent_pair_retry(tmp_path, failed) -> None:
    first = _run_publication(tmp_path, failed)
    assert first.returncode == 17, first.stderr
    assert first.stdout.splitlines()[-1] == f"push {failed}"
    if not failed.endswith(":latest"):
        assert ":latest" not in first.stdout
    retry = _run_publication(tmp_path)
    assert retry.returncode == 0, retry.stderr
    assert retry.stdout.splitlines() == [
        "validate 1", "push api:1.0.0", "push web:1.0.0",
        "push api:sha-abc1234", "push web:sha-abc1234", "push api:1.0", "push web:1.0",
        "validate 2", "push api:latest", "push web:latest",
    ]


def test_new_tag_during_versioned_push_blocks_latest(tmp_path) -> None:
    result = _run_publication(tmp_path, newer=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-2:] == ["push web:1.0", "validate 2"]
    assert ":latest" not in result.stdout

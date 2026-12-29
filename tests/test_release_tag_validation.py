"""Deterministic unit tests for scripts/validate_release_tag.py (Part 8)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_release_tag.py"
_SPEC = importlib.util.spec_from_file_location("validate_release_tag", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
evaluate_release = _MOD.evaluate_release

_SHA = "2874688abcdef0123456789"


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
    for bad in ("latest", "stable", "main", "production", "v1", "v1.2", "v1.2.3.4", "v1.2.3-", "v1.2.3-foo.1", "../evil"):
        res = evaluate_release(
            event_name="workflow_dispatch",
            git_ref="refs/heads/main",
            sha=_SHA,
            dispatch_tag=bad,
            publish_requested=True,
        )
        assert res["valid"] is False, f"Expected rejection for {bad}"
        assert res["do_push"] is False


def test_rejects_pull_requests_and_unapproved_branches() -> None:
    pr = evaluate_release(
        event_name="pull_request",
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

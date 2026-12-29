"""Deterministic release-tag and event validator for OptiDemand GHCR publishing.

Prevents malformed tags, arbitrary alias overrides (`latest`, `stable`, `main`, `production`),
untrusted PRs, prereleases advancing `latest`, and older stable patches downgrading `latest`.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from typing import Any

STRICT_SEMVER_RE = re.compile(
    r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-(alpha|beta|rc)\.(0|[1-9]\d*))?",
    re.ASCII,
)
FORBIDDEN_NAMES = frozenset({"latest", "stable", "main", "master", "production", "prod", "dev"})


def parse_semver(tag: str) -> tuple[int, int, int, str | None, int | None] | None:
    """Parse strict `vMAJOR.MINOR.PATCH` or `vMAJOR.MINOR.PATCH-(alpha|beta|rc).N`."""
    m = STRICT_SEMVER_RE.fullmatch(tag)
    if not m or len(tag) > 129:  # Docker tags exclude the leading v and allow 128 characters.
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre_kind = m.group(4)
    pre_num = int(m.group(5)) if m.group(5) is not None else None
    return major, minor, patch, pre_kind, pre_num


def evaluate_release(
    *,
    event_name: str,
    git_ref: str,
    sha: str,
    dispatch_tag: str = "",
    publish_requested: bool = False,
    existing_tags: list[str] | None = None,
    allowed_branches: tuple[str, ...] = ("refs/heads/main",),
) -> dict[str, Any]:
    """Return strict release decision payload without side effects."""
    short_sha = sha[:7]
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        return {"valid": False, "do_push": False, "reason": f"Invalid commit SHA '{sha}'."}

    if event_name in ("pull_request", "pull_request_target"):
        return {"valid": False, "do_push": False, "reason": f"Event '{event_name}' is never permitted to publish releases."}

    candidate_tag = ""
    do_push = False

    if event_name == "push":
        if not git_ref.startswith("refs/tags/"):
            return {"valid": False, "do_push": False, "reason": f"Push ref '{git_ref}' is not a release tag."}
        candidate_tag = git_ref.removeprefix("refs/tags/")
        do_push = True
    elif event_name == "workflow_dispatch":
        if git_ref not in allowed_branches and not git_ref.startswith("refs/tags/"):
            return {
                "valid": False,
                "do_push": False,
                "reason": f"Manual release dispatch rejected on unapproved ref '{git_ref}'.",
            }
        raw_override = dispatch_tag
        if raw_override:
            if raw_override.lower() in FORBIDDEN_NAMES:
                return {
                    "valid": False,
                    "do_push": False,
                    "reason": f"Forbidden release tag override '{raw_override}'. Use strict semver (e.g. v0.1.0).",
                }
            candidate_tag = raw_override if raw_override.startswith("v") else f"v{raw_override}"
            if git_ref.startswith("refs/tags/") and git_ref != f"refs/tags/{candidate_tag}":
                return {"valid": False, "do_push": False, "reason": "Dispatch tag differs from tag ref."}
        elif git_ref.startswith("refs/tags/"):
            candidate_tag = git_ref.removeprefix("refs/tags/")
        else:
            if publish_requested:
                return {
                    "valid": False,
                    "do_push": False,
                    "reason": "Manual publish=true requires an explicit strict semver tag.",
                }
            return {
                "valid": True,
                "do_push": False,
                "is_prerelease": False,
                "should_update_latest": False,
                "version": None,
                "image_tags": [f"sha-{short_sha}"],
                "sha_tag": f"sha-{short_sha}",
                "reason": "Dry-run validation mode (publish=false, no tag override).",
            }
        do_push = bool(publish_requested)
    else:
        return {"valid": False, "do_push": False, "reason": f"Unsupported event '{event_name}'."}

    if candidate_tag.lower() in FORBIDDEN_NAMES:
        return {"valid": False, "do_push": False, "reason": f"Forbidden release tag '{candidate_tag}'."}

    parsed = parse_semver(candidate_tag)
    if parsed is None:
        return {
            "valid": False,
            "do_push": False,
            "reason": f"Malformed release version '{candidate_tag}'. Expected vMAJOR.MINOR.PATCH or vMAJOR.MINOR.PATCH-(alpha|beta|rc).N.",
        }

    major, minor, patch, pre_kind, _pre_num = parsed
    version_str = candidate_tag.removeprefix("v")
    is_prerelease = pre_kind is not None

    # Compute highest existing stable release so older stable patches never downgrade `latest`.
    highest_stable: tuple[int, int, int] | None = None
    newer_patch = False
    for t in existing_tags or []:
        tp = parse_semver(t)
        if tp is not None and tp[3] is None:
            core = (tp[0], tp[1], tp[2])
            if core[:2] == (major, minor) and core[2] > patch:
                newer_patch = True
            if highest_stable is None or core > highest_stable:
                highest_stable = core

    current_core = (major, minor, patch)
    is_older_stable = highest_stable is not None and current_core < highest_stable
    should_update_latest = (not is_prerelease) and (not is_older_stable)

    image_tags = [version_str, f"sha-{short_sha}"]
    if not is_prerelease and not newer_patch:
        image_tags.append(f"{major}.{minor}")

    reason = (
        "Prerelease version: 'latest' will NOT be updated."
        if is_prerelease
        else (
            f"Older stable release ({current_core} < {highest_stable}): 'latest' will NOT be downgraded."
            if is_older_stable
            else "Highest stable release: eligible to advance 'latest' after both images publish."
        )
    )
    return {
        "valid": True,
        "do_push": do_push,
        "version": version_str,
        "tag": candidate_tag,
        "is_prerelease": is_prerelease,
        "should_update_latest": should_update_latest,
        "sha_tag": f"sha-{short_sha}",
        "image_tags": image_tags,
        "reason": reason,
    }


def verify_commit(sha: str, expected_sha: str, tag: str | None) -> None:
    """Check the pinned checkout and peel lightweight or annotated tags to commits."""
    if not re.fullmatch(r"[0-9a-f]{40}", expected_sha) or sha != expected_sha:
        raise ValueError(f"Checkout SHA mismatch: expected {expected_sha}, got {sha}")
    if tag:
        ref = f"refs/tags/{tag}^{{commit}}"
        result = subprocess.run(
            ["git", "rev-parse", "--verify", ref], capture_output=True, text=True, check=False
        )
        if result.returncode or result.stdout.strip() != expected_sha:
            raise ValueError(f"Tag SHA mismatch: {tag} must resolve to {expected_sha}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--expected-sha", help="Full commit SHA pinned before verification.")
    ap.add_argument("--dispatch-tag", default="")
    ap.add_argument("--publish", default="false")
    ap.add_argument("--existing-tags-file", default="")
    ap.add_argument("--github-output", default="")
    args = ap.parse_args()

    existing: list[str] = []
    if args.existing_tags_file:
        with open(args.existing_tags_file, encoding="utf-8") as fh:
            existing = [line.strip() for line in fh if line.strip()]

    res = evaluate_release(
        event_name=args.event,
        git_ref=args.ref,
        sha=args.sha,
        dispatch_tag=args.dispatch_tag,
        publish_requested=str(args.publish).lower() == "true",
        existing_tags=existing,
    )
    if res["valid"] and args.expected_sha is not None:
        # Also bind manual releases from main to their Git tags. Untagged dry runs
        # can preview a proposed version without creating it.
        tag = res.get("tag")
        check_tag = args.ref.startswith("refs/tags/") or res["do_push"] or tag in existing
        try:
            verify_commit(args.sha, args.expected_sha, tag if check_tag else None)
        except ValueError as exc:
            res = {"valid": False, "do_push": False, "reason": str(exc)}
    print(json.dumps(res, indent=2))
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            for k in ("valid", "do_push", "is_prerelease", "should_update_latest"):
                fh.write(f"{k}={str(bool(res.get(k))).lower()}\n")
            fh.write(f"version={res.get('version') or ''}\n")
            fh.write(f"sha_tag={res.get('sha_tag') or ''}\n")
            fh.write(f"image_tags_csv={','.join(res.get('image_tags') or [])}\n")
    return 0 if res.get("valid") else 1


if __name__ == "__main__":
    sys.exit(main())

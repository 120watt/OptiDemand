"""Daemon-free regression coverage for Compose persistence and GitHub release gates."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("smoke", ROOT / "scripts/container_smoke_test.py")
assert SPEC and SPEC.loader
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)

IMAGES = {"api": "api:candidate", "web": "web:candidate"}
IDS = {"api": "sha256:" + "a" * 64, "web": "sha256:" + "b" * 64}
BASE = "http://127.0.0.1:18080"


def workflow(name):
    return yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text("utf-8"))


@pytest.fixture
def stack(monkeypatch):
    """Model Compose defaults when interpolation variables disappear from a child process."""
    args = argparse.Namespace(
        project_name="verify", compose_file="compose.yaml",
        api_image=None, web_image=None, web_port=None,
        expected_api_image=IDS["api"], expected_web_image=IDS["web"],
    )
    for service, ref in IMAGES.items():
        monkeypatch.setenv(f"OPTIDEMAND_{service.upper()}_IMAGE", ref)
    monkeypatch.setenv("OPTIDEMAND_WEB_PORT", "18080")
    monkeypatch.setenv("OPTIDEMAND_API_KEY", "test-key")
    state = {"drift": None, "events": [], "snapshot": 0}

    def respond(cmd, env):
        if cmd[:3] == ["docker", "image", "inspect"]:
            assert cmd[3:5] == ["--format", "{{.Id}}"]
            return dict(zip(IMAGES.values(), IDS.values(), strict=True)).get(cmd[-1], "local-id")
        if cmd[:2] == ["docker", "inspect"]:
            assert cmd[2:4] == ["--format", "{{.Image}}"]
            service = cmd[-1].removesuffix("-container")
            if state["drift"] == (state["snapshot"], service):
                return "changed-id"
            return IDS[service]
        assert cmd[:6] == ["docker", "compose", "-p", "verify", "-f", "compose.yaml"]
        action = cmd[6:]
        state["events"].append(" ".join(action))
        images = {
            s: env.get(f"OPTIDEMAND_{s.upper()}_IMAGE", f"optidemand-{s}:local")
            for s in IMAGES
        }
        port = env.get("OPTIDEMAND_WEB_PORT", "8080")
        if action == ["config", "--format", "json"]:
            return json.dumps({"services": {
                "api": {"image": images["api"]},
                "web": {"image": images["web"], "ports": [
                    {"target": 8080, "published": port, "host_ip": "127.0.0.1"}
                ]},
            }})
        assert images == IMAGES and port == "18080" and env["OPTIDEMAND_API_KEY"] == "test-key"
        if action[:2] == ["ps", "-q"]:
            return f"{action[-1]}-container"
        if action == ["port", "web", "8080"]:
            if state["drift"] == (state["snapshot"], "port"):
                port = "8080"
            state["snapshot"] += 1
            return f"127.0.0.1:{port}"
        return ""

    def run(cmd, *, env, check, cwd, **kwargs):
        assert check and cwd == ROOT
        return subprocess.CompletedProcess(cmd, 0, stdout=respond(list(cmd), env))

    monkeypatch.setattr(smoke.subprocess, "run", run)
    monkeypatch.setattr(smoke, "_wait_ready", lambda base: None)
    monkeypatch.setattr(smoke, "_req", lambda method, url: (200, b"[1,2]", {}))
    return args, state


@pytest.mark.parametrize("explicit", [False, True])
def test_preserves_candidates_and_checks_each_transition(stack, monkeypatch, explicit):
    args, state = stack
    if explicit:
        for key in ("OPTIDEMAND_API_IMAGE", "OPTIDEMAND_WEB_IMAGE", "OPTIDEMAND_WEB_PORT"):
            monkeypatch.delenv(key)
        args.api_image, args.web_image, args.web_port = IMAGES["api"], IMAGES["web"], 18080
    smoke._check_restart(args, BASE, "sample")
    snapshot = ["ps -q api", "ps -q web", "port web 8080"]
    assert state["events"] == [
        "config --format json", *snapshot, "stop", "start", *snapshot,
        *snapshot, "up -d --force-recreate --no-build --pull never", *snapshot,
    ]


@pytest.mark.parametrize("lost", ["API_IMAGE", "WEB_IMAGE", "WEB_PORT"])
def test_inline_only_env_is_rejected_before_stopping_stack(stack, monkeypatch, lost):
    args, state = stack
    monkeypatch.delenv(f"OPTIDEMAND_{lost}")
    with pytest.raises(RuntimeError, match="Compose config mismatch"):
        smoke._check_restart(args, BASE, "sample")
    assert "stop" not in state["events"]


@pytest.mark.parametrize("service", ["api", "web", "port"])
@pytest.mark.parametrize("snapshot", range(4))
def test_detects_actual_running_image_or_port_drift(stack, snapshot, service):
    args, state = stack
    state["drift"] = (snapshot, service)
    with pytest.raises(RuntimeError, match="expected .*got"):
        smoke._check_restart(args, BASE, "sample")


@pytest.mark.parametrize(("name", "job_id"), [("ci", "container"), ("release", "build-and-verify")])
def test_candidate_env_reaches_compose_and_python(name, job_id):
    job = workflow(name)["jobs"][job_id]
    env = job["env"]
    assert env["OPTIDEMAND_WEB_PORT"] == "18080"
    for service in ("api", "web"):
        ref = env[f"OPTIDEMAND_{service.upper()}_IMAGE"]
        assert ref.startswith(f"optidemand-{service}:") and "sha" in ref
    runs = [step.get("run", "") for step in job["steps"]]
    smoke_step, = [run for run in runs if "scripts/container_smoke_test.py" in run]
    assert "$OPTIDEMAND_WEB_PORT" in smoke_step and "--check-restart" in smoke_step
    assert "--expected-api-image" in smoke_step and "--expected-web-image" in smoke_step
    starts = [line for run in runs for line in run.splitlines() if "docker compose" in line and " up " in line]
    assert starts and all("--no-build" in line and "--pull never" in line for line in starts)


def test_permissions_checkout_pins_and_publication_lock():
    for name in ("ci", "release"):
        wf = workflow(name)
        assert wf["permissions"] == {"contents": "read"}
        triggers = wf.get("on", wf.get(True))  # PyYAML 1.1 parses 'on' as True.
        assert "pull_request_target" not in triggers
        if name == "release":
            assert set(triggers) == {"push", "workflow_dispatch"}
        for job_id, job in wf["jobs"].items():
            permissions = job.get("permissions", wf["permissions"])
            assert permissions == ({"contents": "read", "packages": "write"} if job_id == "publish" else {"contents": "read"})
            checkout, = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
            if name == "ci" or job_id == "resolve-and-validate":
                assert checkout["with"]["ref"] == "${{ github.sha }}"
            else:
                assert "resolve-and-validate" in job["needs"]
                assert checkout["with"]["ref"] == "${{ needs.resolve-and-validate.outputs.sha }}"
            if job_id != "publish":
                assert checkout["with"]["persist-credentials"] is False
    publish = workflow("release")["jobs"]["publish"]
    assert publish["concurrency"] == {"group": "optidemand-ghcr-publish", "cancel-in-progress": False}
    assert "do_push == 'true'" in publish["if"]


def test_candidate_manifest_is_checked_before_login_or_tagging():
    jobs = workflow("release")["jobs"]
    build = jobs["build-and-verify"]["steps"]
    runs = "\n".join(s.get("run", "") for s in build)
    assert "RepoDigests" in runs and "/tmp/candidates/IMAGE_IDENTITIES.json" in runs
    assert "sha256sum api.tar web.tar IMAGE_IDENTITIES.json > SHA256SUMS.txt" in runs
    upload, = [s for s in build if "upload-artifact" in s.get("uses", "")]
    assert upload["with"]["path"] == "/tmp/candidates/"
    steps = jobs["publish"]["steps"]
    download, = [s for s in steps if "download-artifact" in s.get("uses", "")]
    assert download["with"]["name"] == upload["with"]["name"]
    login = next(i for i, s in enumerate(steps) if "login-action" in s.get("uses", ""))
    verify = "\n".join(s.get("run", "") for s in steps[:login])
    assert "docker tag" not in verify and "docker push" not in verify
    assert verify.index("sha256sum -c") < verify.index("docker load -i web.tar") < verify.index("IMAGE_IDENTITIES.json")
    assert '{{.Id}}' in verify and 'actual != expected["id"]' in verify and "raise SystemExit" in verify


@pytest.mark.parametrize("failure", ["none", "down", "listing", "leftovers"])
def test_masked_production_cleanup_attempts_every_project(tmp_path, failure):
    job = workflow("release")["jobs"]["build-and-verify"]
    key, = [s["run"] for s in job["steps"] if s.get("id") == "prod_key"]
    assert key.index("secrets.token_urlsafe(24)") < key.index('echo "::add-mask::$EPHEMERAL_KEY"') < key.index("GITHUB_OUTPUT")
    prod, = [s for s in job["steps"] if "compose.prod.yaml up" in s.get("run", "")]
    cleanup = job["steps"][-1]
    assert cleanup["if"] == "always()" and "|| true" not in cleanup["run"]
    assert cleanup["env"]["PROD_KEY"] == prod["env"]["OPTIDEMAND_API_KEY"] == "${{ steps.prod_key.outputs.key }}"
    double = """
    docker() {
      if [[ "$1" == compose ]]; then
        echo "$3 $5 $OPTIDEMAND_WEB_PORT ${#OPTIDEMAND_API_KEY} ${*:6}"
        if [[ "$3" == optidemand_verify_a && "$FAILURE" == down ]]; then return 1; fi
      else
        echo "$*" >&2
        if [[ "$FAILURE" == listing && "$1" == volume ]]; then return 1; fi
        if [[ "$FAILURE" == leftovers && "$1" == network ]]; then echo residual; fi
      fi
    }
    """
    bash = "bash"
    if os.name == "nt":
        bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe")
    result = subprocess.run(
        [bash, "-ec", double + cleanup["run"]], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, **job["env"], "PROD_KEY": "masked", "FAILURE": failure}, check=False,
    )
    assert result.returncode == (0 if failure == "none" else 1), result.stderr
    assert "masked" not in result.stdout + result.stderr
    for suffix, file, port, length in (("a", "compose.yaml", 18080, 0), ("b", "compose.yaml", 18081, 0),
                                       ("prod", "compose.prod.yaml", 18082, 6)):
        project = f"optidemand_verify_{suffix}"
        assert f"{project} {file} {port} {length} down -v --remove-orphans" in result.stdout
        for query in ("ps -aq", "volume ls -q", "network ls -q"):
            assert f"{query} --filter label=com.docker.compose.project={project}" in result.stderr


@pytest.mark.parametrize("failure", ["none", "leftovers", "dev_down"])
def test_empty_prod_key_skips_prod_down_but_checks_resources(tmp_path, failure):
    job = workflow("release")["jobs"]["build-and-verify"]
    cleanup = job["steps"][-1]
    double = """
    docker() {
      if [[ "$1" == compose ]]; then
        echo "$3 $5 $OPTIDEMAND_WEB_PORT ${#OPTIDEMAND_API_KEY} ${*:6}"
        if [[ "$3" == optidemand_verify_a && "$FAILURE" == dev_down ]]; then return 1; fi
      else
        echo "$*" >&2
        if [[ "$FAILURE" == leftovers && "$*" == *"optidemand_verify_prod"* && "$1" == volume ]]; then
          echo residual-prod-vol
        fi
      fi
    }
    """
    bash = "bash"
    if os.name == "nt":
        bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe")
    result = subprocess.run(
        [bash, "-ec", double + cleanup["run"]], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, **job["env"], "PROD_KEY": "", "FAILURE": failure}, check=False,
    )
    assert result.returncode == (0 if failure == "none" else 1), result.stderr
    assert "optidemand_verify_prod compose.prod.yaml" not in result.stdout
    if failure == "leftovers":
        assert "::error::optidemand_verify_prod still has resources" in result.stdout
    for query in ("ps -aq", "volume ls -q", "network ls -q"):
        assert f"{query} --filter label=com.docker.compose.project=optidemand_verify_prod" in result.stderr


def test_non_root_alembic_assertions_and_ghcr_lowercase_normalization():
    ci_runs = "\n".join(s.get("run", "") for s in workflow("ci")["jobs"]["container"]["steps"])
    assert "assert os.getuid() != 0 and os.geteuid() != 0" in ci_runs
    assert "any((d / 'versions').glob('*.py'))" in ci_runs
    assert 'test "$web_uid" -ne 0' in ci_runs

    rel = workflow("release")["jobs"]
    build_runs = "\n".join(s.get("run", "") for s in rel["build-and-verify"]["steps"])
    assert "assert os.getuid() != 0 and os.geteuid() != 0" in build_runs
    assert "any((d / 'versions').glob('*.py'))" in build_runs
    assert 'test "$web_uid" -ne 0' in build_runs

    ghcr_step = next(s for s in rel["publish"]["steps"] if s.get("id") == "ghcr")
    assert "tr '[:upper:]' '[:lower:]'" in ghcr_step["run"]
    assert "api_image=" in ghcr_step["run"] and "web_image=" in ghcr_step["run"]
    pub_step = rel["publish"]["steps"][-1]
    assert pub_step["env"]["API_IMAGE"] == "${{ steps.ghcr.outputs.api_image }}"
    assert pub_step["env"]["WEB_IMAGE"] == "${{ steps.ghcr.outputs.web_image }}"

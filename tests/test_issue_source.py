import io
import json
import sys
from types import SimpleNamespace

import pytest

from github_harness_agent import replay_worker
from github_harness_agent.issue_context import issue_source_context
from github_harness_agent.rebase import git


def replay_snapshot(monkeypatch, case, arm):
    calls = []

    class Executor:
        def __init__(self, runner, gateway, limits, *, verification_runner=None):
            if case.get("verification_image"):
                assert verification_runner.image == case["verification_image"]

        def execute(self, snapshot, checkout):
            calls.append(snapshot)
            return SimpleNamespace(patch=b"fixture patch")

        def answer(self, snapshot, checkout):
            from github_harness_agent.answers import Citation, VerifiedAnswer

            calls.append(snapshot)
            return VerifiedAnswer("The retry ends here.", (Citation("retry.py", 1, 1, "break"),), snapshot.base_sha)

    monkeypatch.setattr(replay_worker, "PlainExecutor", Executor)
    monkeypatch.setattr(replay_worker, "Harness2Executor", Executor)
    monkeypatch.setattr(replay_worker.ModelGatewayClient, "from_env", lambda: None)
    monkeypatch.setattr(sys, "argv", ["replay_worker", arm])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(case)))
    replay_worker.main()
    snapshot, = calls
    return snapshot


def test_replay_uses_the_verification_image_that_contains_the_adapter(tmp_path, monkeypatch):
    case = dict(checkout=str(tmp_path), base_sha="a" * 40, repository="owner/project",
                instructions="Fix ordering", worker_image="editor", verification_image="verification",
                regression_runner=["/opt/go-regression"], checks=[["go", "test", "./..."]])
    replay_snapshot(monkeypatch, case, "plain")


def test_answer_replay_preserves_reviewed_guidance_and_codex_route(tmp_path, monkeypatch, capsys):
    case = dict(
        lane="answer", checkout=str(tmp_path), base_sha="a" * 40, repository="owner/project",
        instructions="Why does retry stop?", labels=["bug"], worker_image="editor",
        reviewed_guidance="Reviewer-approved guidance", repository_guide="Pinned AGENTS file",
        use_codex=True, checks=[["python", "-m", "pytest"]],
    )
    snapshot = replay_snapshot(monkeypatch, case, "harness2")
    assert snapshot.answer_only and snapshot.use_codex and not snapshot.require_new_tests
    assert snapshot.repository_guidance == "Reviewer-approved guidance"
    assert snapshot.context.read("repository", 1)["content"] == "Pinned AGENTS file"
    artifact = json.loads(capsys.readouterr().out)
    assert artifact == {
        "text": "The retry ends here.", "head": case["base_sha"], "citations": [
            {"path": "retry.py", "start": 1, "end": 1, "quote": "break"},
        ],
    }


def test_replay_rejects_a_string_runner(tmp_path, monkeypatch):
    case = dict(checkout=str(tmp_path), base_sha="a" * 40, repository="owner/project",
                instructions="Fix ordering", worker_image="editor", regression_runner="invalid",
                checks=[["go", "test", "./..."]])
    with pytest.raises(ValueError, match="regression_runner"):
        replay_snapshot(monkeypatch, case, "plain")


@pytest.mark.parametrize("arm", ["plain", "harness2"])
def test_replay_sends_paged_evidence_from_frozen_issue_checkout(tmp_path, monkeypatch, arm):
    repo = tmp_path
    git(repo, "init", "-q")
    (repo / "src").mkdir()
    path = repo / "src/calc.py"
    path.write_text("\n".join(f"value_{n} = {n}" for n in range(1, 161)))
    (repo / "test_calc.py").write_text("# setup\n" * 25 + "def test_frozen_behavior(): pass\n")
    (repo / "stale.py").write_text("unrelated_stale_code = 0")
    (repo / "link.py").symlink_to("stale.py")
    (repo / "binary.py").write_bytes(b"\x00binary_content")
    (repo / "large.py").write_text("large_source_value" * 100000)
    git(repo, "add", ".")
    git(repo, "-c", "user.name=T", "-c", "user.email=t@example.test", "commit", "-qm", "base")
    sha = git(repo, "rev-parse", "HEAD").decode().strip()
    path.write_text("dirty_checkout_value = 0")
    (repo / "untracked.py").write_text("untracked_value = 0")

    case = dict(
        checkout=str(repo), base_sha=sha, repository="owner/project", checks=[["check"]],
        worker_image="fixture", instructions=(
            'File "/work/src/calc.py", line 100, in calculate\n'
            'File "/home/runner/work/project/project/src/calc.py", line 79, in save\n'
            "Also see src/calc.py:128, stale.py:801, binary.py:1, large.py:1, "
            "link.py:1, missing.py:1, untracked.py:1, and ../stale.py:1."
        ),
    )
    task = replay_snapshot(monkeypatch, case, arm)
    assert task.context is not None
    assert "value_100 = 100" in task.instructions and "value_128 = 128" in task.instructions
    assert "value_79 = 79" in task.instructions
    assert "test_frozen_behavior" in task.instructions
    assert len(task.instructions.encode()) < 4200
    assert task.instructions == task.context.instructions
    assert "issue-source" in task.context.read("sections", 1)["content"]
    details = task.context.read("issue-source", 1)["content"]
    assert "value_99 = 99" in details and "value_127 = 127" in details
    assert all(word not in details for word in (
        "dirty_checkout_value", "untracked_value", "unrelated_stale_code", "binary_content",
        "large_source_value", "link.py", "missing.py", "untracked.py", "stale.py",
    ))


@pytest.mark.parametrize("issue,checks,expected", [
    ({"instructions": "Fix crash\n\nRaises ValueError when opening a chart."},
     [["python", "-m", "pytest"]], True),
    ({"title": "Refresh selection", "body": "Choose another item.", "labels": [{"name": "defect"}],
      "bug_label": "defect", "regression_runner": ["/opt/qa/regression"]},
     [["npm", "test"]], True),
    ({"title": "Refresh selection", "body": "Choose another item.", "labels": ["bug"]},
     [["npm", "test"]], False),
])
def test_replay_applies_first_pr_regression_gate(tmp_path, monkeypatch, issue, checks, expected):
    sha = "a" * 40
    case = dict(checkout=str(tmp_path), base_sha=sha, repository="owner/project",
                worker_image="fixture", checks=checks, **issue)
    task = replay_snapshot(monkeypatch, case, "plain")
    assert task.first_pr_regression is task.require_new_tests is expected
    assert task.regression_base == (sha if expected else None)
    assert task.regression_runner == tuple(issue.get("regression_runner", ()))
    if expected:
        from github_harness_agent.first_pr import FIRST_PR_REGRESSION_INSTRUCTIONS
        assert FIRST_PR_REGRESSION_INSTRUCTIONS.strip() in task.instructions


def test_config_and_build_file_anchors_use_the_named_checkout_lines(tmp_path):
    git(tmp_path, "init", "-q")
    workflow = tmp_path / ".github/workflows/ci.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("name: build\njobs: {}\n")
    (tmp_path / "Makefile").write_text("check:\n\tbin/check\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=T", "-c", "user.email=t@example.test", "commit", "-qm", "base")
    sha = git(tmp_path, "rev-parse", "HEAD").decode().strip()
    evidence = issue_source_context(tmp_path, sha, "Update .github/workflows/ci.yml#L2 and Makefile:2.")
    assert evidence is not None
    preview, detail = evidence
    assert ".github/workflows/ci.yml:2" in preview and "jobs: {}" in preview
    assert "Makefile:2" in detail and "bin/check" in detail

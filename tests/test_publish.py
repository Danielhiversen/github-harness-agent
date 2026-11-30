from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest


class ControllerStopped(BaseException):
    pass


class FakeGitHub:
    def __init__(self, failure, *, stopped=False):
        self.failure = failure
        self.stopped = stopped
        self.branch = None
        self.pulls = []
        self.pushes = 0
        self.refs_created = 0

    def fail_once(self, operation):
        from github_harness_agent.github import GitHubError

        if self.failure == operation:
            self.failure = None
            if self.stopped:
                raise ControllerStopped
            raise GitHubError("connection lost")

    def rest(self, method, path, *, json=None):
        from github_harness_agent.github import GitHubError

        if method == "GET" and "/git/ref/" in path:
            if self.branch is None:
                raise GitHubError("missing", status=404)
            return {"object": {"sha": self.branch}}
        if method == "POST" and path.endswith("/git/refs"):
            assert self.branch is None
            self.refs_created += 1
            self.branch = json["sha"]
            self.fail_once("ref")
            return {}
        if method == "POST" and path.endswith("/pulls"):
            assert json["draft"] is True
            assert "Closes #3" in json["body"]
            result = {
                "number": 21,
                "title": json["title"],
                "body": json["body"],
                "html_url": "https://github.com/a/b/pull/21",
                "node_id": "PR_21",
                "head": {"sha": self.branch},
                "base": {"ref": "main"},
                "draft": True,
                "state": "open",
            }
            self.pulls.append(result)
            self.fail_once("pull")
            return result
        if method == "GET" and path.endswith("/pulls/21"):
            return self.pulls[0]
        if method == "PATCH" and path.endswith("/pulls/21"):
            self.pulls[0].update(json)
            self.fail_once("metadata")
            return self.pulls[0]
        raise AssertionError((method, path))

    def paginate(self, path, *, params):
        assert params == {"state": "all", "head": "a:agent/issue-3", "base": "main"}
        return iter(self.pulls)

    def push(self, repo, checkout, branch, expected_head, commit):
        assert self.branch == expected_head
        self.pushes += 1
        self.branch = commit
        self.fail_once("push")

    def graphql(self, query, variables):
        assert "markPullRequestReadyForReview" in query
        assert variables == {"id": "PR_21"}
        self.pulls[0]["draft"] = False
        self.fail_once("ready")
        return {}


@pytest.mark.parametrize("failure", ["ref", "push", "pull"])
def test_publish_reconciles_connection_loss_after_each_write(failure):
    from github_harness_agent.publish import Journal, Publisher, PublishRequest

    github = FakeGitHub(failure)
    data = {}
    request = PublishRequest(
        repo="a/b",
        issue=3,
        base="main",
        base_sha="a" * 40,
        branch="agent/issue-3",
        checkout=Path("/unused"),
        commit="b" * 40,
        title="Fix item",
        summary="Fix item.",
        checks=("uv run pytest",),
    )
    result = Publisher(github, Journal(data, lambda: None), lambda: None).publish(
        request
    )
    same = Publisher(github, Journal(data, lambda: None), lambda: None).publish(request)
    assert same == result
    assert len(github.pulls) == 1
    assert result.number == 21
    assert github.branch == "b" * 40


@pytest.mark.parametrize("failure", ["ref", "push", "pull"])
def test_publish_replays_journal_after_interruption(failure):
    from github_harness_agent.publish import Journal, Publisher, PublishRequest

    github = FakeGitHub(failure, stopped=True)
    request = PublishRequest(
        repo="a/b",
        issue=3,
        base="main",
        base_sha="a" * 40,
        branch="agent/issue-3",
        checkout=Path("/unused"),
        commit="b" * 40,
        title="Fix item",
        summary="Fix item.",
        checks=("uv run pytest",),
    )
    persisted = {}

    def publisher():
        data = deepcopy(persisted)

        def checkpoint():
            persisted.update(deepcopy(data))

        return Publisher(github, Journal(data, checkpoint), lambda: None)

    with pytest.raises(ControllerStopped):
        publisher().publish(request)
    result = publisher().publish(request)
    assert result.number == 21
    assert github.refs_created == github.pushes == len(github.pulls) == 1


def test_publish_preserves_human_commit_after_initial_pr():
    from github_harness_agent.publish import (
        Journal,
        Publisher,
        PublishRequest,
        StaleHead,
    )

    github = FakeGitHub(None)
    data = {}
    request = PublishRequest(
        repo="a/b",
        issue=3,
        base="main",
        base_sha="a" * 40,
        branch="agent/issue-3",
        checkout=Path("/unused"),
        commit="b" * 40,
        title="Fix item",
        summary="Fix item.",
        checks=("uv run pytest",),
    )
    publisher = Publisher(github, Journal(data, lambda: None), lambda: None)
    publisher.publish(request)
    github.branch = "c" * 40
    with pytest.raises(StaleHead):
        publisher.publish(request)
    assert github.branch == "c" * 40


def test_recovery_checkpoints_ready_transition_after_interruption():
    from github_harness_agent.publish import Journal, Publisher, PublishRequest

    github = FakeGitHub("ready", stopped=True)
    data = {}
    request = PublishRequest(
        repo="a/b",
        issue=3,
        base="main",
        base_sha="a" * 40,
        branch="agent/issue-3",
        checkout=Path("/unused"),
        commit="b" * 40,
        title="Fix item",
        summary="Fix item.",
        checks=("uv run pytest",),
        ready=True,
    )
    journal = Journal(data, lambda: None)
    with pytest.raises(ControllerStopped):
        Publisher(github, journal, lambda: None).publish(request)
    restarted = Journal(deepcopy(data), lambda: None)
    result = Publisher(github, restarted, lambda: None).publish(request)
    assert result.draft is False
    assert restarted.get("ready:a/b:21")["result"] == {"number": 21}


@pytest.mark.parametrize("when", ["create", "push"])
def test_keeps_moving_base_out_of_external_write(when):
    from github_harness_agent.publish import (
        Journal,
        Publisher,
        PublishRequest,
        TargetMoved,
    )
    from github_harness_agent.rebase import TargetBase

    class MovingBase(FakeGitHub):
        base = "c" * 40 if when == "create" else "a" * 40

        def rest(self, method, path, *, json=None):
            if path.endswith("/git/ref/heads/main"):
                return {"object": {"sha": self.base}}
            return super().rest(method, path, json=json)

        def push(
            self,
            repo,
            checkout,
            branch,
            expected_head,
            commit,
            *,
            before_write,
            **kwargs,
        ):
            self.base = "c" * 40
            before_write()
            super().push(repo, checkout, branch, expected_head, commit)

    github = MovingBase(None)
    request = PublishRequest(
        repo="a/b",
        issue=3,
        base="main",
        base_sha="a" * 40,
        branch="agent/issue-3",
        checkout=Path("/unused"),
        commit="b" * 40,
        title="Fix item",
        summary="Fix item.",
        checks=("uv run pytest",),
        target=TargetBase("a/b", "main", "a" * 40),
    )
    data = {}
    with pytest.raises(TargetMoved):
        Publisher(github, Journal(data, lambda: None), lambda: None).publish(request)
    assert github.refs_created == (1 if when == "push" else 0)
    assert github.pushes == len(github.pulls) == 0
    updated = replace(
        request,
        base_sha="c" * 40,
        commit="d" * 40,
        target=TargetBase("a/b", "main", "c" * 40),
    )
    recovered = Publisher(
        github, Journal(deepcopy(data), lambda: None), lambda: None
    ).publish(updated)
    assert recovered.head == "d" * 40
    assert github.refs_created == github.pushes == len(github.pulls) == 1


@pytest.mark.parametrize("failure", ["push", "pull"])
def test_edited_issue_resumes_its_journal_owned_publish_after_crash(failure):
    from dataclasses import replace
    from github_harness_agent.publish import Journal, Publisher, PublishRequest
    class MovingPullGitHub(FakeGitHub):
        def push(self, repo, checkout, branch, expected_head, commit):
            super().push(repo, checkout, branch, expected_head, commit)
            for pull in self.pulls:
                pull["head"]["sha"] = commit
    github = MovingPullGitHub(failure, stopped=True)
    old = PublishRequest(
        repo="a/b", issue=3, base="main", base_sha="a" * 40,
        branch="agent/issue-3", checkout=Path("/unused"), commit="b" * 40,
        title="Old requirement", summary="Old result", checks=("pytest",),
    )
    data = {}
    publisher = Publisher(github, Journal(data, lambda: None), lambda: None)
    with pytest.raises(ControllerStopped):
        publisher.publish(old)
    new = replace(old, commit="c" * 40, title="Updated requirement", summary="Updated result", checks=("new-check",), ready=True)
    result = publisher.publish(new)
    assert result.number == 21 and result.head == "c" * 40
    assert github.pushes == 2 and len(github.pulls) == 1
    assert github.pulls[0]["title"] == "Updated requirement"
    assert "Updated result" in github.pulls[0]["body"] and "new-check" in github.pulls[0]["body"]
    assert "Old result" not in github.pulls[0]["body"] and not result.draft


def test_metadata_recovery_preserves_maintainer_edits():
    from dataclasses import replace
    from github_harness_agent.publish import Journal, Publisher, PublishRequest
    from github_harness_agent.rebase import RebaseConflict

    github = FakeGitHub(None, stopped=True)
    writer = Publisher(github, Journal({}, lambda: None), lambda: None)
    first = PublishRequest("a/b", 3, "main", "a" * 40, "agent/issue-3", Path("/unused"),
                           "b" * 40, "Original title", "First summary", ("test",))
    writer.publish(first)
    github.failure = "metadata"
    with pytest.raises(ControllerStopped):
        writer.publish(replace(first, summary="Second summary"))
    final = replace(first, summary="Third summary", ready=True)
    writer.publish(final)
    assert "Third summary" in github.pulls[0]["body"]
    github.pulls[0]["body"] = "Maintainer notes"
    with pytest.raises(RebaseConflict, match="maintainer edited"):
        writer.publish(replace(final, summary="Fourth summary"))
    assert github.pulls[0]["body"] == "Maintainer notes"

"""Run a signed mention through the leased controller and its Git publisher."""

import hashlib
import hmac
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from github_harness_agent.activity import status
from github_harness_agent.controller import Controller, git
from github_harness_agent.executor import CheckEvidence
from github_harness_agent.github import GitHubError
from github_harness_agent.store import LeaseLost, Store
from github_harness_agent.webhooks import create_app

from test_mention_webhooks import BOT, REPO, delivery
from test_publish import ControllerStopped, FakeGitHub


REQUEST = "@widget-helper change the displayed value to two."
BACKGROUND = "The display is used on the settings page."


def commit(path, filename, contents):
    (path / filename).write_text(contents)
    git(path, "add", filename)
    git(path, "-c", "user.name=Human", "-c", "user.email=t@example.test", "commit", "-qm", filename)
    return git(path, "rev-parse", "HEAD").decode().strip()


class LocalGitHub(FakeGitHub):
    def __init__(self, path, kind):
        super().__init__(None)
        self.path = path
        path.mkdir()
        git(path, "init", "-q", "-b", "main")
        self.main = commit(path, "value", "one\n")
        git(path, "switch", "-qc", "topic")
        head = commit(path, "notes", "contributor work\n")
        self.refs = {"main": self.main, "topic": head}
        self.collection = "pulls" if kind == "pull" else "issues"
        self.subject = dict(number=3, state="open", title="Update display",
                            body="Display behavior", assignees=[], labels=[])
        if kind == "pull":
            self.subject.update(
                head={"ref": "topic", "sha": head, "repo": {"full_name": REPO}},
                base={"ref": "main", "sha": self.main, "repo": {"full_name": REPO}},
            )
        self.comments = [{"id": 2, "body": BACKGROUND, "user": {"login": "reviewer"}}]
        self.trigger = {"id": 49, "body": REQUEST, "user": {"type": "User", "login": "Operator"}}
        self.updates = []

    def rest(self, method, path, *, json=None, params=None):
        if method == "GET":
            if path.endswith("/issues/comments/49"):
                return self.trigger
            if path.endswith(f"/{self.collection}/3"):
                return self.subject
            if "/git/ref/heads/" in path:
                branch = path.split("/git/ref/heads/")[1]
                if branch not in self.refs:
                    raise GitHubError("missing branch", status=404)
                return {"object": {"sha": self.refs[branch]}}
            if path.endswith("/issues/3/comments"):
                return self.comments
            if path.endswith(("/reviews", "/files", "/pulls/3/comments")):
                return []
        if method == "POST":
            if path.endswith("/git/refs"):
                ref = json["ref"]
                name = ref.removeprefix("refs/heads/")
                assert name not in self.refs
                self.refs[name] = json["sha"]
                git(self.path, "update-ref", ref, json["sha"], "0" * 40)
                self.refs_created += 1
                return {}
            if path.endswith("/issues/3/comments"):
                comment = {"id": 99, "user": {"login": BOT}, **json}
                self.comments.append(comment)
                return comment
            if path.endswith("/pulls"):
                self.branch = self.refs[json["head"]]
        return super().rest(method, path, json=json)

    def paginate(self, path, params=None):
        if path.endswith("/blocked_by"):
            return []
        if path.endswith("/issues/3/comments"):
            return self.comments
        assert path.endswith("/pulls")
        assert params["base"] == "main" and params["head"].startswith("org:agent/mention-")
        return self.pulls

    def fetch(self, repo, path, sha):
        assert repo == REPO
        git(path, "fetch", str(self.path), sha)

    def push(self, repo, path, branch, expected_head, sha, *, before_write=None, **kwargs):
        assert repo == REPO and self.refs[branch] == expected_head
        if before_write:
            before_write()
        assert git(path, "rev-parse", sha + "^").decode().strip() == expected_head
        git(self.path, "fetch", str(path), sha)
        git(self.path, "update-ref", "refs/heads/" + branch, sha, expected_head)
        self.refs[branch] = sha
        if branch == "topic":
            self.subject["head"]["sha"] = sha
        self.updates.append((branch, expected_head, sha))


class Editor:
    def __init__(self, expected_text=REQUEST):
        self.bases = []
        self.after_edit = None
        self.expected_text = expected_text
        self.tasks = []

    def execute(self, task, path, cancelled):
        assert not cancelled()
        assert self.expected_text in task.instructions and BACKGROUND in task.instructions
        self.tasks.append(task)
        assert task.base_sha == git(path, "rev-parse", "HEAD").decode().strip()
        self.bases.append(task.base_sha)
        (path / "value").write_text("two\n")
        if self.after_edit:
            self.after_edit()
        return SimpleNamespace(
            patch=git(path, "diff"), checks=(CheckEvidence(("test",), 0, "ok"),),
            usage={}, route_trace=(), refinement=None,
        )


@pytest.fixture
def start(tmp_path):
    def setup(kind="pull", mode="canary", message=REQUEST, expected_text=REQUEST):
        store = Store(tmp_path / "db", lambda: 100)
        api = LocalGitHub(tmp_path / "repo", kind)
        config = {"checks": [["test"]], "base": "main", "mode": mode, "mention_users": ["Operator"]}
        api.trigger["body"] = message
        body = json.dumps(delivery("issue_comment", message, pull_comment=kind == "pull")).encode()
        key = b"fixture"
        headers = {
            "X-Hub-Signature-256": "sha256=" + hmac.new(key, body, hashlib.sha256).hexdigest(),
            "X-GitHub-Event": "issue_comment", "X-GitHub-Delivery": "event-47",
        }
        with TestClient(create_app(store, key, {REPO: config}, BOT)) as client:
            # Repeated delivery must produce one execution and one publication.
            for _ in range(2):
                assert client.post("/webhook", content=body, headers=headers).status_code == 202
        editor = Editor(expected_text)
        return store, api, editor, Controller(store, api, editor, config, BOT)

    return setup


def state(store):
    [row] = status(store, REPO, delivery="event-47")
    return row["state"]


@pytest.mark.parametrize(("kind", "message", "expected"), [
    ("pull", "@widget-helper --codex change the displayed value to two.", True),
    ("issue", "@widget-helper[bot] --codex change the displayed value to two.", True),
    ("issue", "Please @widget-helper --codex change the displayed value to two.", False),
    ("pull", REQUEST, False),
])
def test_only_signed_command_selects_codex_after_restart(start, kind, message, expected):
    store, api, editor, runner = start(kind, "shadow", message, "change the displayed value to two.")
    api.comments.append({"id": 10, "body": "@widget-helper --codex", "user": {"login": "reviewer"}})
    reopened = Store(store.path, store.clock)
    Controller(reopened, api, editor, runner.config, BOT).run(reopened.claim())
    [task] = editor.tasks
    assert task.use_codex is expected
    assert state(reopened) == "shadow_complete"


def test_unassigned_issue_mention_creates_one_verified_pr(start):
    store, api, editor, runner = start(kind="issue")
    runner.run(store.claim())
    [branch_update] = api.updates
    branch, parent, sha = branch_update
    assert branch.startswith("agent/mention-3-")
    assert parent == api.main and editor.bases == [parent]
    assert git(api.path, "show", sha + ":value") == b"two\n"
    assert len(api.pulls) == 1 and api.pulls[0]["draft"] is False
    assert api.pulls[0]["head"]["sha"] == sha and "Closes #3" in api.pulls[0]["body"]
    assert state(store) == "complete" and store.claim() is None


@pytest.mark.parametrize("fork", [False, True])
def test_pr_mention_builds_on_contributor_head(start, fork):
    store, api, editor, runner = start()
    origin = api.refs["topic"]
    if fork:
        api.subject["head"]["repo"]["full_name"] = "contributor/widget"
        del api.refs["topic"]
    runner.run(store.claim())
    [(branch, parent, sha)] = api.updates
    assert parent == origin and editor.bases == [origin]
    assert git(api.path, "show", sha + ":notes") == b"contributor work\n"
    assert git(api.path, "show", sha + ":value") == b"two\n"
    if fork:
        assert branch.startswith("agent/mention-3-")
        assert api.subject["head"]["sha"] == origin
        assert len(api.comments) == 2 and sha in api.comments[1]["body"]
    else:
        assert branch == "topic" and api.refs_created == 0
        assert api.subject["head"]["sha"] == sha
    assert api.refs["main"] == api.main and not api.pulls
    assert state(store) == "complete" and store.claim() is None


def test_pr_head_move_during_execution_reruns_on_new_parent(start):
    store, api, editor, runner = start()
    origin = api.refs["topic"]

    def move_head():
        sha = commit(api.path, "later", "new human context\n")
        api.subject["head"]["sha"] = api.refs["topic"] = sha
        editor.after_edit = None

    editor.after_edit = move_head
    runner.run(store.claim())
    new_head = api.refs["topic"]
    assert state(store) == "queued" and not api.updates
    runner.run(store.claim())
    [(branch, parent, sha)] = api.updates
    assert editor.bases == [origin, new_head] and parent == new_head
    assert branch == "topic" and git(api.path, "show", sha + ":later") == b"new human context\n"
    assert state(store) == "complete"


def test_pr_mention_recovers_after_push_without_repeating_edit(start, monkeypatch):
    store, api, editor, runner = start()
    original_push = api.push

    def crash_after_push(*args, **kwargs):
        original_push(*args, **kwargs)
        raise ControllerStopped

    with monkeypatch.context() as stopped:
        stopped.setattr(api, "push", crash_after_push)
        with pytest.raises(ControllerStopped):
            runner.run(store.claim(ttl=1))
    resumed = Store(store.path, lambda: 102)
    Controller(resumed, api, editor, runner.config, BOT).run(resumed.claim())
    assert state(resumed) == "complete"
    assert len(api.updates) == len(editor.bases) == 1


@pytest.mark.parametrize("move_at", ["after push", "during comment lookup"])
def test_fork_moves_after_proposal_push_before_reply(start, monkeypatch, move_at):
    store, api, editor, runner = start()
    api.subject["head"]["repo"]["full_name"] = "contributor/widget"
    origin = api.refs.pop("topic")

    def advance():
        api.subject["head"]["sha"] = commit(api.path, "later", "new fork work\n")

    with monkeypatch.context() as moved:
        if move_at == "after push":
            original_push = api.push

            def move_after_push(*args, **kwargs):
                original_push(*args, **kwargs)
                advance()

            moved.setattr(api, "push", move_after_push)
        else:
            original_paginate = api.paginate

            def move_during_lookup(path, params=None):
                if path.endswith("/issues/3/comments") and api.updates:
                    advance()
                return original_paginate(path, params=params)

            moved.setattr(api, "paginate", move_during_lookup)
        runner.run(store.claim())
    assert state(store) == "queued" and len(api.comments) == 1
    new_head = api.subject["head"]["sha"]
    resumed = Store(store.path, lambda: 106)
    rerun = Controller(resumed, api, editor, runner.config, BOT)
    # Recovery can discard the previous verified result in a separate lease.
    for _ in range(2):
        if job := resumed.claim():
            rerun.run(job)
    assert state(resumed) == "complete" and editor.bases == [origin, new_head]
    (old_branch, old_parent, old_sha), (branch, parent, sha) = api.updates
    assert old_branch != branch and old_parent == origin and parent == new_head
    assert git(api.path, "show", sha + ":later") == b"new fork work\n"
    assert len(api.comments) == 2 and sha in api.comments[-1]["body"]
    assert old_sha not in api.comments[-1]["body"] and api.subject["head"]["sha"] == new_head


@pytest.mark.parametrize("kind", ["issue", "pull"])
def test_shadow_computes_patch_without_publishing(start, kind):
    store, api, editor, runner = start(kind=kind, mode="shadow")
    runner.run(store.claim())
    assert editor.bases and state(store) == "shadow_complete"
    assert not api.updates and not api.pulls and api.refs_created == 0 and len(api.comments) == 1


@pytest.mark.parametrize("reason", ["removed user", "withdrawn request", "closed discussion"])
def test_loss_of_authorization_after_execution_prevents_publication(start, reason):
    store, api, editor, runner = start()
    if reason != "closed discussion":
        if reason == "removed user":
            editor.after_edit = runner.config["mention_users"].clear
        else:
            editor.after_edit = lambda: api.trigger.update(body="I will make this change myself.")
        with pytest.raises(LeaseLost):
            runner.run(store.claim())
        assert state(store) == "cancelled"
    else:
        editor.after_edit = lambda: api.subject.update(state="closed")
        runner.run(store.claim())
        assert state(store) == "cancelled"
    assert editor.bases and not api.updates and not api.pulls
    assert api.refs_created == 0 and len(api.comments) == 1

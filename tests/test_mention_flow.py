"""Run a signed mention through the leased controller and its Git publisher."""

import hashlib
import hmac
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from github_harness_agent.activity import status
from github_harness_agent import controller as controller_module
from github_harness_agent.answers import Citation, VerifiedAnswer
from github_harness_agent.controller import Controller, git
from github_harness_agent.executor import CheckEvidence, Limits, NeedsClarification
from github_harness_agent.github import GitHubError
from github_harness_agent.mention_task import refresh_waiting_mentions
from github_harness_agent.cli import _defer_provider
from github_harness_agent.providers import ProviderExhausted
from github_harness_agent.reviews import Feedback, ReviewBatch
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
        for pull in self.pulls:
            if pull["head"].get("ref") == branch:
                pull["head"]["sha"] = sha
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
    assert f"/blob/{sha}/value#L1" in api.pulls[0]["body"]
    assert state(store) == "complete"
    assert f"/pull/{api.pulls[0]['number']}" in api.comments[-1]["body"]
    watcher = store.claim()
    assert watcher["kind"] == "pull" and watcher["issue"] == api.pulls[0]["number"]
    assert watcher["data"]["last_commit"] == sha
    assert not watcher["data"].get("assignment_issues")


@pytest.mark.parametrize("case", ["duplicate", "distinct", "unsafe", "moved", "merged_duplicate", "closed_unmerged"])
def test_issue_followup_uses_existing_pr_only_for_the_requested_change(start, monkeypatch, case):
    store, api, editor, runner = start(kind="issue")
    runner.run(store.claim())
    pull = api.pulls[0]
    branch, _, first = api.updates[0]
    pull["head"].update(ref=branch, repo={"full_name": REPO})
    pull["base"].update(sha=api.main, repo={"full_name": REPO})
    pull["user"] = {"login": "other" if case == "unsafe" else BOT}
    if case in {"merged_duplicate", "closed_unmerged"}:
        pull["state"] = "closed"
        pull["merged"] = case == "merged_duplicate"
    if case == "closed_unmerged":
        runner.config["mode"] = "shadow"
    runner.config["pull_checks"] = {str(pull["number"]): [["acceptance-check"]]}
    request = (
        REQUEST if case in {"duplicate", "merged_duplicate", "closed_unmerged"}
        else "@widget-helper change the display to three, as a separate request."
    )
    payload = delivery("issue_comment", request)
    payload["comment"]["id"] = 50
    original_rest = api.rest

    def rest(method, path, **kwargs):
        if method == "GET" and path.endswith("/issues/comments/50"):
            return payload["comment"]
        return original_rest(method, path, **kwargs)

    def refashion(task, path, cancelled):
        if case == "closed_unmerged":
            assert task.checks == (("test",),)
            assert task.base_sha == api.main
        else:
            assert task.checks == (("test",), ("acceptance-check",))
            assert task.base_sha == pull["head"]["sha"]
        assert git(path, "show", "HEAD:value") == (b"one\n" if case == "closed_unmerged" else b"two\n")
        editor.bases.append(task.base_sha)
        if case == "moved" and len(editor.bases) == 2:
            git(api.path, "checkout", "--detach", first)
            advanced = commit(api.path, "external", "Parallel change\n")
            git(api.path, "update-ref", f"refs/heads/{branch}", advanced, first)
            api.refs[branch] = pull["head"]["sha"] = advanced
        (path / "value").write_text("two\n" if case == "closed_unmerged" else "three\n")
        return SimpleNamespace(
            patch=git(path, "diff"), checks=(CheckEvidence(("test",), 0, "ok"),),
            usage={}, route_trace=(), refinement=None,
        )

    monkeypatch.setattr(api, "rest", rest)
    monkeypatch.setattr(editor, "execute", refashion)
    body = json.dumps(payload).encode()
    key = b"fixture"
    with TestClient(create_app(store, key, {REPO: runner.config}, BOT)) as client:
        assert client.post("/webhook", content=body, headers={
            "X-Hub-Signature-256": "sha256=" + hmac.new(key, body, hashlib.sha256).hexdigest(),
            "X-GitHub-Event": "issue_comment", "X-GitHub-Delivery": "followup",
        }).status_code == 202
    runner.run(store.claim())
    if case == "moved":
        assert len(api.updates) == 1
        runner.run(store.claim())
    assert len(api.pulls) == 1
    [followup] = status(store, REPO, delivery="followup")
    if case == "closed_unmerged":
        assert followup["state"] == "shadow_complete"
        assert len(editor.bases) == 2 and len(api.updates) == 1
        return
    assert "#issuecomment-50" in api.comments[-1]["body"]
    if case in {"distinct", "moved"}:
        assert len(api.updates) == 2
        assert len(editor.bases) == (3 if case == "moved" else 2)
        assert api.updates[-1][:2] == (branch, editor.bases[-1])
        assert git(api.path, "show", pull["head"]["sha"] + ":value") == b"three\n"
        if case == "moved":
            assert git(api.path, "show", pull["head"]["sha"] + ":external") == b"Parallel change\n"
        assert followup["state"] == "complete" and "Updated" in api.comments[-1]["body"]
    else:
        assert len(editor.bases) == len(api.updates) == 1
        assert followup["state"] == ("waiting" if case == "unsafe" else "complete")
        if case == "merged_duplicate":
            assert "closed pull request" in api.comments[-1]["body"]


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
        assert len(api.comments) == 2 and sha in api.comments[1]["body"]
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
    assert len(api.comments) == 2 and api.updates[0][2] in api.comments[-1]["body"]


def test_mixed_mention_answers_from_verified_commit_and_reuses_explanation(start, monkeypatch):
    request = "@widget-helper change the displayed value to two and explain why the settings page shows two."
    store, api, editor, runner = start(message=request, expected_text=request)
    explained = []

    def answer(task, checkout, *, cancelled):
        assert git(checkout, "show", task.base_sha + ":value") == b"two\n"
        explained.append(task.base_sha)
        return VerifiedAnswer(
            "The display reads the new value.",
            (Citation("value", 1, 1, "two"),),
            task.base_sha,
        )

    monkeypatch.setattr(editor, "answer", answer, raising=False)
    original_rest = api.rest

    def crash_after_reply(method, path, **kwargs):
        result = original_rest(method, path, **kwargs)
        if method == "POST" and path.endswith("/issues/3/comments"):
            raise ControllerStopped
        return result

    with monkeypatch.context() as stopped:
        stopped.setattr(api, "rest", crash_after_reply)
        with pytest.raises(ControllerStopped):
            runner.run(store.claim(ttl=1))
    resumed = Store(store.path, lambda: 102)
    Controller(resumed, api, editor, runner.config, BOT).run(resumed.claim())
    assert explained == [api.updates[0][2]]
    assert state(resumed) == "complete" and len(api.comments) == 2
    assert "The display reads the new value." in api.comments[-1]["body"]
    assert f"/blob/{explained[0]}/value#L1" in api.comments[-1]["body"]


def test_existing_behavior_request_returns_pinned_evidence_without_writes(start, monkeypatch):
    request = "@widget-helper verify that the display already reads one."
    store, api, editor, runner = start(message=request, expected_text=request)
    origin = api.refs["topic"]

    def answer(task, checkout, *, cancelled):
        assert task.base_sha == origin
        assert git(checkout, "show", origin + ":value") == b"one\n"
        return VerifiedAnswer("The display reads one.", (Citation("value", 1, 1, "one"),), origin)

    monkeypatch.setattr(editor, "answer", answer, raising=False)
    runner.run(store.claim())
    assert state(store) == "complete" and not api.updates and not editor.bases
    assert f"/blob/{origin}/value#L1" in api.comments[-1]["body"]


def test_mixed_mention_clarification_keeps_verified_patch_without_another_edit(start, monkeypatch):
    request = "@widget-helper change the displayed value to two and explain why the display reads two."
    store, api, editor, runner = start(message=request, expected_text=request)
    attempted = []

    def answer(task, checkout, *, cancelled):
        assert git(checkout, "show", task.base_sha + ":value") == b"two\n"
        attempted.append(task.base_sha)
        if len(attempted) == 1:
            raise NeedsClarification("Which layer of the display should I explain?")
        assert "Explain the settings layer." in task.instructions
        return VerifiedAnswer("The settings layer reads the new value.",
                              (Citation("value", 1, 1, "two"),), task.base_sha)

    monkeypatch.setattr(editor, "answer", answer, raising=False)
    runner.run(store.claim())
    assert state(store) == "waiting" and not api.updates
    api.comments.append({"id": 100, "body": "Explain the settings layer.",
                         "user": {"type": "User", "login": "Operator"}})
    refresh_waiting_mentions(api, store, REPO, runner.config, BOT)
    runner.run(store.claim())
    assert state(store) == "complete" and len(api.updates) == len(editor.bases) == 1
    assert attempted == [api.updates[0][2]] * 2
    assert "The settings layer reads the new value." in api.comments[-1]["body"]


@pytest.mark.parametrize("incident", ["interruption", "outage", "coding_limit"])
def test_mixed_explanation_retry_does_not_reedit_verified_bytes(start, monkeypatch, incident):
    request = "@widget-helper change the displayed value to two and explain why it reads two."
    store, api, editor, runner = start(message=request, expected_text=request)
    calls = []

    def answer(task, checkout, *, cancelled):
        assert git(checkout, "show", task.base_sha + ":value") == b"two\n"
        calls.append(task.base_sha)
        if len(calls) == 1:
            if incident == "interruption":
                raise ControllerStopped
            if incident == "outage":
                task.observe_model("failed-answer", "start", "answer", None, None)
                task.observe_model("failed-answer", "end", "answer", None, None,
                                   {"input_tokens": 0, "output_tokens": 0})
                raise ProviderExhausted(60_000, {"gateway": "cooldown"})
        assert task.answer_request_limit == {"interruption": 3, "outage": 2, "coding_limit": 1}[incident]
        return VerifiedAnswer("The settings use the new value.", (Citation("value", 1, 1, "two"),), task.base_sha)

    monkeypatch.setattr(editor, "answer", answer, raising=False)
    job = store.claim(ttl=1)
    if incident == "interruption":
        with pytest.raises(ControllerStopped):
            runner.run(job)
        resumed = Store(store.path, lambda: 102)
    elif incident == "outage":
        with pytest.raises(ProviderExhausted) as exhausted:
            runner.run(job)
        _defer_provider(store, job, exhausted.value, {"gateway"})
        assert Store(store.path, lambda: 59_999).claim() is None
        resumed = Store(store.path, lambda: 60_000)
    else:
        editor.limits = Limits(model_requests=1)
        execute = editor.execute

        def edit(task, checkout, cancelled):
            task.observe_model("coding-call", "start", "coding", None, None)
            task.observe_model("coding-call", "success", "coding", "gateway", "fixture",
                               {"input_tokens": 5, "output_tokens": 3})
            return execute(task, checkout, cancelled)

        monkeypatch.setattr(editor, "execute", edit)
        runner.run(job)
        resumed = Store(store.path, store.clock)
        assert not calls
    assert len(editor.bases) == 1 and not api.updates and len(api.comments) == 1
    Controller(resumed, api, editor, runner.config, BOT).run(resumed.claim())
    assert state(resumed) == "complete" and len(editor.bases) == len(api.updates) == 1
    assert calls == [api.updates[0][2]] * (1 if incident == "coding_limit" else 2)


def test_mention_clarification_resumes_the_same_task(start):
    store, api, editor, runner = start()

    def ask():
        editor.after_edit = None
        raise NeedsClarification("What should the display show?")

    editor.after_edit = ask
    runner.run(store.claim())
    assert state(store) == "waiting"
    with store.tx() as db:
        assert db.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1
    api.comments.append({"id": 100, "body": "Use two.", "user": {"type": "User", "login": "Operator"}})
    refresh_waiting_mentions(api, store, REPO, runner.config, BOT)
    runner.run(store.claim())
    assert state(store) == "complete"
    assert "Use two." in editor.tasks[-1].instructions
    assert len(api.updates) == 1


def test_issue_mention_recovers_watcher_after_github_created_the_pr(start):
    store, api, editor, runner = start(kind="issue")
    api.failure, api.stopped = "pull", True
    with pytest.raises(ControllerStopped):
        runner.run(store.claim(ttl=1))
    assert len(api.pulls) == len(editor.bases) == 1
    resumed = Store(store.path, lambda: 102)
    Controller(resumed, api, editor, runner.config, BOT).run(resumed.claim())
    assert len(api.pulls) == len(editor.bases) == 1
    watcher = resumed.claim()
    assert watcher["kind"] == "pull" and watcher["data"]["mention_issue"] == 3


def test_issue_mention_recovers_existing_pull_watcher_when_request_is_withdrawn_after_creation(start):
    store, api, editor, runner = start(kind="issue")
    api.failure, api.stopped = "pull", True
    with pytest.raises(ControllerStopped):
        runner.run(store.claim(ttl=1))
    pull = api.pulls[0]
    branch = api.updates[0][0]
    pull["head"].update(ref=branch, repo={"full_name": REPO})
    pull["base"].update(sha=api.main, repo={"full_name": REPO})
    pull["user"] = {"login": BOT}
    api.trigger["body"] = "Withdrawing this request."
    resumed = Store(store.path, lambda: 102)
    with pytest.raises(LeaseLost):
        Controller(resumed, api, editor, runner.config, BOT).run(resumed.claim())
    assert state(resumed) == "cancelled" and len(api.pulls) == len(editor.bases) == 1
    assert len(api.comments) == 1
    watcher = resumed.claim()
    assert watcher is not None and watcher["kind"] == "pull" and watcher["issue"] == pull["number"]


@pytest.mark.parametrize("mixed", [False, True])
def test_mention_created_pull_watcher_repairs_without_issue_assignment(start, monkeypatch, mixed):
    store, api, editor, runner = start(kind="issue")
    runner.run(store.claim())
    pull = api.pulls[0]
    branch = api.updates[0][0]
    pull["head"].update(ref=branch, repo={"full_name": REPO})
    pull["base"].update(sha=api.main, repo={"full_name": REPO})
    pull["user"] = {"login": BOT}
    replies = []
    original_rest, original_paginate, original_push = api.rest, api.paginate, api.push

    def rest(method, path, **kwargs):
        if method == "POST" and path.endswith("/issues/21/comments"):
            row = {"id": 208, "user": {"login": BOT}, **kwargs["json"]}
            replies.append(row)
            return row
        return original_rest(method, path, **kwargs)

    def paginate(path, params=None):
        return replies if path.endswith("/issues/21/comments") else original_paginate(path, params)

    def push(repo, path, branch, expected_head, sha, **kwargs):
        original_push(repo, path, branch, expected_head, sha, **kwargs)
        pull["head"]["sha"] = sha

    request = "Change the value to three instead."
    if mixed:
        request += " Explain why the display reads three."
    finding = Feedback("conversation:88:revision", "conversation:88", None, request, "maintainer")
    monkeypatch.setattr(controller_module, "collect_reviews", lambda *args, **kwargs: ReviewBatch(
        pull["head"]["sha"], (finding,),
    ))
    monkeypatch.setattr(api, "rest", rest)
    monkeypatch.setattr(api, "paginate", paginate)
    monkeypatch.setattr(api, "push", push)

    def repair(task, path, cancelled):
        assert finding.body in task.instructions
        (path / "value").write_text("three\n")
        return SimpleNamespace(
            patch=git(path, "diff"), checks=(CheckEvidence(("test",), 0, "ok"),),
            usage={}, route_trace=(), refinement=None,
        )

    def answer(task, checkout, *, cancelled):
        assert mixed
        assert git(checkout, "show", task.base_sha + ":value") == b"three\n"
        return VerifiedAnswer(
            "The new data supplies three.", (Citation("value", 1, 1, "three"),), task.base_sha,
        )

    monkeypatch.setattr(editor, "execute", repair)
    monkeypatch.setattr(editor, "answer", answer, raising=False)
    runner.run(store.claim())
    assert len(api.pulls) == 1
    assert git(api.path, "show", pull["head"]["sha"] + ":value") == b"three\n"
    assert len(replies) == 1 and pull["head"]["sha"] in replies[0]["body"]
    if mixed:
        assert "The new data supplies three." in replies[0]["body"]


def test_fork_mention_recovers_an_already_posted_reply_after_head_moves(start, monkeypatch):
    store, api, editor, runner = start()
    api.subject["head"]["repo"]["full_name"] = "contributor/widget"
    api.refs.pop("topic")
    original_rest = api.rest

    def crash_after_reply(method, path, **kwargs):
        result = original_rest(method, path, **kwargs)
        if method == "POST" and path.endswith("/issues/3/comments"):
            raise ControllerStopped
        return result

    with monkeypatch.context() as stopped:
        stopped.setattr(api, "rest", crash_after_reply)
        with pytest.raises(ControllerStopped):
            runner.run(store.claim(ttl=1))
    api.subject["head"]["sha"] = commit(api.path, "later", "new fork work\n")
    resumed = Store(store.path, lambda: 102)
    Controller(resumed, api, editor, runner.config, BOT).run(resumed.claim())
    assert state(store) == "complete"
    assert len(api.comments) == 2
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

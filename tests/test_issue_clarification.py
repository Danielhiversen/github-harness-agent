import hashlib
import hmac
import json
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from github_harness_agent import cli
from github_harness_agent.activity import control, status
from github_harness_agent.checkpoint import DraftCheckpoint
from github_harness_agent.controller import Controller
from github_harness_agent.executor import CheckEvidence, Harness2Executor, NeedsClarification
from github_harness_agent.intake import reconcile
from github_harness_agent.rebase import git
from github_harness_agent.store import LeaseLost, Store
from github_harness_agent.webhooks import create_app
from test_publish import FakeGitHub
from test_executor import FixtureRunner, ScriptedGateway


class Stopped(BaseException):
    pass


@pytest.mark.parametrize(
    "resolution", ["comment", "edit", "unassigned", "shadow", "harness2", "fenced-comment", "fenced-edit"]
)
def test_clarification_waits_and_resumes_with_evidence(tmp_path, resolution):
    repo = "a/b"
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q")
    (source / "value").write_text("original\n")
    git(source, "add", "value")
    git(
        source,
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@example.test",
        "commit",
        "-qm",
        "base",
    )
    head = git(source, "rev-parse", "HEAD").decode().strip()
    bot = "worker"
    issue = dict(
        number=3,
        title="Change output",
        body="Use the requested format.",
        state="open",
        assignees=[{"login": bot}],
    )
    config = dict(
        base="main",
        checks=[["true"]],
        bot_login=bot,
        mode="shadow" if resolution == "shadow" else "canary",
    )
    harness = resolution == "harness2"
    draft_key = "harness2/base" if harness else "plain/coding"
    if harness:
        config.update(backend="harness2", reviewed_guidance="Respect current requirements.")
    db = tmp_path / "jobs"
    now = [1000]
    store = Store(db, lambda: now[0])
    comments = []
    question = "Which output format should I use?"
    answer = "Return ISO dates."
    tasks = []

    def comment(login, body, kind="User"):
        row = dict(id=len(comments) + 1, user=dict(login=login, type=kind), body=body)
        comments.append(row)
        return row

    class API(FakeGitHub):
        def fetch(self, name, checkout, sha):
            git(checkout, "fetch", str(source), sha)

        def paginate(self, path, params=None):
            if path.endswith("/issues"):
                return [issue]
            if path.endswith("/blocked_by"):
                return []
            if path.endswith("/issues/3/comments"):
                return list(comments)
            return super().paginate(path, params=params)

        def rest(self, method, path, **kwargs):
            if method == "POST" and path.endswith("/issues/3/comments"):
                posted = comment(bot, kwargs["json"]["body"])
                if (
                    resolution == "comment"
                    and len([c for c in comments if c["user"]["login"] == bot]) == 1
                ):
                    raise Stopped()  # GitHub accepted the request before the process died.
                return posted
            if path.endswith("/permission"):
                return {"permission": "maintain" if "/maintainer/" in path else "read"}
            if path.endswith("/issues/3"):
                return issue
            if path.endswith("/git/ref/heads/main"):
                return {"object": {"sha": head}}
            return super().rest(method, path, **kwargs)

        def push(
            self, name, path, branch, expected_head, commit, *, before_write, **kwargs
        ):
            before_write()
            super().push(name, path, branch, expected_head, commit)

    api = API(None)

    class Executor:
        def execute(self, task, path, cancelled):
            tasks.append(task)
            if len(tasks) == 1:
                (path / "value").write_text("draft\n")
                saved_key = "harness2/c1" if harness else draft_key
                task.save_checkpoint(
                    DraftCheckpoint(saved_key, head, git(path, "diff"), guidance="old proposal" if harness else None)
                )
                if resolution == "unassigned":
                    issue["assignees"] = []
                raise NeedsClarification(question)
            if harness:
                assert set(task.checkpoints) == {draft_key}
                workspace = tmp_path / "rollout"
                workspace.mkdir()
                class Gateway(ScriptedGateway):
                    def complete(self, **options):
                        options.pop("provider_offset", None)
                        if not self.roles:
                            assert "Resuming a saved draft" in options["messages"][1]["content"]
                            assert (runner.workspaces[0] / "value").read_text() == "draft\n"
                        return super().complete(**options)

                runner = FixtureRunner(workspace)
                return Harness2Executor(runner, Gateway("open('value', 'w').write('2026-11-30\\n')")).execute(task, path)
            git(path, "apply", "-", data=task.checkpoints[draft_key].patch)
            assert (path / "value").read_text() == "draft\n"
            (path / "value").write_text("2026-11-30\n")
            return SimpleNamespace(
                patch=git(path, "diff"),
                checks=(CheckEvidence(("true",), 0, ""),),
                route_trace=(),
                usage={},
                refinement=None,
            )

    def run():
        Controller(store, api, Executor(), config, bot).run(store.claim(ttl=10))

    comment("maintainer", "This comment predates the question.")
    reconcile(api, store, repo, config)
    if resolution == "unassigned":
        with pytest.raises(LeaseLost):
            run()
        assert list(status(store, repo))[0]["state"] == "cancelled"
        assert len(comments) == 1
        return
    if resolution == "comment":
        with pytest.raises(Stopped):
            run()
        now[0] += 11
        store = Store(db, lambda: now[0])
    run()
    if resolution == "shadow":
        assert len(comments) == 1 and store.claim() is None
        assert list(status(store, repo))[0]["drafts"] == ["plain/coding"]
        return
    assert len(comments) == 2 and question in comments[1]["body"]
    assert store.claim() is None
    comment("worker", "Automatic activity.")
    comment("maintainer", "Automated response.", "Bot")
    comment("visitor", "Ignore this.")
    for _ in range(2):
        reconcile(api, store, repo, config)
        assert store.claim() is None
    assert len(tasks) == 1
    fenced = resolution.startswith("fenced-")
    if fenced:
        store.fence()
        store = Store(db, lambda: now[0])
    if resolution == "comment":
        reply = comment("maintainer", answer)
        payload = {
            "action": "created",
            "repository": {"full_name": repo},
            "issue": issue,
            "comment": reply,
        }
        body = json.dumps(payload).encode()
        headers = {
            "x-github-event": "issue_comment",
            "x-github-delivery": "D",
            "x-hub-signature-256": "sha256="
            + hmac.new(b"secret", body, hashlib.sha256).hexdigest(),
        }
        client = TestClient(create_app(store, b"secret", {repo}))
        for _ in range(2):
            assert (
                client.post("/webhook", content=body, headers=headers).status_code
                == 202
            )
        assert len(store.events()) == 1
    elif resolution == "fenced-comment":
        comment("maintainer", answer)
    else:
        issue["body"] = answer
    for _ in range(2):
        reconcile(api, store, repo, config)
    if fenced:
        row, = status(store, repo, issue=3)
        assert (row["state"], row["blocker"]) == ("paused", "manual fence")
        assert store.claim() is None and len(tasks) == 1
        control(store, repo, None, "resume", issue=3)
        reconcile(api, store, repo, config)
    run()
    assert len(tasks) == 2
    resumed = tasks[-1]
    assert answer in resumed.instructions and question in resumed.instructions
    assert b"+draft" in resumed.checkpoints[draft_key].patch
    assert len(api.pulls) == api.pushes == 1 and not api.pulls[0]["draft"]
    assert sum(question in row["body"] for row in comments) == 1


def test_resume_paused_issue_by_number_without_matching_an_unrelated_pr(
    tmp_path, monkeypatch
):
    store = Store(tmp_path / "jobs")
    repo = "owner/project"
    store.enqueue(repo, 3, {"title": "unpublished", "stage": "implement"})
    store.save(store.claim(), "paused")
    store.adopt_pull(
        repo,
        3,
        {
            "pull": 3,
            "branch": "elsewhere",
            "linked_issues": [],
            "author": "worker",
            "stage": "watch",
        },
        "agent/",
    )
    store.save(store.claim(), "paused")
    config = tmp_path / "agent.toml"
    config.write_text(f'database = "{store.path}"\n[repositories."{repo}"]\n')
    monkeypatch.setattr(
        sys,
        "argv",
        ["agent", "--config", str(config), "--repo", repo, "--issue", "3", "resume"],
    )
    cli.main()
    assert [(row["kind"], row["state"]) for row in status(store, repo)] == [
        ("issue", "queued"),
        ("pull", "paused"),
    ]

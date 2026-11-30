import json

import pytest

from github_harness_agent import controller
from github_harness_agent.activity import control
from github_harness_agent.cli import _defer_provider
from github_harness_agent.controller import Controller, git
from github_harness_agent.executor import PlainExecutor
from github_harness_agent.providers import ProviderExhausted
from github_harness_agent.reviews import Feedback, ReviewBatch
from github_harness_agent.store import Store

from test_executor import ScriptedGateway, fixture
from test_intake import pull


def test_body_review_switches_once_and_pauses_without_spending_empty_budget_on_outage(
    tmp_path, fixture, monkeypatch
):
    task, source, runner = fixture
    head = task.base_sha
    repo, branch = "owner/repo", "feature/existing"
    request = pull(19, branch)
    request["head"]["sha"] = request["base"]["sha"] = head
    finding = Feedback("body-finding", "", None, "Set the number to 4.", "maintainer")
    reads = []

    def read_reviews(*args, **kwargs):
        reads.append(head)
        return ReviewBatch(head, (finding,))

    monkeypatch.setattr(controller, "collect_reviews", read_reviews)

    class API:
        def rest(self, method, path):
            assert method == "GET"
            if path.endswith("/pulls/19"):
                return request
            assert "/git/ref/heads/" in path
            return {"object": {"sha": head}}

        def fetch(self, name, checkout, sha):
            git(checkout, "fetch", str(source), sha)

    class NoEditGateway(ScriptedGateway):
        def __init__(self):
            super().__init__(None)
            self.tools = []
            self.outage = False

        def complete(self, *, role, messages, tools, exclude=(), **kwargs):
            self.tools.append(tuple(tool["function"]["name"] for tool in tools))
            if self.outage:
                raise ProviderExhausted(None, {"fixture": "network failure"})
            reply = super().complete(role=role, messages=messages, tools=tools)
            if ("fixture", reply.configured_model) in exclude:
                reply.configured_model = "fallback-model"
            return reply

    clock = [100]
    store = Store(tmp_path / "job.db", lambda: clock[0])
    store.adopt_pull(repo, 19, {
        "pull": 19, "branch": branch, "author": "agent-user", "linked_issues": [],
        "stage": "watch", "title": request["title"], "body": "", "base": "release/2",
        "base_sha": head, "adopted_at": "2026-01-01T00:00:00Z", "seen": [],
        "threads": [], "round": 0,
    }, "agent/")
    gateway = NoEditGateway()
    worker = Controller(
        store, API(), PlainExecutor(runner, gateway), {"checks": task.checks}, "agent-user",
    )

    def saved():
        with store.tx() as db:
            row = db.execute("SELECT state,data FROM tasks").fetchone()
        return row["state"], json.loads(row["data"])

    for count in (1, 2):
        worker.run(store.claim())
        state, data = saved()
        assert state == "queued"
        assert data["finding_progress"]["empty_attempts"] == count
        assert all("run" in tools for tools in gateway.tools)

    gateway.outage = True
    job = store.claim()
    with pytest.raises(ProviderExhausted) as outage:
        worker.run(job)
    _defer_provider(store, job, outage.value, {"fixture"})
    state, data = saved()
    assert state == "queued"
    assert data["finding_progress"]["consecutive_empty"] == 2
    assert data["finding_progress"]["strategy"] == "focused_edit"
    clock[0] = data["retry_at"]
    gateway.outage = False
    gateway.tools.clear()
    worker.run(store.claim())
    state, data = saved()
    assert state == "paused"
    assert len(reads) == 4
    assert len(gateway.tools) == 3
    assert "run" in gateway.tools[0]
    assert gateway.tools[1:] == [("edit_file",), ("edit_file",)]
    assert data["finding_progress"] == {
        "head": head, "key": finding.key, "attempts": 4, "empty_attempts": 3,
        "consecutive_empty": 3, "model_turns": len(gateway.roles) + 1,
        "accepted_edits": 0, "rejected_edits": 0, "strategy": "focused_edit",
        "last_verification": "not_run",
    }
    assert finding.key in data["pause_reason"] and head[:12] in data["pause_reason"]
    assert "focused edit attempt" in data["pause_reason"]
    assert store.claim() is None
    control(store, repo, 19, "resume")
    _, resumed = saved()
    assert resumed["finding_progress"]["consecutive_empty"] == 0
    assert resumed["finding_progress"]["empty_attempts"] == 3
    assert resumed["finding_progress"]["strategy"] == "standard"
    gateway.tools.clear()
    worker.run(store.claim())
    assert all("run" in tools for tools in gateway.tools)
    assert saved()[1]["finding_progress"]["empty_attempts"] == 4

    # The same review key on a new head receives its own budget and counters.
    git(source, "-c", "user.name=T", "-c", "user.email=t@example.test",
        "commit", "--allow-empty", "-qm", "New head")
    head = git(source, "rev-parse", "HEAD").decode().strip()
    request["head"]["sha"] = request["base"]["sha"] = head
    worker.run(store.claim())
    assert saved()[1]["stage"] == "watch"
    worker.run(store.claim())
    progress = saved()[1]["finding_progress"]
    assert progress["head"] == head and progress["key"] == finding.key
    assert progress["attempts"] == progress["empty_attempts"] == 1

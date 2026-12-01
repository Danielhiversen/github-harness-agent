import pytest

import test_executor
import test_mention_flow
from github_harness_agent.executor import AttemptRejected, Harness2Executor, PlainExecutor
from test_publish import ControllerStopped


start = test_mention_flow.start
fixture = test_executor.fixture


class Unused:
    def complete(self, **request):
        pytest.fail("A pinned exact-line proof should need no model exchange")

    def workspace(self, *args):
        pytest.fail("A pinned exact-line proof should need no worker workspace")


@pytest.mark.parametrize("backend", [PlainExecutor, Harness2Executor])
@pytest.mark.parametrize("kind", ["issue", "pull"])
def test_signed_existing_change_uses_the_public_head_and_only_replies(start, backend, kind):
    text = "@widget-helper --codex Change `value` to contain the exact line `one`."
    store, api, _, controller = start(kind=kind, message=text)
    controller.executor = backend(Unused(), Unused())
    before = dict(api.refs)
    (api.path / "value").write_text("dirty local value\n")

    controller.run(store.claim())

    assert test_mention_flow.state(store) == "complete"
    head = before["topic"] if kind == "pull" else before["main"]
    assert len(api.comments) == 2
    assert "already contains the requested exact line" in api.comments[-1]["body"]
    assert f"/blob/{head}/value#L1" in api.comments[-1]["body"]
    assert api.refs == before and not api.updates and not api.pulls
    assert (api.path / "value").read_text() == "dirty local value\n"


def test_satisfied_reply_reuses_the_journal_after_a_lost_post(start, monkeypatch):
    text = "@widget-helper Change `value` to contain `one`."
    store, api, _, controller = start(kind="pull", message=text)
    controller.executor = PlainExecutor(Unused(), Unused())
    original = api.rest

    def lose_response(method, path, **kwargs):
        result = original(method, path, **kwargs)
        if method == "POST" and path.endswith("/issues/3/comments"):
            raise ControllerStopped()
        return result

    monkeypatch.setattr(api, "rest", lose_response)
    with pytest.raises(ControllerStopped):
        controller.run(store.claim())
    monkeypatch.setattr(api, "rest", original)
    store.clock = lambda: 1100
    controller.run(store.claim())

    assert test_mention_flow.state(store) == "complete"
    assert len(api.comments) == 2 and not api.updates and not api.pulls


def test_public_head_change_fences_the_already_satisfied_reply(start, monkeypatch):
    text = "@widget-helper Change `value` to contain `one`."
    store, api, _, controller = start(kind="pull", message=text)
    controller.executor = PlainExecutor(Unused(), Unused())
    execute = controller.executor.execute

    def move_head(*args, **kwargs):
        proof = execute(*args, **kwargs)
        updated = test_mention_flow.commit(api.path, "value", "no longer present\n")
        api.refs["topic"] = updated
        api.subject["head"]["sha"] = updated
        return proof

    monkeypatch.setattr(controller.executor, "execute", move_head)
    controller.run(store.claim())

    assert test_mention_flow.state(store) == "queued"
    assert len(api.comments) == 1 and not api.updates and not api.pulls


def test_unmatched_or_multi_request_change_cannot_be_closed_by_a_general_passing_check(fixture):
    from dataclasses import replace

    from github_harness_agent.answers import exact_line_request

    assert exact_line_request("Change `number.txt` to contain `3` and delete `test_number.py`.") is None
    task, checkout, runner = fixture
    gateway = test_executor.ScriptedGateway(None)
    task = replace(task, required_existing_line=exact_line_request("Change `number.txt` to contain `4`."),
                   checks=((gateway.python, "-c", "pass"),), use_codex=True)
    with pytest.raises(AttemptRejected, match="empty patch"):
        PlainExecutor(runner, gateway).execute(task, checkout)
    assert gateway.roles == ["coding"] and gateway.codex_modes == [True]


def test_patch_replay_explains_why_a_verified_no_change_is_not_a_patch(fixture):
    from github_harness_agent.replay_worker import run_case

    task, checkout, _ = fixture
    case = {"repository": task.repository, "checkout": str(checkout), "base_sha": task.base_sha,
            "instructions": "Change `number.txt` to contain `3`.", "checks": [["true"]]}
    with pytest.raises(ValueError, match="already satisfies the request"):
        run_case(case, "plain", PlainExecutor(Unused(), Unused()))


def test_controller_rejects_an_unrelated_citation_from_its_executor(start):
    from types import SimpleNamespace

    from github_harness_agent.answers import AlreadySatisfied, Citation
    from github_harness_agent.executor import ExecutionError

    text = "@widget-helper Change `value` to contain `one`."
    store, api, _, controller = start(kind="pull", message=text)
    controller.executor = SimpleNamespace(execute=lambda task, *args, **kwargs: AlreadySatisfied(
        "According to these unrelated lines, the task is done.",
        (Citation("notes", 1, 1, "contributor work"),), task.base_sha,
    ))
    with pytest.raises(ExecutionError, match="did not prove the selected public revision"):
        controller.run(store.claim())
    assert len(api.comments) == 1 and not api.updates and not api.pulls


def test_existing_review_finding_only_replies_on_its_original_thread(fixture):
    from datetime import datetime, timezone

    from github_harness_agent.discussion_replay import replay_discussion
    from github_harness_agent.rebase import git
    from test_intake import pull
    from test_reviews import comment, connection, review, thread

    task, checkout, _ = fixture
    sha = task.base_sha
    git(checkout, "branch", "release/2", sha)
    git(checkout, "branch", "agent/topic", sha)
    item = thread("existing", [comment(8, body="Change `number.txt` to contain `3`.")])
    item.update(path="number.txt", line=1, isOutdated=False)
    request = pull(3, "agent/topic", author="harness[bot]")
    request["base"]["sha"] = sha

    def graph(field, nodes):
        return {"repository": {"pullRequest": {"state": "OPEN", "headRefOid": sha, field: connection(nodes)}}}

    frame = {
        "branch": "agent/topic",
        "rest": {
            "GET /repos/owner/repo/pulls/3": request,
            "GET /repos/owner/repo/collaborators/maintainer/permission": {"permission":"maintain"},
        },
        "graphql": {
            "ReviewBodies": graph("reviews", [review(7)]),
            "ReviewThreads": graph("reviewThreads", [item]),
            "ReplyTarget": {"node": {"isResolved": False}},
        },
    }
    case = {"repository": "owner/repo", "checkout": str(checkout), "discussion": {
        "bot_login": "harness[bot]", "pull": 3,
        "start_time": datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp(),
        "config": {"mode": "canary", "checks": [["true"]]},
        "initial": {"author": "harness[bot]", "branch": "agent/topic", "title": request["title"],
                    "body": "", "stage": "watch", "base": "release/2", "base_sha": sha,
                    "linked_issues": [], "threads": [], "seen": [], "adopted_at": None,
                    "allowed_ci_rounds": 0, "round": 0},
        "frames": [frame, frame | {"restart": True, "advance_seconds": 60}],
    }}
    outcome = replay_discussion(case, "plain", PlainExecutor(Unused(), Unused()))
    assert list(outcome["dispositions"].values()).count("already_satisfied") == 1
    assert outcome["patch"] == "" and outcome["head"] == sha
    [reply] = outcome["reply_artifacts"]
    assert reply["path"] == "/repos/owner/repo/pulls/3/comments"
    assert f"/blob/{sha}/number.txt#L1" in reply["body"]


def test_unicode_separator_is_not_a_git_source_line_boundary(fixture):
    from github_harness_agent.answers import exact_line_request, prove_exact_line
    from github_harness_agent.rebase import git

    _, checkout, _ = fixture
    (checkout / "number.txt").write_text("prefix\u20283\n")
    git(checkout, "add", "number.txt")
    git(checkout, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "source")
    sha = git(checkout, "rev-parse", "HEAD").decode().strip()
    condition = exact_line_request("Change `number.txt` to contain `3`.")
    assert prove_exact_line(checkout, sha, condition, lambda: 5, lambda: False) is None

"""Integration between durable jobs, verified Git objects and the PR writer."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from github_harness_agent import controller
from github_harness_agent.controller import Controller, git
from github_harness_agent.checkpoint import DraftCheckpoint
from github_harness_agent.executor import (
    REVIEW_ROUND_EXHAUSTED,
    AttemptRejected,
    CheckEvidence,
    PlainExecutor,
    ReviewRoundExhausted,
    RouteEvidence,
)
from github_harness_agent.intake import adopt_open_pulls, reconcile
from github_harness_agent.reviews import Feedback, ReviewBatch
from github_harness_agent.store import Store
from github_harness_agent.worker import ExecutionError

from test_executor import FixtureRunner
from test_intake import pull
from test_publish import FakeGitHub


def test_candidate_diagnostics_log_check_categories_without_private_data(caplog):
    caplog.set_level("INFO")
    route = RouteEvidence("coding", "kilo-free", "private upstream identifier", {}, "model:free")
    cause = ExecutionError("private verification summary")
    cause.checks = (CheckEvidence(("uv", "run", "pytest", "private/check.py"), 2, "private output"),)
    error = AttemptRejected("private error", route, (route,))
    error.__cause__ = cause
    job = {"repo": "a/b", "kind": "pull", "issue": 19, "generation": 3, "attempts": 9, "data": {"pull": 19}}
    controller._log_candidate_rejection(job, error, "a" * 40)
    assert "reason=verification_failed" in caplog.text
    assert "failed_checks=1:pytest:2" in caplog.text and "model=model:free" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize(
    "scenario",
    [
        "stable", "moving", "conflict", "fallback", "aggregate", "aggregate-legacy",
        "changed-checks", "changed-image", "changed-protection", "legacy-policy",
        "resumed-repair-changed-checks",
        "moving-operator-failure", "partial-review", "edited-issue", "unassigned-issue",
        "withdrawn-review", "edited-prepared-review", "withdrawn-after-push", "green-unrelated",
        "reclassified-pre-push",
    ],
)
def test_issue_and_review_update_the_same_pull(tmp_path, monkeypatch, scenario, caplog):
    caplog.set_level("INFO")
    operator_failure = scenario == "moving-operator-failure"
    move_target = scenario in {"moving", "conflict"} or operator_failure
    if operator_failure:
        stock_check = (sys.executable, "-c", "pass")
        operator_check = (
            sys.executable, "-c", "from pathlib import Path\nraise SystemExit(Path('during').exists())",
        )
        runner_path = tmp_path / "revalidate"
        runner_path.mkdir()
        verifier = PlainExecutor(FixtureRunner(runner_path), None)
        rechecks = []
    repo = tmp_path / "project"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "value").write_text("zero\n")
    git(repo, "add", "value")
    if scenario == "stable":
        (repo / "example.py").write_text("initial_value = 72\n")
        git(repo, "add", "example.py")
    git(
        repo,
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@example.test",
        "commit",
        "-qm",
        "baseline",
    )
    base = git(repo, "rev-parse", "HEAD").decode().strip()
    target = {"main": base, "release": base}
    move_at_push = scenario == "moving"
    review_changed = False
    review_race = scenario in {"withdrawn-review", "edited-prepared-review", "withdrawn-after-push"}
    interrupt_push = scenario in {"edited-prepared-review", "withdrawn-after-push"}
    aggregate = scenario.startswith("aggregate")
    prior = RouteEvidence("coding", "earlier", "actual", {}, "earlier-model")
    last = RouteEvidence("coding", "latest", "actual", {}, "latest-model")
    individual = RouteEvidence("coding", "individual", "actual", {}, "individual-model")

    def commit_file(parent, name, contents, author="T"):
        git(repo, "checkout", "--detach", parent)
        (repo / name).write_text(contents)
        git(repo, "add", name)
        git(
            repo,
            "-c",
            f"user.name={author}",
            "-c",
            "user.email=t@example.test",
            "commit",
            "-qm",
            f"Add {name}",
        )
        return git(repo, "rev-parse", "HEAD").decode().strip()

    issue = dict(
        number=3, title="change value", state="open", labels=[{"name": "agent:ready"}],
        assignees=[{"login": "app[bot]"}]
    )
    if scenario == "stable":
        issue["body"] = "The default in example.py:1 is outdated."

    class API(FakeGitHub):
        def rest(self, method, path, **kw):
            if path.endswith("/permission"):
                return {"permission": "maintain"}
            if path.endswith("/issues/3"):
                return issue
            if path.rsplit("/", 1)[-1] in target:
                return {"object": {"sha": target[path.rsplit("/", 1)[-1]]}}
            if path.endswith("/pulls/21"):
                return self.pulls[0]
            result = super().rest(method, path, **kw)
            if method == "POST" and path.endswith("/git/refs"):
                git(repo, "update-ref", kw["json"]["ref"], kw["json"]["sha"])
            if path.endswith("/pulls"):
                result["head"].update(ref="agent/issue-3", repo={"full_name": "a/b"})
            return result

        def graphql(self, query, variables):
            self.pulls[0]["draft"] = False

        def paginate(self, path, params=None):
            if path.endswith("/issues"):
                return [issue]
            if path.endswith("/events"):
                return [
                    dict(
                        event="labeled",
                        label={"name": "agent:ready"},
                        actor={"login": "owner"},
                    )
                ]
            if path.endswith("/blocked_by"):
                return []
            return super().paginate(path, params=params)

        def fetch(self, name, path, sha):
            git(path, "fetch", str(repo), sha)

        def push(self, name, path, branch, expected_head, commit, **kwargs):
            nonlocal move_at_push, review_changed, interrupt_push
            if self.pulls and scenario in {"withdrawn-review", "reclassified-pre-push"}:
                review_changed = True
            if self.pulls and interrupt_push and scenario == "edited-prepared-review":
                interrupt_push = False
                raise controller.TargetMoved("interrupted before push")
            if self.pulls and move_at_push:
                move_at_push = False
                target["release"] = commit_file(
                    target["release"], "last-minute", "moved before push\n"
                )
            if guard := kwargs.get("before_write"):
                guard()
            super().push(name, path, branch, expected_head, commit)
            git(repo, "fetch", str(path), commit)
            git(repo, "update-ref", "refs/heads/" + branch, commit, expected_head)
            if self.pulls:
                self.pulls[0]["head"]["sha"] = commit
                if interrupt_push and scenario == "withdrawn-after-push":
                    interrupt_push = False
                    raise controller.TargetMoved("interrupted after push")

    class Executor:
        def execute(self, task, path, cancelled):
            assert not cancelled()
            is_review = "Review requests" in task.instructions
            assert task.verify_base_first is is_review
            assert task.inline_review_threads == int(is_review)
            if scenario == "stable":
                assert ("initial_value = 72" in task.instructions) is not is_review
                assert ("issue-source" in task.context.read("sections", 1)["content"]) is not is_review
            if scenario == "fallback":
                if is_review:
                    assert task.excluded_models == ()
                elif not task.excluded_models:
                    candidate = RouteEvidence(
                        "coding", "fixture", "actual", {}, "configured"
                    )
                    raise AttemptRejected("empty patch", candidate, (candidate,))
                else:
                    assert task.excluded_models == (("fixture", "configured"),)
                    assert task.provider_offset == 1
            if is_review:
                if aggregate and task.retry_after_provider is None:
                    (path / "value").write_text("two\n")
                    task.save_checkpoint(
                        DraftCheckpoint(
                            "harness2/base",
                            task.base_sha,
                            git(path, "diff"),
                            last_editor=(last.route, last.configured_model),
                        )
                    )
                    raise ReviewRoundExhausted(
                        REVIEW_ROUND_EXHAUSTED, last, (prior, last)
                    )
                if aggregate:
                    assert task.retry_after_provider == last.route
                    assert task.excluded_models == (
                        (individual.route, individual.configured_model),
                    )
                    assert b"+two" in task.checkpoints["harness2/base"].patch
                feedback = json.loads(
                    task.instructions.split("Review requests against this commit:\n")[1]
                )
                if (
                    scenario == "partial-review"
                    and feedback[0]["key"] == "second-revision"
                ):
                    assert len(feedback) == 1
                    raise controller.NeedsClarification(
                        "Which example should the second request change?"
                    )
                assert [item["line"] for item in feedback] == [1]
                assert [item["key"] for item in feedback] == ["review-revision"]
                if move_target:
                    assert (path / "before").read_text() == "before edit\n"
                    assert (path / "human").read_text() == "human work\n"
                    target["release"] = commit_file(
                        target["release"], "during", "during edit\n"
                    )
            elif move_target:
                assert (
                    path / "main-before"
                ).read_text() == "main moved before editing\n"
                target["main"] = commit_file(
                    target["main"], "main-during", "main moved during editing\n"
                )
            (path / "value").write_text("two\n" if is_review else "one\n")
            patch = git(path, "diff")
            if scenario == "unassigned-issue":
                issue["assignees"] = []
            if scenario == "edited-issue":
                if "Previous requirements" not in task.instructions:
                    issue["body"] = "updated requirement"
                else:
                    assert "updated requirement" in task.instructions
                    assert b"+one" in task.checkpoints["plain/coding"].patch
            return SimpleNamespace(
                patch=patch,
                checks=(CheckEvidence(("test",), 0, "ok"),),
                route_trace=(),
                usage={},
                refinement=None,
            )

        def verify_patch(self, task, path, patch, cancelled):
            assert not cancelled()
            if "Review requests" in task.instructions:
                assert git(path, "show", task.base_sha + ":during") == b"during edit\n"
                assert b"+two" in patch
                if operator_failure:
                    try:
                        return verifier.verify_patch(task, path, patch, cancelled)
                    except ExecutionError as error:
                        rechecks.extend(error.checks)
                        raise
            else:
                assert (
                    git(path, "show", task.base_sha + ":main-during")
                    == b"main moved during editing\n"
                )
                assert b"+one" in patch
            return SimpleNamespace(
                patch=patch, checks=(CheckEvidence(("retest",), 0, "ok"),)
            )

    clock = [100]
    db = Store(tmp_path / "db", lambda: clock[0])
    api = API(None)
    cfg = {"checks": [["test"]], "base": "main", "mode": "canary"}
    if scenario == "resumed-repair-changed-checks":
        cfg["checks"] = [[sys.executable, "-c", "pass"]]
    if operator_failure:
        cfg.update(checks=[list(stock_check)], pull_checks={"21": [list(operator_check)]})
    reconcile(api, db, "a/b", {**cfg, "bot_login": "app[bot]"})
    if move_target:
        target["main"] = commit_file(base, "main-before", "main moved before editing\n")
    run = Controller(db, api, Executor(), cfg, "app[bot]").run
    if scenario in {"changed-checks", "changed-image", "changed-protection", "legacy-policy"}:
        from test_publish import ControllerStopped

        def stop_before_publish(*args):
            raise ControllerStopped()

        with monkeypatch.context() as stopped:
            stopped.setattr(controller.Publisher, "publish", stop_before_publish)
            with pytest.raises(ControllerStopped):
                run(db.claim())
        clock[0] += 3600
        job = db.claim()
        old_sha = job["data"]["prepared"]["sha"]
        if scenario == "legacy-policy":
            job["data"]["prepared"].pop("verification_policy", None)
        elif scenario == "changed-image":
            cfg["verification_image"] = "new-image"
        elif scenario == "changed-protection":
            cfg["protected_paths"] = ["value"]
        else:
            cfg["checks"].append(["false"])
        calls = []

        class Recheck:
            def verify_patch(self, task, path, patch, cancelled):
                calls.append(task.checks)
                assert b"+one" in patch
                if scenario == "changed-protection":
                    workspace = tmp_path / "protected-recheck"
                    workspace.mkdir()
                    return PlainExecutor(FixtureRunner(workspace), None).verify_patch(task, path, patch, cancelled)
                if ("false",) in task.checks:
                    raise ExecutionError("new check failed")
                return SimpleNamespace(patch=patch, checks=(CheckEvidence(("rechecked",), 0, ""),))

        Controller(db, api, Recheck(), cfg, "app[bot]").run(job)
        assert calls == [tuple(map(tuple, cfg["checks"]))]
        if scenario == "changed-protection":
            assert not api.pulls and api.branch is None
            retry = db.claim()
            assert retry and not retry["data"].get("prepared")
            assert not retry["data"].get("draft_checkpoints", {}).get("drafts")
            assert "protected path" in retry["data"]["last_error"]
        elif scenario == "changed-checks":
            assert not api.pulls and api.branch is None
        else:
            assert api.branch == old_sha and "rechecked" in api.pulls[0]["body"]
        return
    if scenario in {"edited-issue", "unassigned-issue"}:
        from github_harness_agent.store import LeaseLost
        with pytest.raises(LeaseLost):
            run(db.claim())
        assert not api.pulls and api.branch is None
        if scenario == "unassigned-issue":
            assert db.claim() is None
            return
        run(db.claim())
        assert len(api.pulls) == 1
        return
    run(db.claim())
    if scenario == "fallback":
        assert not api.pulls and api.branch is None
        retry = db.claim()
        retry["data"]["provider_retry_count"] = 1
        recorded = retry["data"]["model_attempt_failures"][0]
        assert recorded["candidate"]["model"] == "actual"
        assert recorded["reason"] == "empty patch"
        assert "candidate_rejected repo=a/b kind=issue job=3" in caplog.text
        assert "reason=empty_patch" in caplog.text
        Controller(db, api, Executor(), cfg, "app[bot]").run(retry)
        with db.tx() as conn:
            after = json.loads(conn.execute("SELECT data FROM tasks").fetchone()[0])
        assert "model_attempt_failures" not in after
        assert after["last_evidence"]["model_attempt_failures"] == [recorded]
    assert len(api.pulls) == 1 and not api.pulls[0]["draft"]
    first = api.branch
    if move_target:
        git(repo, "merge-base", "--is-ancestor", target["main"], first)
        target["release"] = commit_file(base, "before", "before edit\n")
        first = commit_file(first, "human", "human work\n", author="Human Maintainer")
        git(repo, "update-ref", "refs/heads/agent/issue-3", first)
        api.branch = first
        api.pulls[0]["head"]["sha"] = first
        api.pulls[0]["base"].update(ref="release", repo={"full_name": "a/b"})
        if scenario == "conflict":
            target["release"] = commit_file(
                target["release"], "value", "conflicting base edit\n"
            )
    item = Feedback(
        "review-revision",
        "thread",
        4,
        "Use two",
        "owner",
        "value",
        None,
        True,
        5,
        "@@ -5 +5 @@\n-zero\n+one",
        "RIGHT",
    )
    ambiguous = Feedback(
        "ambiguous-revision",
        "other-thread",
        5,
        "Fix this",
        "owner",
        "other",
        None,
        True,
        5,
        "@@ -5 +5 @@\n-before\n+after",
        "RIGHT",
    )
    second = Feedback(
        "second-revision",
        "second-thread",
        6,
        "Change the second example",
        "owner",
        "value",
        1,
    )
    def live_reviews(*args, seen, **kwargs):
        candidates = (item, ambiguous)
        if scenario == "green-unrelated":
            candidates = (replace(item, path="unrelated.py", outdated=False, line=1),)
        if scenario == "partial-review":
            candidates = (item, second, ambiguous)
        elif review_race or operator_failure or scenario in {"resumed-repair-changed-checks", "reclassified-pre-push"}:
            candidates = (item,)
        if review_changed:
            candidates = ()
            if scenario == "edited-prepared-review":
                candidates = (replace(item, key="edited-revision", body="Keep the original value."),)
            if scenario == "reclassified-pre-push":
                return ReviewBatch(api.branch, (second,), handled=(replace(item, disposition="context"),))
        return ReviewBatch(api.branch, tuple(candidate for candidate in candidates if candidate.key not in seen))

    monkeypatch.setattr(controller, "collect_reviews", live_reviews)
    replies = []
    lag = True

    def reply(*args, **kw):
        nonlocal lag
        if kw["commit"] and lag:
            lag = False
            raise controller.StaleHead("PR view still reports pre-push head")
        replies.append(kw)
        return len(replies)

    monkeypatch.setattr(controller, "reply_to_review", reply)
    clock[0] += 46
    if aggregate:
        job = db.claim()
        with pytest.raises(ReviewRoundExhausted):
            run(job)
        history = job["data"]["model_attempt_failures"]
        recorded = history[0]
        assert recorded["kind"] == "review_round_exhausted"
        assert recorded["reason"] == REVIEW_ROUND_EXHAUSTED
        assert recorded["last_route"] == last.route
        assert [route["route"] for route in recorded["trace"]] == [
            prior.route,
            last.route,
        ]
        assert "candidate" not in recorded
        if scenario == "aggregate-legacy":
            recorded = {
                "candidate": {
                    "route": last.route,
                    "configured_model": last.configured_model,
                },
                "reason": REVIEW_ROUND_EXHAUSTED,
                "trace": recorded["trace"],
            }
        history[:] = [
            {
                "candidate": {
                    "route": individual.route,
                    "configured_model": individual.configured_model,
                }
            },
            recorded,
        ]
        db.save(job, "queued", delay=30)
        assert db.claim() is None
        clock[0] += 30
        monkeypatch.setattr(
            controller,
            "collect_reviews",
            lambda *a, **kw: ReviewBatch(first, (item,)),
        )
    push_count = api.pushes
    if scenario == "resumed-repair-changed-checks":
        from test_publish import ControllerStopped

        def stop_before_repair_push(*args, **kwargs):
            raise ControllerStopped()

        with monkeypatch.context() as stopped:
            stopped.setattr(controller.Publisher, "advance", stop_before_repair_push)
            with pytest.raises(ControllerStopped):
                run(db.claim())

        clock[0] += 3600
        reopened = Store(tmp_path / "db", lambda: clock[0])
        repair = reopened.claim()
        assert repair["data"]["stage"] == "repair"
        assert repair["data"]["prepared"]["review_keys"] == [item.key]
        cfg["checks"].append([
            sys.executable, "-c",
            "from pathlib import Path\n"
            "Path('rechecked-value').write_text(Path('value').read_text())\n"
            "raise SystemExit(1)",
        ])
        verify_dir = tmp_path / "verify-resumed-review"
        verify_dir.mkdir()
        fixtures = FixtureRunner(verify_dir)
        verifier = PlainExecutor(fixtures, None)
        Controller(reopened, api, verifier, cfg, "app[bot]").run(repair)

        assert api.branch == first and api.pushes == push_count and not replies
        assert [file.read_text() for file in verify_dir.glob("*/rechecked-value")] == ["two\n"]
        retry = reopened.claim()
        assert retry["data"]["stage"] == "repair" and "prepared" not in retry["data"]
        assert retry["data"]["finding_progress"]["last_verification"] == "failed"
        assert item.key not in retry["data"]["seen"]
        assert retry["data"]["draft_checkpoints"]["reviews"] == [item.key]
        review_changed = True  # The maintainer withdraws this request before another attempt.
        Controller(reopened, api, verifier, cfg, "app[bot]").run(retry)
        with reopened.tx() as conn:
            pending = json.loads(conn.execute("SELECT data FROM tasks").fetchone()[0])
        assert pending["stage"] == "watch" and "draft_checkpoints" not in pending
        assert pending["retired_draft_checkpoints"]["reviews"] == [item.key]
        assert api.branch == first and api.pushes == push_count and not replies
        return
    run(db.claim())
    if scenario == "reclassified-pre-push":
        assert api.pushes == push_count + 1
        clock[0] += 16
        run(db.claim())
        assert replies[-1]["item"].key == item.key
        assert replies[-1]["commit"] == api.branch
        assert "Replaced `one` with `two` in `value`" in replies[-1]["behavior"]
        return
    if scenario == "green-unrelated":
        assert api.pushes == push_count and api.branch == first
        run(db.claim())
        assert len(replies) == 1 and replies[0]["commit"] is None
        assert replies[0]["question"]
        return
    if scenario in {"edited-prepared-review", "withdrawn-after-push"}:
        review_changed = True
        clock[0] += 6
        retry = db.claim()
        assert retry["data"]["stage"] == "repair" and "prepared" in retry["data"]
        run(retry)
    if review_race:
        with db.tx() as conn:
            state = json.loads(conn.execute("SELECT data FROM tasks").fetchone()[0])
        if scenario == "withdrawn-after-push":
            assert api.pushes == push_count + 1
            assert state["last_commit"] == api.branch
            assert state["review_outcomes"][item.key]["commit"] == api.branch
        else:
            assert api.pushes == push_count and api.branch == first
            assert state["stage"] == "watch" and "prepared" not in state
            assert item.key not in state["seen"] and not replies
        return
    if operator_failure:
        assert [(check.command, check.returncode) for check in rechecks] == [
            (stock_check, 0), (operator_check, 1),
        ]
        assert not replies and api.branch == first and api.pushes == push_count
        with db.tx() as conn:
            stored = conn.execute("SELECT data,state FROM tasks").fetchone()
        assert stored["state"] == "paused"
        assert json.loads(stored["data"])["pause_reason"] == "required verification failed after rebasing"
        assert json.loads(stored["data"])["finding_progress"]["last_verification"] == "failed"
        return
    if scenario == "conflict":
        assert not replies
        assert api.branch == first
        with db.tx() as conn:
            stored = conn.execute("SELECT data,state FROM tasks").fetchone()
        assert stored["state"] == "paused"
        assert "could not be rebased" in json.loads(stored["data"])["pause_reason"]
        return
    if scenario == "moving":
        assert api.branch == first
        clock[0] += 6
        retry = db.claim()
        assert retry["data"]["stage"] == "repair"
        assert retry["data"]["prepared"]["sync"]["target"]["sha"] != target["release"]
        run(retry)
    assert len(replies) == 1
    clock[0] += 16
    retry = db.claim()
    assert retry["data"]["stage"] == "reply"
    assert retry["data"]["finding_progress"]["last_verification"] == "passed"
    assert retry["data"]["review_outcomes"][item.key]["status"] == "addressed"
    assert retry["data"]["review_outcomes"][item.key]["commit"] == api.branch
    assert not retry["data"]["review_outcomes"][item.key].get("replied")
    run(retry)
    assert git(repo, "show", api.branch + ":value") == b"two\n"
    if move_target:
        git(repo, "merge-base", "--is-ancestor", target["release"], api.branch)
        assert git(repo, "show", api.branch + ":human") == b"human work\n"
        assert (
            git(repo, "log", "-1", "--format=%an", api.branch + "^").strip()
            == b"Human Maintainer"
        )
        assert replies[1]["checks"] == ["retest (exit 0)"]
        files = git(repo, "ls-tree", "--name-only", api.branch)
        assert b"last-minute" in files and b"main-during" not in files
    else:
        assert git(repo, "rev-parse", api.branch + "^").decode().strip() == first
    assert len(api.pulls) == 1 and replies[1]["commit"] == api.branch
    assert replies[0]["commit"] is None and replies[0]["item"] == ambiguous
    assert replies[0]["question"] and replies[0]["expected_head"] == first
    with db.tx() as conn:
        state = json.loads(conn.execute("SELECT data FROM tasks").fetchone()[0])
    if aggregate:
        assert state["last_evidence"]["model_attempt_failures"][-1] == recorded
    assert (
        state["seen"] == ["ambiguous-revision", "review-revision"]
        and state["stage"] == "watch"
    )
    if scenario == "partial-review":
        assert state["review_outcomes"][item.key]["status"] == "addressed"
        assert second.key not in state["seen"]
        assert state["review_outcomes"][item.key]["changes"]
        commit = api.branch
        clock[0] += 46
        run(db.claim())
        clock[0] += 1
        run(db.claim())
        assert api.branch == commit
        assert len(replies) == 3
        assert replies[-1]["item"].key == second.key
        assert replies[-1]["commit"] is None
        assert "second request" in replies[-1]["question"]
        with db.tx() as conn:
            state = json.loads(conn.execute("SELECT data FROM tasks").fetchone()[0])
        assert state["review_outcomes"][second.key]["status"] == "clarification"
        assert state["review_outcomes"][item.key]["commit"] == commit


@pytest.mark.parametrize("revoke", [False, True])
def test_adopted_job_repairs_only_the_existing_branch_without_issue_eligibility(
    tmp_path, monkeypatch, revoke
):
    repo = tmp_path / "repository"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "value").write_text("existing work\n")
    git(repo, "add", "value")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.com",
        "commit",
        "-qm",
        "base",
    )
    base = git(repo, "rev-parse", "HEAD").decode().strip()
    git(repo, "branch", "past/feature", base)
    request = pull(25, "past/feature", body="Existing work.")
    request["base"]["sha"] = request["head"]["sha"] = base

    class API:
        def paginate(self, path, *, params):
            assert path == "/repos/owner/repo/pulls"
            return [request]

        def rest(self, method, path):
            assert method == "GET"
            if path.endswith("/pulls/25"):
                return request
            if path.endswith("/git/ref/heads/release/2"):
                return {"object": {"sha": base}}
            assert path.endswith("/git/ref/heads/past/feature")
            return {"object": {"sha": request["head"]["sha"]}}

        def fetch(self, name, checkout, sha):
            git(checkout, "fetch", str(repo), sha)

        def push(
            self,
            name,
            checkout,
            branch,
            expected_head,
            commit,
            *,
            before_write,
            **kwargs,
        ):
            assert branch == "past/feature"
            before_write()
            git(repo, "fetch", str(checkout), commit)
            git(repo, "update-ref", "refs/heads/past/feature", commit, expected_head)
            request["head"]["sha"] = commit

    class Executor:
        def execute(self, task, path, *, cancelled):
            assert "implementation is already present" in task.instructions
            assert "Outstanding fix" in task.instructions
            assert task.checks == (("test",), ("verify-review",))
            assert (path / "value").read_text() == "existing work\n"
            (path / "value").write_text("reviewed work\n")
            if revoke:
                request["user"]["login"] = "unowned"
            return SimpleNamespace(
                patch=git(path, "diff"),
                checks=(CheckEvidence(("test",), 0, "ok"),),
                route_trace=(),
                usage={},
                refinement=None,
            )

    review = Feedback("review-key", "thread", 42, "Outstanding fix", "reviewer", "value", 1)
    monkeypatch.setattr(
        controller,
        "collect_reviews",
        lambda *args, **kwargs: ReviewBatch(base, (review,)),
    )
    replies = []
    monkeypatch.setattr(
        controller, "reply_to_review", lambda *args, **kw: replies.append(kw)
    )
    store = Store(tmp_path / "db", lambda: 100)
    api = API()
    config = {
        "base": "configured-but-unused",
        "checks": [["test"]],
        "mode": "canary",
        "pull_checks": {"25": [["verify-review"]], "26": [["unrelated-check"]]},
    }
    assert adopt_open_pulls(api, store, "owner/repo", config, "agent-user") == 1
    Controller(store, api, Executor(), config, "agent-user").run(store.claim())
    if revoke:
        assert not replies
        assert request["head"]["sha"] == base
        with store.tx() as db:
            assert db.execute("SELECT state FROM tasks").fetchone()[0] == "complete"
    else:
        assert replies[0]["pull"] == 25
        assert git(repo, "show", "past/feature:value") == b"reviewed work\n"
        assert b"Address review feedback on PR #25" in git(
            repo, "log", "-1", "past/feature"
        )


def test_adopted_issue_pull_stops_when_originating_issue_is_unassigned(tmp_path):
    from github_harness_agent.store import LeaseLost
    from test_intake import PullListing

    store = Store(tmp_path / "db")
    store.enqueue(
        "owner/repo",
        5,
        {
            "stage": "watch",
            "pull": 20,
            "title": "issue",
            "body": "",
            "branch": "agent/issue-5",
        },
    )
    request = pull(20, "agent/issue-5")

    class API(PullListing):
        def rest(self, method, path):
            if path.endswith("/pulls/20"):
                return request
            assert path.endswith("/issues/5")
            return {"number": 5, "state": "open", "assignees": [], "title": "issue"}

    api = API([request])
    adopt_open_pulls(api, store, "owner/repo", {}, "agent-user")
    job = store.claim()
    assert job["kind"] == "pull"
    with pytest.raises(LeaseLost):
        Controller(store, api, object(), {"checks": [["test"]]}, "agent-user").run(job)
    assert store.claim() is None

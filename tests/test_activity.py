import pytest

from github_harness_agent.activity import control, status
from github_harness_agent.store import LeaseLost, Store


def test_status_links_the_selected_finding_and_scopes_its_metrics(tmp_path):
    store = Store(tmp_path / "jobs.db")
    key = "comment:4715804048:digest"
    item = {"key": key, "path": "netatmo_client/catalog/__init__.py", "line": 496}
    data = {
        "stage": "repair", "pull": 19, "review_head": "abc", "feedback": [item],
        "active_review_key": key, "deferred_review_keys": ["review:4:digest"],
    }
    store.enqueue("org/weather", 4, data)
    job = store.claim()
    finding = next(status(store, "org/weather", 19))["active_finding"]
    assert finding["url"] == "https://github.com/org/weather/pull/19#discussion_r4715804048"
    assert (finding["path"], finding["line"], finding["pending_count"]) == (item["path"], 496, 1)
    assert finding["attempts"] is None

    job["data"]["finding_progress"] = {
        "key": key, "head": "abc", "attempts": 3, "model_turns": 10,
        "accepted_edits": 1, "rejected_edits": 2, "strategy": "focused_edit",
    }
    store.save(job)
    finding = next(status(store, "org/weather", 19))["active_finding"]
    assert (finding["attempts"], finding["model_turns"], finding["accepted_edits"],
            finding["rejected_edits"], finding["strategy"]) == (3, 10, 1, 2, "focused_edit")
    job["data"]["review_head"] = "new"
    store.save(job)
    assert next(status(store, "org/weather", 19))["active_finding"]["attempts"] is None


def test_lifetime_usage_accumulates_across_rejection_restart_adoption_and_review(tmp_path):
    repo = "org/project"
    store = Store(tmp_path / "jobs.db")
    original = dict(branch="agent/issue-4", stage="implement")
    store.enqueue(repo, 4, original)
    first = store.claim()
    store.observe_model(first, "late", "start", "probe", None, None)
    store.observe_model(first, "a", "success", "coding", "route", "model",
                        {"input_tokens": 80, "output_tokens": 20})
    store.save(first, "queued")
    store = Store(tmp_path / "jobs.db")
    retry = store.claim()
    retry["data"].update(pull=20, stage="watch")
    store.observe_model(retry, "b", "success", "coding", "route", "model",
                        {"input_tokens": 40, "output_tokens": 15})
    store.save(retry, "queued")
    store.adopt_pull(repo, 20, dict(branch=original["branch"], linked_issues=[4], author="agent",
                                    pull=20, stage="watch"), "agent/")
    repair = store.claim()
    with pytest.raises(LeaseLost):
        store.observe_model(first, "late", "success", "probe", "route", "model",
                            {"input_tokens": 4, "output_tokens": 3})
    for _ in range(2):
        store.observe_model(repair, "c", "end", "coding", None, None,
                            {"input_tokens": 30, "unmetered_attempts": 1})
    assert next(status(store, repo, 20))["token_usage"] == {
        "calls": 4, "input_tokens": 154, "output_tokens": 38, "incomplete_calls": 1
    }


def test_previous_provider_failure_only_blocks_a_waiting_retry(tmp_path):
    now = 100.0
    store = Store(tmp_path / "jobs.db", lambda: now)
    repo = "org/weather"
    message = "provider routes exhausted"
    store.enqueue(repo, 4, {"pull": 19, "last_error": message})
    job = store.claim()
    store.save(job, "queued", delay=60)
    assert next(status(store, repo, 19))["blocker"] == message
    control(store, repo, 19, "retry")
    assert next(status(store, repo, 19))["blocker"] is None
    job = store.claim()
    store.observe_model(job, "a", "success", "coding", "next-free-provider", "model")
    row = next(status(store, repo, 19))
    assert row["blocker"] is None
    assert row["last_error"] == message
    assert row["last_successful_call"]["provider"] == "next-free-provider"


def test_lease_fenced_model_activity_and_scoped_retry(tmp_path):
    now = [100.0]
    store = Store(tmp_path / "jobs.db", lambda: now[0])
    repo = "org/weather"
    store.enqueue(
        repo,
        4,
        {
            "pull": 20,
            "stage": "repair",
            "round": 3,
            "draft_checkpoints": {"drafts": {"base": {}}},
        },
    )
    store.enqueue(repo, 20, {"pull": 24, "stage": "watch"})
    job = store.claim(ttl=5)
    store.observe_model(job, "a", "attempt", "coding", "first", "m1")
    store.observe_model(job, "b", "attempt", "probe", "second", "m2")
    (row,) = status(store, repo, 20)
    assert [c["provider"] for c in row["active_calls"]] == ["first", "second"]
    with pytest.raises(ValueError, match="running"):
        control(store, repo, 20, "retry")
    store.observe_model(job, "a", "success", "coding", "first", "m1")
    now[0] += 6
    (row,) = status(store, repo, 20)
    assert row["last_successful_call"]["model"] == "m1" and not row["active_calls"]
    with pytest.raises(LeaseLost):
        store.observe_model(job, "b", "success", "probe", "second", "m2")
    job = store.claim()
    store.save(job, "queued", delay=500)
    control(store, repo, 20, "pause")
    (row,) = status(store, repo, 20)
    assert row["blocker"] == "operator paused this PR"
    control(store, repo, 20, "resume")
    control(store, repo, 20, "retry")
    (row,) = status(store, repo, 20)
    assert row["issue"] == 4 and row["drafts"] == ["base"] and row["next_retry_at"]
    with store.tx() as db:
        assert (
            db.execute(
                "select json_extract(data,'$.allowed_rounds') from tasks where issue=4"
            ).fetchone()[0]
            is None
        )
        assert (
            db.execute("select generation from tasks where issue=20").fetchone()[0] == 1
        )


def test_adopted_owner_wins_after_closed_issue_reopen(tmp_path):
    store = Store(tmp_path / "jobs.db")
    repo = "org/weather"
    store.enqueue(repo, 2, {"pull": 20, "stage": "watch", "branch": "old"})
    job = store.claim()
    store.save(job, "complete")
    store.adopt_pull(
        repo,
        20,
        {
            "pull": 20,
            "branch": "new",
            "linked_issues": [],
            "author": "agent",
            "stage": "watch",
            "round": 3,
        },
        "agent/",
    )
    control(store, repo, 20, "pause")
    (row,) = status(store, repo, 20)
    assert row["state"] == "paused" and row["kind"] == "pull"
    with store.tx() as db:
        db.execute(
            "update tasks set data=json_set(data,'$.pause_reason','review repair round limit reached') where kind='pull'"
        )
    control(store, repo, 20, "resume")
    with store.tx() as db:
        assert (
            db.execute(
                "select json_extract(data,'$.allowed_rounds') from tasks where kind='pull'"
            ).fetchone()[0]
            == 4
        )
        assert (
            db.execute("select state from tasks where kind='issue'").fetchone()[0]
            == "complete"
        )

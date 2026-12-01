import pytest

from github_harness_agent.intake import reconcile
from github_harness_agent.store import Store


REPO = "org/repo"
CFG = {"bot_login": "helper", "base": "main", "mention_users": ["Alice"]}


class GitHub:
    def __init__(self):
        self.issue = {
            "number": 8,
            "state": "open",
            "title": "Missing record",
            "body": "@helper fix loading",
            "assignees": [{"login": "helper"}],
        }

    def paginate(self, path, params=None):
        return [self.issue] if path.endswith("/issues") else []

    def rest(self, method, path):
        assert path.endswith("/git/ref/heads/main")
        return {"object": {"sha": "abc"}}


def deliver(store, api, source="issue"):
    issue = api.issue
    store.receive(
        "event",
        "issues" if source == "issue" else "issue_comment",
        {
            "repository": {"full_name": REPO},
            "issue": issue,
            "_agent_mention": {
                "kind": "issue",
                "source": source,
                "number": issue["number"],
                "body": issue["body"],
                "actor": "alice",
                "id": 19,
            },
        },
    )


@pytest.mark.parametrize("assignment_first", [False, True])
def test_issue_body_mention_owns_identical_assignment_in_both_delivery_orders(
    tmp_path, assignment_first
):
    store, api = Store(tmp_path / "db"), GitHub()
    if assignment_first:
        reconcile(api, store, REPO, CFG)
    deliver(store, api)
    reconcile(api, store, REPO, CFG)
    job = store.claim()
    assert job["kind"] == "mention"
    assert job["data"]["mention"]["body"] == api.issue["body"]
    store.save(job, "complete")
    reconcile(api, store, REPO, CFG)
    assert store.claim() is None
    api.issue["body"] = "Please fix a different loading failure"
    reconcile(api, store, REPO, CFG)
    next_job = store.claim()
    assert (next_job["kind"], next_job["data"]["body"]) == ("issue", api.issue["body"])


def test_changed_title_and_removed_allowlist_do_not_suppress_assignment(tmp_path):
    store, api = Store(tmp_path / "db"), GitHub()
    deliver(store, api)
    store.save(store.claim(), "complete")
    api.issue["title"] = "A second failing case"
    reconcile(api, store, REPO, CFG)
    assert store.claim()["kind"] == "issue"

    other = Store(tmp_path / "other")
    deliver(other, api)
    other.save(other.claim(), "complete")
    reconcile(api, other, REPO, dict(CFG, mention_users=[]))
    assert other.claim()["kind"] == "issue"


def test_same_text_in_comment_still_leaves_assignment_and_existing_pull_alone(tmp_path):
    store, api = Store(tmp_path / "db"), GitHub()
    reconcile(api, store, REPO, CFG)
    deliver(store, api, source="comment")
    first = store.claim()
    store.save(first, "complete")
    assert {first["kind"], store.claim()["kind"]} == {"issue", "mention"}

    other = Store(tmp_path / "other")
    other.enqueue(
        REPO,
        8,
        {
            "stage": "watch",
            "pull": 12,
            "title": api.issue["title"],
            "body": api.issue["body"],
        },
    )
    deliver(other, api)
    first = other.claim()
    assert first["kind"] == "issue" and first["data"]["pull"] == 12

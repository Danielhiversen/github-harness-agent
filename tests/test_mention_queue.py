import sqlite3

import pytest

from github_harness_agent.activity import control, status
from github_harness_agent.store import LeaseLost, Store


REPO = "acme/widgets"


def receive(store, delivery, number=42, kind="issue"):
    payload = {
        "repository": {"full_name": REPO},
        "_agent_mention": {"number": number, "kind": kind, "body": "please explain"},
    }
    return store.receive(delivery, "issue_comment", payload)


def test_mention_survives_ack_restart_and_redelivery(tmp_path):
    now = [0]
    store = Store(tmp_path / "db", lambda: now[0])
    assert receive(store, "event")
    store.ack("event")
    assert not receive(store, "event")
    first = store.claim(ttl=2)
    assert first is not None
    assert first["kind"] == "mention"
    assert first["data"] == {
        "stage": "mention",
        "delivery": "event",
        "mention": {"number": 42, "kind": "issue", "body": "please explain"},
    }
    assert not store.issue_scan_snapshot(REPO)
    now[0] = 3
    resumed = Store(store.path, lambda: now[0]).claim()
    assert resumed["issue"] == first["issue"] and resumed["token"] != first["token"]
    with pytest.raises(LeaseLost):
        store.save(first)
    store.save(resumed, "complete")
    assert not receive(store, "event")
    assert store.claim() is None


def test_distinct_mentions_serialize_only_on_the_same_subject(tmp_path):
    store = Store(tmp_path / "db", lambda: 100)
    for delivery, number in (("first", 1), ("second", 1), ("other", 2)):
        receive(store, delivery, number)
    first = store.claim()
    assert first is not None and first["data"]["delivery"] == "first"
    other = store.claim()
    assert other is not None and other["data"]["delivery"] == "other"
    assert store.claim() is None
    store.save(first, "complete")
    assert store.claim()["data"]["delivery"] == "second"


def test_failed_mention_insert_rolls_back_inbox(tmp_path):
    store = Store(tmp_path / "db")
    with store.tx() as db:
        db.execute("""CREATE TRIGGER reject BEFORE INSERT ON tasks
            BEGIN SELECT raise(ABORT,'test failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        receive(store, "event")
    assert not store.events()
    with store.tx() as db:
        db.execute("DROP TRIGGER reject")
    assert receive(store, "event")
    assert store.claim()["data"]["delivery"] == "event"


@pytest.mark.parametrize("mention_first", [True, False])
def test_mention_and_normal_assignment_share_the_pull_lease(tmp_path, mention_first):
    store = Store(tmp_path / "db", lambda: 100)

    def normal():
        store.enqueue(REPO, 12, {"stage": "watch", "pull": 42})

    def mention():
        receive(store, "event", kind="pull")

    before, after = (mention, normal) if mention_first else (normal, mention)
    before()
    active = store.claim()
    assert active is not None
    after()
    assert store.claim() is None
    store.save(active, "complete")
    remaining = store.claim()
    assert remaining is not None
    assert remaining["kind"] == ("issue" if mention_first else "mention")


def test_existing_pull_schema_migrates_without_losing_lease(tmp_path):
    path = tmp_path / "db"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE tasks(repo TEXT, issue INTEGER, state TEXT, generation INTEGER,
            token TEXT, expires REAL, due REAL, data TEXT, attempts INTEGER,
            kind TEXT NOT NULL DEFAULT 'issue' CHECK(kind IN ('issue','pull')),
            PRIMARY KEY(repo,kind,issue))""")
        db.execute("""INSERT INTO tasks VALUES(?,7,'running',3,'live',500,0,'{}',8,'pull')""", (REPO,))
    store = Store(path, lambda: 100)
    store.check({"token": "live"})
    receive(store, "event")
    job = store.claim()
    assert job is not None and job["kind"] == "mention"
    with store.tx() as db:
        row = db.execute("SELECT * FROM tasks WHERE kind='pull'").fetchone()
        assert tuple(row) == (REPO, 7, "running", 3, "live", 500, 0, "{}", 8, "pull")


@pytest.mark.parametrize("kind", ["issue", "pull"])
def test_status_and_controls_address_a_mention_by_delivery(tmp_path, kind):
    store = Store(tmp_path / "db")
    receive(store, "event", kind=kind)
    [row] = status(store, REPO)
    assert row["kind"] == "mention" and row["delivery"] == "event"
    assert row[kind] == 42
    assert row["pull" if kind == "issue" else "issue"] is None
    assert not list(status(store, REPO, issue=42))
    assert not list(status(store, REPO, pull=42))
    control(store, REPO, None, "pause", delivery="event")
    [paused] = status(store, REPO, delivery="event")
    assert paused["state"] == "paused" and "mention" in paused["blocker"]
    control(store, REPO, None, "resume", delivery="event")
    assert store.claim()["data"]["delivery"] == "event"

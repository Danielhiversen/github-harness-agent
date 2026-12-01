from dataclasses import asdict
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from github_harness_agent.reviews import Feedback, ReviewBatch


def test_authorized_thread_answer_binds_to_live_question_and_keeps_original_scope():
    from github_harness_agent.review_followup import bind_answers
    item = Feedback("original", "thread", 10, "Fix the parser.", "alice", "parse.py", 8)
    reply = Feedback("response", "thread", 10, "Use UTC.", "bob", "parse.py", 8,
                     source_id="comment:13", revision_at=5)
    questions = {item.key: {"source": asdict(item), "question": "Which timezone?",
                            "comment_id": 12, "head": "a", "posted_at": 4}}
    result = bind_answers(ReviewBatch("a", (item, reply)), questions)
    assert len(result.items) == 1
    answer = result.items[0]
    assert answer.key == "response" and answer.clarifies == "original"
    assert answer.body == "Fix the parser." and "Use UTC." in answer.review_context
    assert answer.path == "parse.py" and answer.test_update_head is None
    gone = bind_answers(ReviewBatch("a", (reply,)), questions)
    assert not any(x.clarifies for x in gone.items)
    assert [entry.disposition for entry in gone.handled] == ["withdrawn"]


def test_top_level_question_accepts_only_a_new_conversation_reply_with_reference():
    from github_harness_agent.review_followup import bind_answers, question_reference

    original = Feedback("review:4:request", "review:4", None, "Fix the parser.", "alice")
    token = question_reference(original.key)
    valid = Feedback("conversation:21:response", "conversation:21", None, token + ": Use UTC.", "bob",
                     source_id="21", published_at=100)
    early = Feedback("conversation:22:revision", "conversation:22", None, token + ": Use local time.", "bob",
                     source_id="22", published_at=90, revision_at=101)
    other = Feedback("review:23:revision", "review:23", None, token + ": Use local time.", "bob",
                     source_id="23", published_at=101)
    questions = {original.key: {"source": asdict(original), "question": "Which timezone?",
                                "comment_id": 20, "initiated_at": 100.5}}

    items = bind_answers(ReviewBatch("a", (original, early, valid, other)), questions).items
    assert [item.key for item in items if item.clarifies] == [valid.key]


def test_list_answer_preserves_question_reference_and_all_parts():
    from github_harness_agent.review_followup import bind_answers, question_reference
    from github_harness_agent.reviews import _review_batch

    original = Feedback("review:4:request", "review:4", None, "Fix the parser.", "alice")
    key = "conversation:21:response"
    response = Feedback(key, "conversation:21", None,
                        question_reference(original.key) + ":\n- Use UTC.\n- Keep partial results.",
                        "bob", source_id="21", source_key=key, published_at=100)
    questions = {original.key: {"source": asdict(original), "question": "Which timezone?", "comment_id": 20}}
    (answer,) = bind_answers(_review_batch("a", (original, response), None), questions).items
    assert answer.clarifies == original.key
    assert "Use UTC" in answer.clarification and "Keep partial results" in answer.clarification
    assert len(answer.related_keys) == 1


def test_multipart_inline_clarification_does_not_close_unrelated_siblings():
    from github_harness_agent.review_followup import bind_answers, question_reference
    from github_harness_agent.reviews import _review_batch

    key = "comment:10:request"
    original = Feedback(key, "thread", 10, "- Fix the timezone.\n- Preserve partial output.", "alice", source_key=key)
    first, second = _review_batch("a", (original,), None).items
    response_key = "comment:13:response"
    response = Feedback(
        response_key, "thread", 10,
        f"- {question_reference(first.key)}: Use UTC.\n  Use it for offsets as well.\n- Add a status message.",
        "bob", source_id="13", source_key=response_key,
    )
    questions = {first.key: {"source": asdict(first), "question": "Which timezone?", "comment_id": 12}}
    pending = bind_answers(_review_batch("a", (original, response), None), questions).items
    assert [item.key for item in pending] == [second.key, response_key + ":part:1", response_key + ":part:2"]
    _, answer, independent = pending
    assert answer.clarifies == first.key and not answer.related_keys
    assert "Use it for offsets" in answer.clarification
    assert independent.body == "Add a status message." and independent.clarifies is None


def test_question_reference_on_second_bullet_preserves_its_own_outcome():
    from github_harness_agent.review_followup import bind_answers, question_reference
    from github_harness_agent.reviews import _review_batch

    key = "comment:10:request"
    original = Feedback(key, "thread", 10, "- Fix the timezone.\n- Preserve partial output.", "alice", source_key=key)
    first, second = _review_batch("a", (original,), None).items
    response_key = "comment:13:response"
    response = Feedback(
        response_key, "thread", 10,
        f"{question_reference(first.key)}:\n- Use UTC.\n- {question_reference(second.key)}: Keep complete pages.",
        "bob", source_id="13", source_key=response_key,
    )
    questions = {item.key: {"source": asdict(item), "question": "Which behavior?", "comment_id": number}
                 for item, number in ((first, 11), (second, 12))}
    answer, other = bind_answers(_review_batch("a", (original, response), None), questions).items
    assert (answer.clarifies, other.clarifies) == (first.key, second.key)
    assert not answer.related_keys and not other.related_keys
    assert "Keep complete pages" not in answer.clarification


@pytest.mark.parametrize("source", ["older", "other-thread", "app"])
def test_explicit_token_does_not_bypass_thread_chronology_or_human_authority(source):
    from github_harness_agent.review_followup import bind_answers, question_reference

    original = Feedback("comment:10:request", "thread", 10, "Fix the parser.", "alice", "parse.py", 8)
    answer = Feedback(
        "comment:13:revision", "other" if source == "other-thread" else "thread", 10,
        question_reference(original.key) + ": Use UTC.", "reviewer", source_id="11" if source == "older" else "13",
        author_is_app=source == "app",
    )
    questions = {original.key: {"source": asdict(original), "question": "Which timezone?", "comment_id": 12}}
    result = bind_answers(ReviewBatch("a", (original, answer)), questions)
    assert all(item.clarifies is None for item in result.items)


def test_human_answer_to_app_review_preserves_original_permission_scope():
    from github_harness_agent.review_followup import bind_answers
    from github_harness_agent.test_updates import authorized_regression_request

    original = Feedback(
        "comment:10:request", "thread", 10,
        "Update production code and add a new regression test.\nVerify regression against: " + "a" * 40,
        "reviewer[bot]", "src/parser.py", 8, author_is_app=True,
    )
    answer = Feedback("comment:13:response", "thread", 10, "Use UTC.", "owner", source_id="13")
    questions = {original.key: {"source": asdict(original), "question": "Which timezone?", "comment_id": 12}}
    (bound,) = bind_answers(ReviewBatch("a", (original, answer)), questions).items
    assert bound.clarifies == original.key
    assert authorized_regression_request((asdict(bound),)) == (None, None)


def test_withdrawing_original_retires_open_question_and_blocked_answer():
    from github_harness_agent.controller import remember_review_batch
    from github_harness_agent.review_followup import bind_answers

    original = Feedback("original", "thread", 10, "Fix the parser.", "alice")
    data = {
        "seen": [original.key], "threads": [],
        "review_questions": {original.key: {"source": asdict(original), "question": "Which timezone?", "comment_id": 12}},
        "review_outcomes": {original.key: {"status": "clarification"},
                            "answer": {"status": "blocked", "original_review": original.key}},
    }
    remember_review_batch(data, bind_answers(ReviewBatch("a", ()), data["review_questions"]))

    assert not data["review_questions"]
    assert [entry["status"] for entry in data["review_outcomes"].values()] == ["withdrawn", "withdrawn"]


@pytest.mark.parametrize("answer_count", [1, 2, pytest.param(0, id="stale-anchor")])
def test_posted_review_clarification_restores_request_draft_and_route(tmp_path, answer_count):
    import json

    from github_harness_agent.checkpoint import DraftCheckpoint
    from github_harness_agent.controller import Controller, git
    from github_harness_agent.executor import CheckEvidence, NeedsClarification
    from github_harness_agent.store import Store
    from test_intake import pull
    from test_reviews import ReviewGitHub, comment, review, thread

    source = tmp_path / "repository"
    source.mkdir()
    git(source, "init", "-q")
    (source / "value").write_text("local timezone\n")
    git(source, "add", "value")
    git(source, "-c", "user.name=T", "-c", "user.email=t@example.test", "commit", "-qm", "base")
    head = git(source, "rev-parse", "HEAD").decode().strip()
    request = pull(20, "feature")
    request["base"]["sha"] = request["head"]["sha"] = head
    parent = review(7)
    root = dict(comment(10, body="Fix the parser timezone."), pullRequestReview=parent)
    original_body = root["body"]
    clock = [datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc).timestamp()]
    posts = []

    class API(ReviewGitHub):
        def fetch(self, repo, checkout, sha):
            git(checkout, "fetch", str(source), sha)

        def paginate(self, path, **kwargs):
            return iter(posts if "/pulls/" in path else ())

        def rest(self, method, path, **kwargs):
            if method == "POST":
                assert path == "/repos/owner/repo/pulls/20/comments/10/replies"
                reply = {"id": 12 + len(posts) * 2, "body": kwargs["json"]["body"],
                         "in_reply_to_id": 10, "user": {"login": "agent-user"}}
                posts.append(reply)
                return reply
            if path.endswith("/permission"):
                return {"permission": "maintain"}
            if path.endswith("/pulls/20"):
                return request
            return {"object": {"sha": head if path.endswith("/release/2") else self.head}}

        def push(self, repo, checkout, branch, expected_head, commit, *, before_write, **kwargs):
            assert self.head == expected_head
            before_write()
            git(source, "fetch", str(checkout), commit)
            request["head"]["sha"] = self.head = commit

    api = API()
    api.head = head
    api.reviews = [parent]
    api.pages = [[dict(thread("thread", [root]), path="value", line=1, isOutdated=False)], []]
    route = ("fixture-route", "fixture-model")
    model_attempts = []
    if not answer_count:
        api.pages[0][0].update(path="removed-value", line=None, isOutdated=True)

    class Executor:
        def execute(self, task, path, *, cancelled):
            attempt = len(model_attempts)
            model_attempts.append(task)
            assert original_body in task.instructions
            assert not task.use_codex
            if attempt:
                draft = task.checkpoints["plain/coding"]
                assert draft.last_editor == route
                assert b"+partial edit" in draft.patch
                assert "Use UTC" in task.instructions
            if not answer_count:
                assert "Use UTC at value:1" in task.instructions
            if attempt < answer_count:
                (path / "value").write_text("partial edit\n")
                task.save_checkpoint(DraftCheckpoint("plain/coding", task.base_sha, git(path, "diff"), last_editor=route))
                raise NeedsClarification("Which timezone?" if not attempt else "What about missing offsets?")
            (path / "value").write_text("UTC timezone\n")
            return SimpleNamespace(patch=git(path, "diff"), checks=(CheckEvidence(("test",), 0, "ok"),),
                                   route_trace=(), usage={}, refinement=None)

    database = tmp_path / "job.db"
    store = Store(database, lambda: clock[0])
    store.adopt_pull("owner/repo", 20, {
        "stage": "watch", "pull": 20, "branch": "feature", "author": "agent-user", "linked_issues": [],
        "title": "PR", "body": "", "base": "release/2", "base_sha": head, "seen": [], "threads": [],
        "round": 0, "adopted_at": "2026-01-01T00:00:00Z",
    }, "agent/")
    config = {"checks": [["test"]], "mode": "canary"}
    Controller(store, api, Executor(), config, "agent-user").run(store.claim())

    if not answer_count:
        assert len(posts) == 1 and "line or section" in posts[0]["body"]
        api.pages[0][0]["comments"]["nodes"].append(comment(
            13, parent=10, body="Use UTC at value:1", created=datetime.fromtimestamp(clock[0] + 1, timezone.utc).isoformat(),
        ))
        clock[0] += 60
        Controller(store, api, Executor(), config, "agent-user").run(store.claim())

    for index in range(answer_count):
        store = Store(database, lambda: clock[0])
        Controller(store, api, Executor(), config, "agent-user").run(store.claim())
        assert len(posts) == index + 1
        assert "Which timezone?" in posts[0]["body"]
        when = datetime.fromtimestamp(clock[0] + 1, timezone.utc).isoformat()
        api.pages[0][0]["comments"]["nodes"].append(comment(
            posts[-1]["id"] + 1, parent=10, created=when,
            body="Use UTC. @agent-user codex" if not index else "Use UTC when offsets are missing too.",
        ))
        clock[0] += 60
        Controller(store, api, Executor(), config, "agent-user").run(store.claim())

    with store.tx() as db:
        saved = json.loads(db.execute("SELECT data FROM tasks").fetchone()[0])
    original_key = next(key for key in saved["review_outcomes"] if key.startswith("comment:10:"))
    original_outcome = saved["review_outcomes"][original_key]
    assert original_outcome["status"] == "addressed"
    assert original_outcome["comment_id"] == posts[-1]["id"]
    assert not saved.get("review_questions")
    assert len(model_attempts) == answer_count + 1
    assert len(posts) == max(1, answer_count) + 1

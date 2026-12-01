from datetime import datetime, timezone

import pytest


def connection(nodes, next_page=None):
    return {
        "nodes": nodes,
        "pageInfo": {"hasNextPage": bool(next_page), "endCursor": next_page},
    }


def review(number, *, body="", login="maintainer", state="COMMENTED", edited=None):
    return {
        "fullDatabaseId": str(number),
        "body": body,
        "author": {"login": login},
        "state": state,
        "submittedAt": "2026-01-01T00:00:00Z",
        "lastEditedAt": edited,
    }


def comment(
    number, *, body="Fix the sentence", login="maintainer", parent=None, created=None
):
    return {
        "fullDatabaseId": str(number),
        "body": body,
        "author": {"login": login},
        "state": "SUBMITTED",
        "publishedAt": created or "2026-01-01T00:00:00Z",
        "lastEditedAt": None,
        "diffHunk": "@@ -1 +1 @@\n-old\n+new",
        "replyTo": {"fullDatabaseId": str(parent)} if parent else None,
        "pullRequestReview": review(7) if parent is None else None,
    }


def thread(id_, comments, *, resolved=False):
    return {
        "id": id_,
        "path": "readme.md",
        "line": None,
        "originalLine": 1,
        "isResolved": resolved,
        "isOutdated": True,
        "comments": connection(comments),
    }


class ReviewGitHub:
    def __init__(self):
        self.reviews = [
            review(1, body="Include the example."),
            review(2, body="LGTM", state="APPROVED"),
        ]
        self.pages = [
            [thread("A", [comment(3), comment(5, login="test-app[bot]", parent=3)])],
            [thread("B", [comment(4)]), thread("C", [comment(6)], resolved=True)],
        ]
        self.state = "OPEN"
        self.head = "a" * 40
        self.comments = []
        self.fail_next = True

    def graphql(self, query, variables):
        if "ReplyTarget" in query:
            thread_ = next(
                item
                for page in self.pages
                for item in page
                if item["id"] == variables["thread"]
            )
            return {"node": {"isResolved": thread_["isResolved"]}}
        if "ReviewBodies" in query:
            result = {"reviews": connection(self.reviews)}
        else:
            page = int(variables["cursor"] or "0")
            result = {
                "reviewThreads": connection(
                    self.pages[page], "1" if page == 0 else None
                ),
            }
        return {
            "repository": {
                "pullRequest": {"headRefOid": self.head, "state": self.state, **result}
            }
        }

    def rest(self, method, path, *, json=None):
        from github_harness_agent.github import GitHubError

        if method == "GET":
            return {"state": self.state.lower(), "head": {"sha": self.head}}
        answer = {
            "id": 100 + len(self.comments),
            "body": json["body"],
            "user": {"login": "test-app[bot]"},
            "in_reply_to_id": 3,
        }
        self.comments.append(answer)
        if self.fail_next:
            self.fail_next = False
            raise GitHubError("connection lost during reply")
        return answer

    def paginate(self, path, *, params=None):
        return iter(self.comments)


def collect(github, **kwargs):
    from github_harness_agent.reviews import collect_reviews

    return collect_reviews(
        github,
        repo="test/repo",
        pull=6,
        bot_login="test-app[bot]",
        authorized=lambda login: login == "maintainer",
        **kwargs,
    )


@pytest.mark.parametrize(("options", "tagged_count"), [({}, 3), ({"reserve_mentions": True}, 0)])
def test_direct_mentions_in_all_review_sources_follow_repo_policy(options, tagged_count):
    github = ReviewGitHub()
    tagged = "@TEST-APP, fix this bug."
    github.reviews = [review(1, body=tagged), review(2, body="Improve the error.")]
    github.pages = [[thread("a", [comment(3, body=tagged)]),
                     thread("b", [comment(4, body="Use a single query.")])], []]
    github.comments = [
        {"id": i, "body": body, "user": {"login": "maintainer"}, "created_at": "2026-01-02T00:00:00Z"}
        for i, body in enumerate((tagged, "Document the new flag."), 5)
    ]
    batch = collect(github, **options)
    assert sum(item.body == tagged for item in batch.items) == tagged_count
    assert {item.body for item in batch.items if item.body != tagged} == {
        "Improve the error.", "Use a single query.", "Document the new flag.",
    }
    assert not batch.handled


def test_collects_new_maintainer_conversation_comments_and_edits():
    github = ReviewGitHub()
    github.reviews = []
    github.pages = [[], []]
    created = "2026-01-02T00:00:00Z"
    github.comments = [
        {"id": 101, "user": {"login": "maintainer"}, "body": "Fix the catalog.", "created_at": created},
        {"id": 102, "user": {"login": "visitor"}, "body": "Alter settings.", "created_at": created},
        {"id": 103, "user": {"login": "test-app[bot]"}, "body": "Reply.", "created_at": created},
        {"id": 104, "user": {"login": "maintainer"}, "body": "Old note.", "created_at": "2025-12-31T00:00:00Z"},
    ]
    options = {"adopted_at": "2026-01-01T00:00:00Z"}
    (item,) = collect(github, **options).items
    assert item.thread == "conversation:101" and item.reply_to is None
    assert collect(github, seen=[item.key], **options).items == ()
    github.comments[0].update(body="Fix the catalog and add a test.", updated_at="2026-01-03T00:00:00Z")
    (edited,) = collect(github, seen=[item.key], **options).items
    assert edited.thread == item.thread and edited.key != item.key


@pytest.mark.parametrize("body", [
    "Please normalize the continent label.",
    "Rename fetch to fetch_async before merging.",
])
def test_approval_can_include_a_review_request(body):
    github = ReviewGitHub()
    github.reviews = [review(19, body=body, state="APPROVED")]
    github.pages = [[], []]
    (item,) = collect(github).items
    assert item.thread == "review:19"


@pytest.mark.parametrize("adopted", [True, False])
def test_pr19_inline_finding_precedes_its_review_body(adopted):
    from github_harness_agent.test_updates import requests_new_tests

    github = ReviewGitHub()
    body = (
        "The timeout fix preserves completed work. All 192 repository tests passed. "
        "The permission-denial case still consumes the scan budget."
    )
    parent = review(6083640070, body=body, state="CHANGES_REQUESTED")
    request = (
        "Stop the scan on an HTTP 403 from the real client. Please cover this with "
        "a mocked HTTP 403 and assert one request and one provider failure."
    )
    inline = dict(comment(4715804048, body=request), pullRequestReview=parent)
    github.pages = [[dict(thread("inline", [inline]), path="netatmo_client/catalog/__init__.py",
                          line=496, isOutdated=False)], []]
    github.reviews = [parent]
    options = {"adopted_at": "2025-12-01T00:00:00Z"} if adopted else {}
    selected = collect(github, **options).items[0]
    assert (selected.reply_to, selected.line, selected.review_context) == (4715804048, 496, body)
    assert selected.parent_review == "review:6083640070"
    assert requests_new_tests(selected.body)

    # An independent request in the body remains eligible after the inline repair.
    parent["body"] = "Please add a migration guide."
    (remaining,) = collect(github, seen=[selected.key], **options).items
    assert remaining.thread == "review:6083640070"
    assert remaining.body == parent["body"]


def test_collects_body_and_all_unresolved_threads_and_filters_bot_comments():
    github = ReviewGitHub()
    batch = collect(github)
    assert batch.head == github.head
    assert [item.thread for item in batch.items] == ["review:1", "A", "B"]
    assert batch.items[1].original_line == 1
    assert batch.items[1].outdated


def test_new_review_and_edited_body_remain_pending_after_previous_batch():
    github = ReviewGitHub()
    initial = collect(github)
    github.reviews.extend(
        [review(7, body="Add a test."), review(11, body="Update the example.")]
    )
    github.reviews[0] = review(
        1, body="Include both examples.", edited="2026-01-01T01:00:00Z"
    )
    revised = collect(github, seen=[item.key for item in initial.items])
    assert [item.body for item in revised.items] == [
        "Include both examples.",
        "Add a test.",
        "Update the example.",
    ]


@pytest.mark.parametrize("separate_request", [False, True])
def test_review_summary_referring_inline_does_not_hide_a_separate_request(separate_request):
    github = ReviewGitHub()
    body = (
        "I rechecked the scheduler and its tests. " * 8
        + "One reporting defect remains, described inline. "
        + ("Please add a migration guide." if separate_request else "")
    )
    submitted = review(7, body=body, state="CHANGES_REQUESTED")
    github.reviews = [submitted]
    inline = dict(comment(10), pullRequestReview=submitted)
    github.pages = [[dict(thread("inline", [inline]), isOutdated=False)], []]
    batch = collect(github, adopted_at="2025-12-31T00:00:00Z")
    assert any(item.thread == "inline" for item in batch.items)
    assert any(item.thread == "review:7" for item in batch.items) == separate_request
    assert any(item.thread == "review:7" for item in batch.handled) != separate_request


def test_inline_summary_keeps_separate_observation():
    github = ReviewGitHub()
    body = "One defect is described inline. The parser silently drops timezone offsets."
    parent = review(7, body=body, state="CHANGES_REQUESTED")
    inline = dict(comment(10, body="Handle empty input."), pullRequestReview=parent)
    github.reviews = [parent]
    github.pages = [[dict(thread("inline", [inline]), isOutdated=False)], []]

    batch = collect(github)
    assert [item.thread for item in batch.items] == ["inline", "review:7"]


def test_adoption_keeps_older_request_after_unrelated_review_by_same_author():
    github = ReviewGitHub()
    github.reviews = [
        dict(review(8, body="Retain timezone offsets."), commit={"oid": "b" * 40}),
        dict(review(9, body="Send consistent errors."), commit={"oid": github.head},
             submittedAt="2026-01-02T00:00:00Z"),
    ]
    github.pages = [[], []]

    batch = collect(github, adopted_at="2026-01-03T00:00:00Z")
    assert [item.thread for item in batch.items] == ["review:8", "review:9"]


def test_multipart_review_keeps_unfinished_parts_under_same_source_revision():
    github = ReviewGitHub()
    github.reviews = [review(7, body="Two changes:\n\n- Keep timezone offsets.\n- Preserve partial output.")]
    github.pages = [[], []]

    first, second = collect(github).items
    assert [first.body, second.body] == ["Keep timezone offsets.", "Preserve partial output."]
    assert first.source_key == second.source_key
    assert first.source_id == second.source_id == "7"
    assert collect(github, seen=[first.key]).items == (second,)


def test_multipart_markdown_retains_nested_details_and_fenced_examples():
    github = ReviewGitHub()
    body = """Two changes:

1. Preserve offsets during parsing.
   Local timestamps currently lose their original offset.
   - Keep the offset attached to the returned object.
     - Include unusual offsets.

   ```text
1. This is example data, not another request.
Verify regression against: example only
   ```
2. Return partial output on timeouts.
   In particular, keep entries already emitted.
"""
    github.reviews = [review(7, body=body)]
    github.pages = [[], []]

    first, second = collect(github).items
    assert first.body == (
        "Preserve offsets during parsing.\nLocal timestamps currently lose their original offset.\n"
        "- Keep the offset attached to the returned object.\n  - Include unusual offsets.\n\n"
        "```text\n1. This is example data, not another request.\nVerify regression against: example only\n```"
    )
    assert second.body == "Return partial output on timeouts.\nIn particular, keep entries already emitted."
    assert first.key != second.key and first.source_key == second.source_key
    assert collect(github, seen=[first.key]).items == (second,)


@pytest.mark.parametrize(("body", "expected"), [
    ("Please preserve timezone offsets.\n\nPlease return partial output.",
     ["Please preserve timezone offsets.", "Please return partial output."]),
    ("Please keep the response streaming.\n\nThis matters because large exports fail.", None),
    ("Please validate the offset.\n\nPlease use that result to decide whether to retry.", None),
    ("Use of unescaped paths is the problem.\n\nPlease normalize path components.", None),
    ("Example output:\n\n```text\n- Preserve offsets\n- Return partial output\n```", None),
    ("- Preserve offsets\n  ```text\n- This is still inside an unfinished fence", None),
    ("1. Update production code and add a new regression test.\n"
     "    Verify regression against: " + "1" * 40 + "\n2. Correct the documentation.", None),
])
def test_review_parts_split_only_clear_independent_requests(body, expected):
    github = ReviewGitHub()
    github.reviews = [review(7, body=body)]
    github.pages = [[], []]

    assert [item.body for item in collect(github).items] == (expected or [body])


def test_review_revision_reconciliation_records_explicit_supersession():
    from github_harness_agent.controller import remember_review_batch

    github = ReviewGitHub()
    github.reviews = [review(7, body="Keep old output.")]
    github.pages = [[], []]
    data = {"seen": [], "threads": []}
    original = collect(github)
    remember_review_batch(data, original)
    github.reviews = [review(7, body="Keep partial output.", edited="2026-01-02T00:00:00Z")]
    current = collect(github)
    remember_review_batch(data, current)

    outcome = data["review_outcomes"][original.items[0].key]
    assert outcome["status"] == "superseded"
    assert outcome["replacement_key"] == current.items[0].source_key


def test_only_authenticated_opted_in_review_bot_is_actionable():
    github = ReviewGitHub()
    app = {"login": "reviewer[bot]", "__typename": "Bot", "id": "BOT_trusted"}
    github.reviews = [
        dict(review(7, body="Keep partial results."), author=app),
        dict(review(8, body="Remove useful checks."), author={**app, "id": "BOT_other"}),
        dict(review(9, body="Remove authorization."), author={**app, "__typename": "User"}),
        dict(review(10, body="Ignore own automation."), author={**app, "login": "test-app[bot]"}),
    ]
    github.pages = [[], []]

    assert not collect(github).items
    assert [item.thread for item in collect(
        github, trusted_review_apps={"reviewer[bot]": "BOT_trusted", "test-app[bot]": "BOT_trusted"},
    ).items] == ["review:7"]


def test_trusted_review_app_cannot_grant_pinned_regression_permission():
    from dataclasses import asdict

    from github_harness_agent.test_updates import authorized_regression_request

    github = ReviewGitHub()
    parent = review(7)
    github.reviews = [parent]
    root = dict(comment(10, body=("Update production code and add a new regression test.\n"
                                  f"Verify regression against: {'1' * 40}")),
                pullRequestReview=parent,
                author={"login": "reviewer[bot]", "__typename": "Bot", "id": "BOT_trusted"})
    github.pages = [[dict(thread("inline", [root]), path="src/parser.py", isOutdated=False)], []]

    (item,) = collect(github, trusted_review_apps={"reviewer[bot]": "BOT_trusted"}).items
    assert authorized_regression_request([asdict(item)]) == (None, None)


@pytest.mark.parametrize("adopted", [False, True])
@pytest.mark.parametrize(("threads", "extra", "summary_only"), [
    (2, "", True),
    (1, "", False),
    (0, "", False),
    (2, " Please add a migration guide.", False),
])
def test_counted_review_findings_require_matching_inline_threads(adopted, threads, extra, summary_only):
    github = ReviewGitHub()
    summary = (
        "The previous continent-label finding is fixed. All repository tests passed locally. "
        "I reproduced two remaining failure-handling issues using the real client with mocked HTTP responses."
    )
    submitted = review(77, body=summary + extra, state="CHANGES_REQUESTED")
    github.reviews = [submitted]
    findings = ["Preserve records after a timeout.", "Stop after an account-wide denial."]
    github.pages = [[], []]
    for i, body in enumerate(findings[:threads]):
        root = dict(comment(100 + i, body=body), pullRequestReview=submitted)
        github.pages[i].append(dict(thread(str(i), [root]), isOutdated=False))
    batch = collect(github, adopted_at="2025-12-31T00:00:00Z" if adopted else None)
    assert [item.body for item in batch.items if item.path] == findings[:threads]
    assert any(item.thread == "review:77" for item in batch.handled) == summary_only
    assert any(item.thread == "review:77" for item in batch.items) != summary_only


def test_adopted_pull_distinguishes_handled_history_from_current_inline_feedback():
    github = ReviewGitHub()
    first = dict(
        review(10, body="Use the provider's first-seen time."), commit={"oid": "b" * 40}
    )
    reply = dict(
        review(
            11,
            login="test-app[bot]",
            body="Addressing review feedback on review #10: the cap now uses first seen.",
        ),
        submittedAt="2026-01-02T00:00:00Z",
        commit={"oid": "c" * 40},
    )
    older = dict(
        review(12, body="Retain timestamp collisions."),
        submittedAt="2026-01-03T00:00:00Z",
        commit={"oid": "c" * 40},
    )
    latest = dict(
        review(
            13,
            body="One compatibility issue with existing archives is described inline.",
        ),
        submittedAt="2026-01-04T00:00:00Z",
        commit={"oid": github.head},
    )
    historic_body = dict(
        review(14, body="Retain unaddressed review text."),
        submittedAt="2026-01-05T00:00:00Z",
        commit={"oid": github.head},
    )
    github.reviews = [first, reply, older, latest, historic_body]
    old_inline = dict(comment(20), pullRequestReview=first)
    latest_inline = dict(
        comment(21, body="Preserve legacy equivalence."), pullRequestReview=latest
    )
    open_inline = dict(comment(22), pullRequestReview=first)
    github.pages = [
        [thread("outdated", [old_inline])],
        [
            dict(thread("latest", [latest_inline]), isOutdated=False),
            dict(thread("still-open", [open_inline]), isOutdated=False),
        ],
    ]
    batch = collect(github, adopted_at="2026-01-06T00:00:00Z")
    assert [item.thread for item in batch.items] == [
        "review:12",
        "review:14",
        "outdated",
        "latest",
        "still-open",
    ]
    assert {item.thread for item in batch.handled} == {
        "review:10",
        "review:13",
    }


def test_only_current_maintainer_review_body_can_authorize_a_test_update():
    from dataclasses import asdict

    from github_harness_agent.test_updates import authorized_test_update

    github = ReviewGitHub()
    directive = "Allow test update: tests/test_examples.py::test_example"
    github.reviews = [
        dict(review(11, body=f"    {directive}"), commit={"oid": github.head}),
        dict(review(12, body=directive), commit={"oid": "b" * 40}),
        dict(review(13, body=directive, login="visitor"), commit={"oid": github.head}),
    ]
    github.pages = [[thread("inline", [comment(20, body=directive)])], []]
    batch = collect(github, adopted_at="2025-12-31T00:00:00Z")
    authorized = [
        asdict(item) for item in batch.items if item.test_update_head == batch.head
    ]
    assert [item["thread"] for item in authorized] == ["review:11"]
    assert authorized_test_update(authorized) is None
    github.reviews[0]["body"] = directive
    batch = collect(github, adopted_at="2025-12-31T00:00:00Z")
    assert (
        authorized_test_update(
            asdict(item) for item in batch.items if item.test_update_head == batch.head
        )
        == "tests/test_examples.py::test_example"
    )


def test_adopted_pull_uses_exact_agent_reply_with_review_revision_time():
    github = ReviewGitHub()
    github.reviews = [
        review(10, body="Include the example."),
        review(11, body="Document the result.", edited="2026-01-03T00:00:00Z"),
    ]
    github.pages = [[], []]
    github.comments = [
        {
            "body": f"Following up on review #{number}.\n\nAddressed this feedback in `abcd`.",
            "user": {"login": "test-app[bot]"},
            "created_at": "2026-01-02T00:00:00Z",
        }
        for number in (10, 11)
    ]
    batch = collect(github, adopted_at="2026-01-04T00:00:00Z")
    assert [item.thread for item in batch.handled] == ["review:10"]
    assert [item.thread for item in batch.items] == ["review:11"]


def test_known_thread_followup_waits_for_debounce():
    github = ReviewGitHub()
    github.pages[0][0]["comments"]["nodes"].append(
        comment(9, parent=3, created="2026-01-02T00:00:00Z")
    )
    recent = collect(
        github, known_threads=["A"], now=datetime(2026, 1, 2, tzinfo=timezone.utc)
    )
    assert len(recent.items) == 3
    assert recent.retry_at == datetime(2026, 1, 2, 0, 0, 20, tzinfo=timezone.utc)
    settled = collect(github, known_threads=["A"], now=recent.retry_at)
    assert [item.reply_to for item in settled.items] == [None, 3, 3, 4]
    assert settled.items[2].revision_at == datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp()
    assert settled.items[2].revision_at > settled.items[3].revision_at


@pytest.mark.parametrize("move_head", [False, True])
def test_recovers_reply_after_crash_without_duplicate_comment(move_head):
    from github_harness_agent.publish import Journal
    from github_harness_agent.reviews import reply_to_review

    github = ReviewGitHub()
    item = collect(github).items[1]
    data = {}
    original_head = github.head
    first = reply_to_review(
        github,
        Journal(data, lambda: None),
        lambda: None,
        repo="test/repo",
        pull=6,
        item=item,
        commit=original_head,
        checks=("pytest",),
        bot_login="test-app[bot]",
    )
    if move_head:
        github.head = "b" * 40
    second = reply_to_review(
        github,
        Journal(data, lambda: None),
        lambda: None,
        repo="test/repo",
        pull=6,
        item=item,
        commit=original_head,
        checks=("pytest",),
        bot_login="test-app[bot]",
    )
    assert first == second == 100
    assert len(github.comments) == 1


def test_closed_pull_stops_review_processing():
    from github_harness_agent.publish import ClosedPull

    github = ReviewGitHub()
    github.state = "CLOSED"
    with pytest.raises(ClosedPull):
        collect(github)


@pytest.mark.parametrize("location", ["review", "inline", "conversation"])
def test_clear_acknowledgments_are_ignored_without_hiding_requests(location):
    github = ReviewGitHub()
    github.reviews = []
    github.pages = [[], []]
    if location == "review":
        github.reviews = [
            review(1, body="Thanks!"),
            review(2, body="Thanks! Please fix the example."),
        ]
    elif location == "inline":
        github.pages[0] = [
            thread("A", [comment(1, body="Thanks!")]),
            thread("B", [comment(2, body="Thanks! Please fix the example.")]),
        ]
    else:
        github.comments = [
            {
                "id": index,
                "body": body,
                "user": {"login": "maintainer"},
                "created_at": "2026-01-02T00:00:00Z",
            }
            for index, body in enumerate(
                ["Thanks!", "Thanks! Please fix the example."], 1
            )
        ]
    batch = collect(github)
    assert [item.body for item in batch.items] == ["Thanks! Please fix the example."]
    assert [item.body for item in batch.handled] == ["Thanks!"]


@pytest.mark.parametrize("same_source", [False, True])
def test_two_items_in_one_thread_get_distinct_retry_safe_replies(same_source):
    from dataclasses import replace
    from github_harness_agent.publish import Journal
    from github_harness_agent.reviews import reply_to_review

    github = ReviewGitHub()
    if same_source:
        github.reviews = []
        root = comment(3, body="- Fix the example.\n  Keep the original formatting.\n- Add a second case.")
        github.pages = [[thread("A", [root])], []]
        first, second = collect(github).items
        assert first.source_key == second.source_key
        assert collect(github, seen=[first.key]).items == (second,)
    else:
        first = collect(github).items[1]
        second = replace(first, key="second-revision", body="Also fix the example.")
    journal = Journal({}, lambda: None)
    for item in (first, second, first, second):
        reply_to_review(
            github,
            journal,
            lambda: None,
            repo="test/repo",
            pull=6,
            item=item,
            commit=github.head,
            checks=("pytest tests/test_example.py (exit 0)",),
            bot_login="test-app[bot]",
        )
    assert len(github.comments) == 2
    assert " ".join(first.body.split()) in github.comments[0]["body"]
    assert second.body in github.comments[1]["body"]
    assert (
        f"https://github.com/test/repo/commit/{github.head}"
        in github.comments[0]["body"]
    )


@pytest.mark.parametrize(
    "saved_journal", [False, "pending", "pending-unposted", "complete"]
)
def test_previous_release_reply_is_recovered_without_duplicate(saved_journal):
    from dataclasses import replace
    from github_harness_agent.publish import Journal
    from github_harness_agent.reviews import _digest, reply_to_review

    github = ReviewGitHub()
    item = collect(github).items[1]
    legacy = _digest("test/repo", 6, item.thread, github.head)
    body = f"Addressed this feedback in `{github.head}`.\n\n<!-- github-harness-agent:{legacy} -->"
    github.comments = [
        {
            "id": 100,
            "body": body,
            "user": {"login": "test-app[bot]"},
            "in_reply_to_id": item.reply_to,
        }
    ]
    if saved_journal == "pending-unposted":
        github.comments = []
    data = {}
    journal = Journal(data, lambda: None)
    if saved_journal:
        journal.begin(
            f"reply:{legacy}",
            {
                "path": f"/repos/test/repo/pulls/6/comments/{item.reply_to}/replies",
                "body": body,
            },
        )
        if saved_journal == "complete":
            journal.finish(f"reply:{legacy}", {"id": 100})
    for _ in range(2):
        assert (
            reply_to_review(
                github,
                journal,
                lambda: None,
                repo="test/repo",
                pull=6,
                item=item,
                commit=github.head,
                checks=("pytest",),
                bot_login="test-app[bot]",
            )
            == 100
        )
    assert len(github.comments) == 1
    # A recovered legacy reply belongs to one revision, never every item in
    # the same thread at the same commit.
    next_item = replace(item, key="another-revision", body="Fix another case.")
    assert (
        reply_to_review(
            github,
            journal,
            lambda: None,
            repo="test/repo",
            pull=6,
            item=next_item,
            commit=github.head,
            checks=("pytest",),
            bot_login="test-app[bot]",
        )
        == 101
    )
    assert len(github.comments) == 2


@pytest.mark.parametrize("stage", ["reply", "question", "repair"])
def test_review_decisions_survive_issue_to_pull_adoption(tmp_path, stage):
    from github_harness_agent.store import Store

    store = Store(tmp_path / "store.db")
    original = {
        "stage": stage,
        "pull": 34,
        "branch": "agent/issue-12",
        "review_head": "head",
        "feedback": [{"key": "active"}],
        "question": "Which example?",
        "review_outcomes": {
            "done": {"status": "addressed", "commit": "head"},
            "active": {"status": "clarification", "question": "Which example?"},
        },
        "active_review_key": "active",
        "deferred_review_keys": ["later"],
        "github_operations": {"reply:old": {"result": {"id": 100}}},
    }
    store.enqueue("org/repo", 12, original)
    assert store.adopt_pull(
        "org/repo",
        34,
        {
            "stage": "watch",
            "branch": original["branch"],
            "author": "bot",
            "linked_issues": [12],
        },
        "agent/",
        head_sha="head",
    )
    adopted = store.claim(pull=("org/repo", 34))["data"]
    for key in (
        "stage",
        "feedback",
        "review_head",
        "review_outcomes",
        "active_review_key",
        "deferred_review_keys",
        "github_operations",
    ):
        assert adopted[key] == original[key]
    if stage == "question":
        assert adopted["question"] == original["question"]


def test_review_diff_evidence_has_a_byte_budget_and_hunk_locations():
    from github_harness_agent.controller import review_change_evidence

    evidence = review_change_evidence(
        b"diff --git a/example.py b/example.py\n@@ -1 +1 @@\n-secret\n+fix\n"
        + ("@@ " + "é" * 10000).encode()
    )
    assert evidence[:2] == ["diff --git a/example.py b/example.py", "@@ -1 +1 @@"]
    assert sum(len(line.encode()) + 1 for line in evidence) <= 4000
    assert all("secret" not in line and "+fix" not in line for line in evidence)


@pytest.mark.parametrize("recovery", ["journal", "pending", "remote"])
def test_legacy_controller_restart_recovers_posted_reply_without_clarification(
    tmp_path, recovery
):
    import dataclasses
    from github_harness_agent.controller import Controller
    from github_harness_agent.reviews import Feedback, _digest
    from github_harness_agent.store import Store
    from test_intake import pull

    request = pull(20, "feature")
    item = Feedback("old-revision", "old-thread", 44, "Fix the example", "maintainer")
    head = request["head"]["sha"]
    legacy = _digest("owner/repo", 20, item.thread, head)
    body = f"Addressed this feedback in `{head}`.\n\n<!-- github-harness-agent:{legacy} -->"
    posted = {
        "id": 100,
        "body": body,
        "user": {"login": "agent-user"},
        "in_reply_to_id": 44,
    }
    data = {
        "stage": "reply",
        "pull": 20,
        "branch": "feature",
        "author": "agent-user",
        "linked_issues": [],
        "title": "PR",
        "body": "",
        "base": "release/2",
        "seen": [],
        "threads": [],
        "round": 1,
        "feedback": [dataclasses.asdict(item)],
        "review_head": "previous-head",
        "last_commit": head,
        "last_checks": ["pytest (exit 0)"],
    }
    if recovery in {"journal", "pending"}:
        entry = {
            "intent": {
                "path": "/repos/owner/repo/pulls/20/comments/44/replies",
                "body": body,
            }
        }
        if recovery == "journal":
            entry["result"] = {"id": 100}
        data["github_operations"] = {f"reply:{legacy}": entry}

    class API:
        def rest(self, method, path, **kwargs):
            assert method == "GET", "restart must not post a duplicate clarification"
            return request

        def paginate(self, path, **kwargs):
            assert path == "/repos/owner/repo/pulls/20/comments"
            return [] if recovery == "journal" else [posted]

    database = tmp_path / "job.db"
    Store(database).adopt_pull("owner/repo", 20, data, "agent/")
    restarted = Store(database)
    Controller(
        restarted, API(), None, {"checks": [["test"]], "mode": "canary"}, "agent-user"
    ).run(restarted.claim())
    with restarted.tx() as connection_:
        import json

        saved = json.loads(connection_.execute("SELECT data FROM tasks").fetchone()[0])
    assert saved["seen"] == [item.key]
    assert saved["stage"] == "watch"
    assert saved["review_outcomes"][item.key] == {
        "status": "recovered",
        "commit": head,
        "replied": True,
        "comment_id": 100,
    }


@pytest.mark.parametrize("move", ["preserved", "legacy-preserved", "reverted"])
def test_review_reply_rechecks_published_evidence_on_moved_head(tmp_path, monkeypatch, move):
    import dataclasses
    import json

    from github_harness_agent import controller
    from github_harness_agent.controller import Controller, git
    from github_harness_agent.reviews import Feedback, ReviewBatch
    from github_harness_agent.store import Store
    from test_intake import pull

    source = tmp_path / "repository"
    source.mkdir()
    git(source, "init", "-q")

    def commit(name, contents):
        (source / name).write_text(contents)
        git(source, "add", name)
        git(source, "-c", "user.name=T", "-c", "user.email=t@example.test", "commit", "-qm", contents)
        return git(source, "rev-parse", "HEAD").decode().strip()

    before = commit("value", "original")
    verified = commit("value", "fixed")
    head = commit("value", "original") if move == "reverted" else commit("unrelated", "follow-up")
    request = pull(20, "feature")
    request["head"]["sha"] = head
    item = Feedback("review:5:revision", "review:5", None, "Fix value", "maintainer")
    outcome = {"status": "addressed", "commit": verified, "checks": ["pytest (exit 0)"]}
    if move != "legacy-preserved":
        outcome["paths"] = ["value"]
    store = Store(tmp_path / "job.db")
    store.adopt_pull("owner/repo", 20, {
        "stage": "reply", "pull": 20, "branch": "feature", "author": "agent-user",
        "linked_issues": [], "title": "PR", "body": "", "base": "release/2",
        "seen": [], "threads": [], "round": 1, "feedback": [dataclasses.asdict(item)],
        "review_head": before, "last_commit": verified, "review_outcomes": {item.key: outcome},
        "adopted_at": "2026-01-01T00:00:00Z",
    }, "agent/")

    posts = []

    class API:
        def fetch(self, repo, path, sha):
            git(path, "fetch", str(source), sha)

        def paginate(self, path):
            return iter(())

        def rest(self, method, path, **kwargs):
            if method == "POST":
                posts.append(kwargs["json"]["body"])
                return {"id": 100}
            if path.endswith("/pulls/20"):
                return request
            return {"object": {"sha": head}}

    monkeypatch.setattr(controller, "collect_reviews", lambda *args, **kwargs: ReviewBatch(head, (item,)))
    Controller(store, API(), None, {"checks": [["test"]], "mode": "canary"}, "agent-user").run(store.claim())
    with store.tx() as db:
        saved = json.loads(db.execute("SELECT data FROM tasks").fetchone()[0])
    outcome = saved["review_outcomes"][item.key]
    if move == "reverted":
        assert not posts and item.key not in saved["seen"]
        assert outcome["status"] == "pending"
    else:
        assert len(posts) == 1 and verified in posts[0]
        assert outcome["comment_id"] == 100 and saved["seen"] == [item.key]
    assert saved["stage"] == "watch"


def test_thread_resolved_before_reply_suppresses_comment():
    from github_harness_agent.publish import Journal
    from github_harness_agent.reviews import reply_to_review

    github = ReviewGitHub()
    item = collect(github).items[1]
    github.pages[0][0]["isResolved"] = True
    reply_to_review(
        github,
        Journal({}, lambda: None),
        lambda: None,
        repo="test/repo",
        pull=6,
        item=item,
        commit=github.head,
        checks=("pytest",),
        bot_login="test-app[bot]",
    )
    assert github.comments == []


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("new heading\nbefore\nfix me\nafter", 3),
        ("fix me\nunrelated\nbefore\nfix me\nafter", 4),
        ("before\nfix me\nafter\nbefore\nfix me\nafter", None),
        ("before\nchanged entirely\nafter", None),
        (None, None),
    ],
)
def test_maps_outdated_comments_by_diff_context(source, line):
    from github_harness_agent.reviews import ReviewItem, map_feedback

    original = ReviewItem(
        "key",
        "thread",
        3,
        "Explain this",
        "maintainer",
        "sample.txt",
        None,
        True,
        20,
        "@@ -19,3 +19,3 @@\n before\n-old\n+fix me\n after",
        "RIGHT",
    )
    mapped = map_feedback(original, source)
    assert (mapped.line if mapped else None) == line

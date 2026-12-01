from github_harness_agent.mention_context import build_mention_context


class GitHub:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def rest(self, method, path, *, params=None):
        assert method == "GET"
        path = path.removeprefix("/repos/org/repo/")
        self.calls.append((path, params))
        rows = self.pages[path]
        if params is None:
            return rows
        offset = (params.get("page", 1) - 1) * params["per_page"]
        return rows[offset : offset + params["per_page"]]


def mention(kind, source, **kwargs):
    return dict(
        kind=kind,
        source=source,
        number=9,
        actor="maintainer",
        body="@helper why does this fail?",
        id=101,
        **kwargs,
    )


def test_issue_mention_includes_latest_discussion_and_keeps_the_trigger_separate():
    rows = [
        {"id": n, "user": {"login": "one"}, "body": f"comment {n}"}
        for n in range(1, 101)
    ]
    event = mention("issue", "comment")
    rows.append({"id": 101, "body": event["body"], "user": {"login": "maintainer"}})
    api = GitHub({"issues/9/comments": rows})
    subject = {
        "title": "Race in autosave",
        "body": "Autosave was enabled.",
        "comments": len(rows),
    }
    context = build_mention_context(api, "org/repo", event, subject)
    prompt = context.instructions
    assert prompt.index(event["body"]) < prompt.index("Race in autosave")
    assert prompt.count(event["body"]) == 1
    assert "Autosave was enabled." in prompt
    assert "comment 100" in prompt
    assert "background" in prompt.lower()
    assert len(api.calls) <= 2
    assert "comment 1" in context.read("issue-comments", 1)["content"]


def test_codex_request_uses_cleaned_text_without_repeating_the_issue_body():
    event = mention("issue", "issue")
    request = "Trace the autosave failure."
    event["body"] = f"@helper --codex {request}"
    subject = {"title": "Autosave", "body": event["body"], "comments": 0}
    context = build_mention_context(
        GitHub({"issues/9/comments": []}), "org/repo", event, subject, request_text=request,
    )
    assert context.instructions.count(request) == 1
    assert "--codex" not in context.instructions
    assert event["body"] == subject["body"]


def test_inline_mention_includes_selected_hunk_reviews_and_changed_files():
    api = GitHub(
        {
            "issues/9/comments": [{"body": "Prior discussion"}],
            "pulls/9/reviews": [
                {"body": "Overall review", "state": "CHANGES_REQUESTED"}
            ],
            "pulls/9/comments": [
                {"id": 77, "body": "Inline root", "path": "lib.py", "line": 12}
            ],
            "pulls/9/files": [
                {"filename": "lib.py", "status": "modified", "patch": "+new branch"}
            ],
        }
    )
    event = mention(
        "pull",
        "inline",
        path="lib.py",
        line=12,
        diff_hunk="@@ -11 +11 @@\n+active()",
        in_reply_to_id=77,
    )
    subject = {
        "title": "Improve saves",
        "body": "Earlier PR summary",
        "base": {"ref": "main"},
        "head": {"ref": "update"},
        "comments": 1,
    }
    prompt = build_mention_context(api, "org/repo", event, subject).instructions
    for text in (
        "Improve saves",
        "Earlier PR summary",
        "main",
        "update",
        "lib.py:12",
        "+active()",
        "Prior discussion",
        "Overall review",
        "Inline root",
        "+new branch",
    ):
        assert text in prompt


def test_review_submission_includes_inline_comments_from_that_review():
    api = GitHub(
        {
            "issues/9/comments": [],
            "pulls/9/reviews": [],
            "pulls/9/files": [],
            "pulls/9/reviews/101/comments": [
                {"body": "The invariant is missing", "path": "worker.py", "line": 23}
            ],
        }
    )
    prompt = build_mention_context(
        api,
        "org/repo",
        mention("pull", "review"),
        {"title": "Change startup", "body": ""},
    ).instructions
    assert "The invariant is missing" in prompt
    assert "worker.py:23" in prompt


def test_inline_reply_to_an_old_comment_reads_its_parent():
    api = GitHub(
        {
            "issues/9/comments": [],
            "pulls/9/reviews": [],
            "pulls/9/files": [],
            "pulls/9/comments": [
                {"id": n, "body": "Other inline comment"} for n in range(110, 120)
            ],
            "pulls/comments/77": {"body": "What happens when the retry expires?"},
        }
    )
    event = mention("pull", "inline", path="lib.py", line=12, in_reply_to_id=77)
    prompt = build_mention_context(
        api, "org/repo", event, {"title": "Retries"}
    ).instructions
    assert "What happens when the retry expires?" in prompt


def test_tagged_review_indexes_every_comment_and_retains_long_middle():
    rows = [{"id": i, "path": "retry.py", "line": i, "body": f"Finding {i}."} for i in range(1, 103)]
    rows[-1]["body"] = "a" * 2000 + "AFTER SIX COMMENTS" + "b" * 2000
    api = GitHub({"issues/9/comments": [], "pulls/9/reviews": [], "pulls/9/files": [],
                  "pulls/9/reviews/101/comments": rows})
    context = build_mention_context(api, "org/repo", mention("pull", "review"), {"title": "Fix every finding"})
    index = ""
    page = 1
    while page:
        result = context.read("tagged-review-index", page)
        index += result["content"]
        page = result["next_page"]
    assert "tagged-comment-102" in index
    assert "AFTER SIX COMMENTS" in context.read("tagged-comment-102", 2)["content"]
    assert "102 inline comments" in context.instructions
    assert "AFTER SIX COMMENTS" not in context.instructions


def test_preserves_controller_guidance_failure_and_additional_instructions():
    api = GitHub({"issues/9/comments": []})
    context = build_mention_context(
        api,
        "org/repo",
        mention("issue", "issue"),
        {"title": "Autosave"},
        repository_guide="Use make check.",
        previous_failure="Flaky retry.",
        issue_source=("lib.py:20", "20: raise ValueError()"),
        extra_instructions="Verify the fix at the pinned revision.",
    )
    assert "Use make check." in context.instructions
    assert "Flaky retry." in context.instructions
    assert "lib.py:20" in context.instructions
    assert "Verify the fix at the pinned revision." in context.instructions
    assert "raise ValueError()" in context.read("issue-source", 1)["content"]


def test_large_request_and_background_keep_title_and_last_requirement_in_initial_prompt():
    event = mention("issue", "comment")
    event["body"] = "first request line\n" + "α" * 45000 + "\nlast requirement"
    rows = [{"body": "β" * 15000}] * 30
    api = GitHub({"issues/9/comments": rows})
    subject = {"title": "Queue regression", "body": "γ" * 20000, "comments": len(rows)}
    context = build_mention_context(api, "org/repo", event, subject)
    prompt = context.instructions
    assert all(
        value in prompt
        for value in (
            "first request line",
            "last requirement",
            "Queue regression",
            "γ",
            "β",
        )
    )
    assert len(prompt.encode()) < 20000
    full_task = []
    page = 1
    while page is not None:
        result = context.read("task", page)
        full_task.append(result["content"])
        page = result["next_page"]
    assert "".join(full_task).endswith(event["body"])

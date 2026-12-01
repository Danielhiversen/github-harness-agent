import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from github_harness_agent.issue_clarification import maintainer_answer
from github_harness_agent.mentions import codex_request, extract_mention, mention_users
from github_harness_agent.store import Store
from github_harness_agent.webhooks import create_app


BOT = "widget-helper[bot]"
REPO = "org/widget"
HUMAN = {"login": "Operator", "type": "User"}


def delivery(event, body="Please @Widget-Helper fix this.", *, pull_comment=False):
    payload = {"repository": {"full_name": REPO}, "sender": HUMAN.copy()}
    parent = {"number": 3, "state": "open"}
    item = {"id": 49, "user": HUMAN.copy(), "body": body}
    if event in {"issues", "pull_request"}:
        key = "issue" if event == "issues" else "pull_request"
        payload.update({key: {**parent, **item}, "action": "opened"})
    elif event == "issue_comment":
        if pull_comment:
            parent["pull_request"] = {"url": "pr"}
        payload.update(issue=parent, comment=item, action="created")
    elif event == "pull_request_review":
        payload.update(pull_request=parent, review=item, action="submitted")
    else:
        item.update(path="src/a.py", line=7, diff_hunk="@@ -6 +6 @@")
        payload.update(pull_request=parent, comment=item, action="created")
    return payload


@pytest.mark.parametrize(("event", "pull_comment", "kind", "source"), [
    ("issues", False, "issue", "issue"),
    ("pull_request", False, "pull", "pull"),
    ("issue_comment", False, "issue", "comment"),
    ("issue_comment", True, "pull", "comment"),
    ("pull_request_review", False, "pull", "review"),
    ("pull_request_review_comment", False, "pull", "inline"),
])
def test_extracts_tag_from_trigger_object(event, pull_comment, kind, source):
    payload = delivery(event, pull_comment=pull_comment)
    mention = extract_mention(event, payload, BOT, {"operator"})
    expected = dict(kind=kind, number=3, actor="operator", source=source, id=49,
                    body="Please @Widget-Helper fix this.")
    if source == "inline":
        expected.update(path="src/a.py", line=7, diff_hunk="@@ -6 +6 @@")
    assert mention == expected


@pytest.mark.parametrize("body", [
    "someone@widget-helper", "@widget-helper-extra", "@widget-helper[bot]x",
    "Mention @widget-helper/team instead", r"\@widget-helper",
    "`@widget-helper`", "``use `@widget-helper` here``",
    "```shell\n@widget-helper\n```", "~~~text\n@widget-helper\n~~~",
    "    @widget-helper", "> quoting @widget-helper", "> quote\n@widget-helper",
    "<!-- @widget-helper -->", "<pre>@widget-helper</pre>",
    "[example](https://site.example/?example=@widget-helper)",
    '<a href="https://site.example/?example=@widget-helper">example</a>',
    "- ~~~python\n  @widget-helper\n  ~~~",
    "~~~\n    ~~~\n@widget-helper\n~~~",
])
def test_ignores_quoted_code_and_partial_handles(body):
    assert extract_mention("issues", delivery("issues", body), BOT, {"operator"}) is None


def test_accepts_full_app_login_and_unquoted_text_after_fence():
    body = "> quoted\n\n````\n```\nexample\n````\n(@WIDGET-HELPER[bot]), please help."
    assert extract_mention("issues", delivery("issues", body), BOT, {"operator"})["body"] == body


@pytest.mark.parametrize(("body", "login", "expected"), [
    ("@Widget-Helper --codex Fix this", BOT, "Fix this"),
    ("@WIDGET-HELPER[BOT]\t--codex\nFix this.\nKeep this line.\n", BOT,
     "Fix this.\nKeep this line."),
    ("@helper --codex", "Helper", ""),
    ("@helper --codex   ", "Helper", ""),
])
def test_codex_request_strips_only_the_leading_command(body, login, expected):
    assert codex_request(body, login) == expected


@pytest.mark.parametrize("body", [
    "Please @widget-helper --codex help", "alice@widget-helper --codex help",
    " @widget-helper --codex help", "\n@widget-helper --codex help",
    "> @widget-helper --codex help", "`@widget-helper --codex help`",
    "```\n@widget-helper --codex help\n```", "<pre>@widget-helper --codex help</pre>",
    "@widget-helper\n--codex help", "@widget-helper, --codex help",
    "@widget-helper --CODEX help", "@widget-helper --codex-extra help",
    "@widget-helper --codex: help", "@widget-helper-extra --codex help",
    "@someone --codex @widget-helper help", "@widget-helper please use --codex",
])
def test_codex_requires_the_exact_command_at_the_start(body):
    assert codex_request(body, BOT) is None


def test_codex_requires_a_valid_configured_handle():
    assert codex_request("@helper[bot] --codex help", "helper") is None
    assert codex_request("@helper --codex help", "") is None
    assert codex_request(None, BOT) is None


@pytest.mark.parametrize(("action", "changes", "accepted"), [
    ("edited", {"body": {"from": "Earlier request"}}, True),
    ("edited", {"body": {"from": "`@widget-helper`"}}, True),
    ("edited", {"body": {"from": "Hi @widget-helper[bot]"}}, False),
    ("edited", {"title": {"from": "Old title"}}, False),
    ("edited", {}, False), ("closed", {}, False),
])
def test_edit_must_introduce_direct_mention(action, changes, accepted):
    payload = dict(delivery("issues"), action=action, changes=changes)
    assert bool(extract_mention("issues", payload, BOT, {"operator"})) == accepted


def test_editing_an_existing_tag_to_add_codex_triggers_once():
    body = "@widget-helper --codex\nExplain this.  "
    payload = dict(delivery("issue_comment", body), action="edited",
                   changes={"body": {"from": "Please @widget-helper explain this."}})
    assert extract_mention("issue_comment", payload, BOT, {"operator"})["body"] == body
    assert extract_mention("issue_comment", payload, BOT, set()) is None
    payload["sender"] = {"login": "other", "type": "User"}
    assert extract_mention("issue_comment", payload, BOT, {"operator", "other"}) is None
    payload["sender"] = HUMAN
    payload["changes"]["body"]["from"] = "@Widget-Helper[bot] --codex"
    assert extract_mention("issue_comment", payload, BOT, {"operator"}) is None


@pytest.mark.parametrize(("sender", "author", "allowed"), [
    (HUMAN, HUMAN, set()),
    ({"login": "other", "type": "User"}, HUMAN, {"operator"}),
    (HUMAN, {"login": "other", "type": "User"}, {"operator"}),
    ({"login": "operator", "type": "Bot"}, HUMAN, {"operator"}),
    (HUMAN, {"login": "operator", "type": "Bot"}, {"operator"}),
    ({"login": BOT, "type": "Bot"}, {"login": BOT, "type": "Bot"}, {BOT}),
    ({"login": "widget-helper", "type": "User"}, {"login": "widget-helper", "type": "User"}, {"widget-helper"}),
])
def test_requires_allowed_human_actor_and_author(sender, author, allowed):
    payload = delivery("issue_comment")
    payload["sender"] = sender
    payload["comment"]["user"] = author
    assert extract_mention("issue_comment", payload, BOT, allowed) is None


@pytest.mark.parametrize("value", ["operator", [1], [""], ["*"], ["@operator"], ["org/team"]])
def test_rejects_ambiguous_allowlist(value):
    with pytest.raises(ValueError, match="mention_users"):
        mention_users({"mention_users": value})


def test_allowlist_is_per_repository_and_disabled_by_default():
    assert mention_users({}) == set()
    assert mention_users({"mention_users": ["Operator", "operator"]}) == {"operator"}


@pytest.mark.parametrize("reply_id", [12, 0, True, "12"])
def test_inline_reply_only_uses_numeric_root_id(reply_id):
    event = "pull_request_review_comment"
    payload = delivery(event)
    payload["comment"]["in_reply_to_id"] = reply_id
    mention = extract_mention(event, payload, BOT, {"operator"})
    if type(reply_id) is int and reply_id > 0:
        assert mention["in_reply_to_id"] == reply_id
    else:
        assert "in_reply_to_id" not in mention


@pytest.mark.parametrize(("options", "expected_id"), [({}, 40), ({"reserve_mentions": True}, 41)])
def test_question_takes_the_first_maintainer_answer_per_repo_policy(options, expected_id):
    class API:
        def paginate(self, path):
            return [
                {"id": 40, "user": HUMAN, "body": "Ask @widget-helper first."},
                {"id": 41, "user": HUMAN, "body": "Use the stable interface."},
            ]

    answer = maintainer_answer(
        API(), REPO, 3, {"comment_id": 39, "key": "question"}, BOT,
        lambda api, repo, login: True, **options,
    )
    assert answer["id"] == expected_id


def test_webhook_authenticates_strips_forged_fields_and_deduplicates(tmp_path):
    store = Store(tmp_path / "db")
    config = {REPO: {"mention_users": ["Operator"], "installation_id": 15}}
    app = TestClient(create_app(store, b"secret", config, BOT))

    def post(event, payload, delivery_id, signed=True):
        body = json.dumps(payload).encode()
        headers = {"x-github-event": event, "x-github-delivery": delivery_id}
        if signed:
            headers["x-hub-signature-256"] = "sha256=" + hmac.new(b"secret", body, hashlib.sha256).hexdigest()
        return app.post("/webhook", content=body, headers=headers).status_code

    tagged = dict(delivery("issue_comment"), _agent_mention={"number": 1000})
    assert post("issue_comment", tagged, "mention", False) == 401
    for _ in range(2):
        assert post("issue_comment", tagged, "mention") == 202
    assert post("issue_comment", dict(tagged, installation={"id": 15}), "valid-app") == 202
    assert post("issue_comment", dict(tagged, installation={"id": 16}), "wrong-app") == 202
    ignored = dict(delivery("issue_comment", "hi"), _agent_mention={"number": 1000})
    assert post("issue_comment", ignored, "ignored") == 202
    forged = dict(delivery("issues", "hi"), _agent_mention={"number": 1000})
    assert post("issues", forged, "existing-intake") == 202
    assert post("issues", dict(forged, repository={"full_name": "other/repo"}), "wrong-repo") == 202
    events = {event["id"]: json.loads(event["payload"]) for event in store.events()}
    assert set(events) == {"mention", "valid-app", "existing-intake"}
    assert events["mention"]["_agent_mention"]["number"] == 3
    assert "_agent_mention" not in events["existing-intake"]
    with store.tx() as db:
        assert db.execute("SELECT count(*) FROM tasks WHERE kind='mention'").fetchone()[0] == 1


def test_only_the_accepted_source_revision_is_reserved(tmp_path):
    store = Store(tmp_path / "db")
    body = "Please @widget-helper fix this."
    payload = delivery("issue_comment", body, pull_comment=True)
    payload["comment"]["updated_at"] = "2026-01-01T01:00:00Z"
    mention = extract_mention("issue_comment", payload, BOT, {"operator"})
    store.receive("one", "issue_comment", {**payload, "_agent_mention": mention})
    assert store.owns_mention_revision(REPO, "comment", 49, body, "2026-01-01T01:00:00+00:00")
    assert not store.owns_mention_revision(REPO, "comment", 49, body, "2026-01-01T02:00:00Z")
    assert not store.owns_mention_revision(REPO, "comment", 49, body + " Again.")

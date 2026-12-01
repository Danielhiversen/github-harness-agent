"""Recognize requests addressed to the configured account in signed GitHub events."""

import re
from datetime import datetime


# Each event owns a different text object. A mention on the parent issue or PR
# must never turn an unrelated comment into a new request.
_SOURCES = {
    "issues": ("issue", "issue", "opened", "issue"),
    "pull_request": ("pull_request", "pull_request", "opened", "pull"),
    "issue_comment": ("issue", "comment", "created", "comment"),
    "pull_request_review": ("pull_request", "review", "submitted", "review"),
    "pull_request_review_comment": ("pull_request", "comment", "created", "inline"),
}
_LOGIN = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_HTML_EXAMPLE = re.compile(
    r"<!--.*?(?:-->|\Z)|<(pre|code|blockquote)\b[^>]*>.*?(?:</\1\s*>|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_FENCE = re.compile(r"^ {0,3}(?P<list>(?:[-*+]|\d+[.)]) +)?(?P<mark>`{3,}|~{3,})(?P<tail>.*)$")
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)", re.DOTALL)
_LINK_DESTINATION = re.compile(r"\]\([^)\n]*\)|(?im:^\s{0,3}\[[^\]\n]+\]:[^\n]*)")
_HTML_TAG = re.compile(r"<[A-Za-z/][^>\n]*>")


def mention_users(cfg):
    """Return the exact human logins allowed to issue mention requests here."""
    users = cfg.get("mention_users", [])
    if not isinstance(users, list) or any(
        not isinstance(user, str) or not _LOGIN.fullmatch(user) for user in users
    ):
        raise ValueError("mention_users must be a list of GitHub user logins")
    return {user.lower() for user in users}


def _prose(body):
    lines = []
    fence = None
    quoted = False
    for line in _HTML_EXAMPLE.sub(" ", body).expandtabs(4).splitlines():
        marker = _FENCE.match(line)
        if fence:
            if (
                marker and not marker["list"]
                and marker["mark"].startswith(fence) and not marker["tail"].strip()
            ):
                fence = None
            continue
        if line.lstrip().startswith(">"):
            quoted = True
        elif not line.strip():
            quoted = False
        if quoted or line.startswith("    "):
            continue
        if marker:
            fence = marker["mark"]
        else:
            lines.append(line)
    text = _INLINE_CODE.sub(" ", "\n".join(lines))
    return _HTML_TAG.sub(" ", _LINK_DESTINATION.sub(" ", text))


def _handle_pattern(bot_login):
    if not isinstance(bot_login, str):
        return None
    bot = bot_login.lower()
    alias = bot.removesuffix("[bot]")
    if not _LOGIN.fullmatch(alias):
        return None
    handle = re.escape(alias) + (r"(?:\[bot\])?" if bot != alias else "")
    return rf"@(?ai:{handle})"


def has_mention(text, bot_login):
    if not isinstance(text, str) or "@" not in text:
        return False
    handle = _handle_pattern(bot_login)
    if handle is None:
        return False
    tag = re.compile(r"(?<![\w@/\\.+-])" + handle + r"(?![\w/-]|(?ai:\[bot\]))")
    return tag.search(_prose(text)) is not None


def codex_request(body, bot_login) -> str | None:
    """Return the request following an explicit Codex command at the start of the body."""
    if not isinstance(body, str) or not body.startswith("@"):
        return None
    handle = _handle_pattern(bot_login)
    if handle is None:
        return None
    prefix = re.match(handle + r"[ \t]+--codex(?=\s|\Z)", body)
    return body[prefix.end():].strip() if prefix else None


def publication_request(body, bot_login):
    """Compare literal requests, ignoring only the leading addressing syntax."""
    text = body.strip()
    command = codex_request(text, bot_login)
    if command is not None:
        return command
    if handle := _handle_pattern(bot_login):
        text = re.sub(rf"^{handle}(?![\w/-])\s*[:,]?\s*", "", text)
    return text.strip()


def same_issue_request(records, title, body, clarifications, bot_login):
    request = publication_request(body, bot_login)
    return bool(request) and any(
        kind in {"issue", "mention"} and row.get("last_commit") and row.get("title") == title
        and row.get("issue_clarifications", []) == clarifications
        and publication_request((row.get("mention") or {}).get("body", row.get("body", "")), bot_login) == request
        for kind, row in records
    )


def _object(value):
    return value if isinstance(value, dict) else {}


def _positive_id(value):
    return type(value) is int and 0 < value <= 2**63 - 1


def mention_revision_matches(saved, current):
    if saved["body"] != current["body"]:
        return False
    previous, latest = saved.get("revision_at"), current.get("revision_at")
    if not previous or not latest or previous == latest:
        return True
    try:
        return datetime.fromisoformat(previous) == datetime.fromisoformat(latest)
    except (TypeError, ValueError):
        return False


def extract_mention(event, payload, bot_login, allowed_users):
    """Extract a newly introduced direct tag or Codex command and its signed source."""
    if event not in _SOURCES or not allowed_users or not isinstance(bot_login, str):
        return None
    bot = bot_login.lower()
    alias = bot.removesuffix("[bot]")
    parent_key, item_key, action, source = _SOURCES[event]
    parent = _object(payload.get(parent_key))
    item = _object(payload.get(item_key))
    sender = _object(payload.get("sender"))
    author = _object(item.get("user"))
    actor = sender.get("login")
    if (
        sender.get("type") != "User"
        or author.get("type") != "User"
        or not isinstance(actor, str)
    ):
        return None
    actor = actor.lower()
    author_login = author.get("login")
    if (
        actor not in allowed_users
        or actor in {bot, alias}
        or not isinstance(author_login, str)
        or actor != author_login.lower()
    ):
        return None
    if not _positive_id(parent.get("number")) or not _positive_id(item.get("id")):
        return None

    body = item.get("body")
    if not has_mention(body, bot_login):
        return None
    if payload.get("action") == "edited":
        change = _object(_object(payload.get("changes")).get("body"))
        if "from" not in change or not isinstance(change["from"], (str, type(None))):
            return None
        before = change["from"]
        if has_mention(before, bot_login) and (
            codex_request(body, bot_login) is None or codex_request(before, bot_login) is not None
        ):
            return None
    elif payload.get("action") != action:
        return None

    is_pull = parent_key == "pull_request" or isinstance(parent.get("pull_request"), dict)
    mention = {
        "kind": "pull" if is_pull else "issue",
        "number": parent["number"],
        "actor": actor,
        "body": body,
        "source": source,
        "id": item["id"],
    }
    revision = item.get("updated_at")
    if not revision and source in {"comment", "inline"}:
        revision = item.get("created_at")
    if isinstance(revision, str):
        mention["revision_at"] = revision
    if source == "inline":
        for field in ("path", "diff_hunk"):
            if isinstance(item.get(field), str):
                mention[field] = item[field]
        for field in ("line", "in_reply_to_id"):
            if _positive_id(item.get(field)):
                mention[field] = item[field]
    return mention

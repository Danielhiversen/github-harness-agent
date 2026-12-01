"""Collect current review feedback and recover replies after interrupted writes."""

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from .github import GitHubError, validate_repository
from .mentions import has_mention
from .publish import ClosedPull, Journal, StaleHead
from .test_updates import _review_prose


_REVIEW_STATES = {"APPROVED", "COMMENTED", "CHANGES_REQUESTED"}
_PAGE = "pageInfo { hasNextPage endCursor }"
_COMMENT = """
    fullDatabaseId author { login __typename ... on Bot { id } } body lastEditedAt publishedAt state diffHunk
    replyTo { fullDatabaseId }
    pullRequestReview { fullDatabaseId state submittedAt }
"""
_REVIEW_BODIES = """
query ReviewBodies($owner: String!, $repo: String!, $pull: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $pull) {
      state headRefOid
      reviews(first: 100, after: $cursor) {
        nodes {
          fullDatabaseId author { login __typename ... on Bot { id } } body lastEditedAt submittedAt state commit { oid }
        }
        PAGE
      }
    }
  }
}
""".replace("PAGE", _PAGE)
_REVIEW_THREADS = """
query ReviewThreads($owner: String!, $repo: String!, $pull: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $pull) {
      state headRefOid
      reviewThreads(first: 50, after: $cursor) {
        nodes {
          id path line originalLine isResolved isOutdated diffSide
          comments(first: 20) { nodes { COMMENT } PAGE }
        }
        PAGE
      }
    }
  }
}
""".replace("COMMENT", _COMMENT).replace("PAGE", _PAGE)
_THREAD_COMMENTS = """
query ThreadComments($thread: ID!, $cursor: String!) {
  node(id: $thread) {
    ... on PullRequestReviewThread {
      isResolved
      comments(first: 100, after: $cursor) { nodes { COMMENT } PAGE }
    }
  }
}
""".replace("COMMENT", _COMMENT).replace("PAGE", _PAGE)
_REPLY_TARGET = """
query ReplyTarget($thread: ID!) {
  node(id: $thread) { ... on PullRequestReviewThread { isResolved } }
}
"""


@dataclass(frozen=True)
class Feedback:
    key: str
    thread: str
    reply_to: int | None
    body: str
    author: str
    path: str | None = None
    line: int | None = None
    outdated: bool = False
    original_line: int | None = None
    diff_hunk: str | None = None
    diff_side: str | None = None
    test_update_head: str | None = None
    revision_at: float | None = None
    parent_review: str | None = None
    review_context: str | None = None
    source_id: str | None = None
    source_key: str | None = None
    revision: str | None = None
    owner: str = "review"
    disposition: str = "pending"
    reason: str | None = None
    related_keys: tuple[str, ...] = ()
    clarifies: str | None = None
    author_is_app: bool = False
    clarification_key: str | None = None
    clarification: str | None = None
    authority_path: str | None = None
    published_at: float | None = None
    source_preamble: str | None = None


ReviewItem = Feedback


@dataclass(frozen=True)
class ReviewBatch:
    head: str
    items: tuple[Feedback, ...]
    retry_at: datetime | None = None
    handled: tuple[Feedback, ...] = ()

    def current(self, key: str, *, include_context: bool = False) -> Feedback | None:
        """Find a revision still eligible for its selected edit."""
        selected = next((item for item in self.items if item.key == key), None)
        if selected is not None or not include_context:
            return selected
        return next((
            item for item in self.handled if item.key == key and item.disposition == "context"
        ), None)


_ACKNOWLEDGMENT = re.compile(
    r"(?:thanks(?: a lot)?|thank you(?: very much)?|lgtm|looks good(?: to me)?|"
    r"approved|all good|great|perfect|done|resolved|👍|🙏)[\s.!]*", re.IGNORECASE
)


_PART = re.compile(r"(?P<indent> {0,3})(?:[-*+]|[0-9]{1,9}[.)]) {1,4}(?P<body>\S.*)")
_FENCE = re.compile(r"(`{3,}|~{3,})(.*)")
_PROSE_REQUEST = re.compile(
    r"(?:(?:please|could you|can you)\s+)?"
    r"(?:add|adjust|correct|document|ensure|fix|handle|include|keep|limit|move|preserve|"
    r"reject|remove|rename|replace|restore|retain|return|update|use)\s+"
    r"(?!(?:is|are|was|were|of|can|could|may|must|should)\b)\S",
    re.IGNORECASE,
)
_DEPENDENT_PROSE = re.compile(
    r"\b(?:(?:the|this|that) (?:same|preceding|above|previous|first)\b|"
    r"(?:this|that) (?:result|change|method|approach)\b|as described above\b)", re.IGNORECASE,
)


def _list_parts(body):
    lines = iter(body.splitlines())
    opening = next((line for line in lines if line.strip()), "")
    preamble = None
    if opening.rstrip().endswith(":") and not _PART.fullmatch(opening):
        preamble = opening.strip()
        opening = next((line for line in lines if line.strip()), "")
    first = _PART.fullmatch(opening)
    if first is None or _FENCE.fullmatch(first["body"]):
        return (), None
    margin = len(first["indent"])
    indent = first.start("body")
    parts = []
    current = [first["body"]]
    fence = ""
    after_fence = False
    for line in lines:
        if not line.strip():
            current.append("")
            continue
        marker = _PART.fullmatch(line) if not fence else None
        if marker and len(marker["indent"]) == margin:
            if _FENCE.fullmatch(marker["body"]):
                return (), None
            parts.append("\n".join(current).rstrip("\n"))
            current = [marker["body"]]
            indent = marker.start("body")
            after_fence = False
            continue
        leading = len(line) - len(line.lstrip(" "))
        if not fence and leading <= margin and (
            marker or after_fence or not current[-1] or line.lstrip().startswith(("#", ">", "<", "---"))
        ):
            return (), None
        continuation = line[min(leading, indent):]
        current.append(continuation)
        after_fence = False
        if delimiter := _FENCE.fullmatch(continuation.lstrip()):
            if not fence:
                fence = delimiter[1]
            elif delimiter[1].startswith(fence) and not delimiter[2].strip():
                fence = ""
                after_fence = True
    if fence:
        return (), None
    return (*parts, "\n".join(current).rstrip("\n")), preamble


def _prose_parts(body):
    paragraphs = re.split(r"\n(?:[^\S\n]*\n)+", body.strip("\n"))
    if len(paragraphs) < 2 or any(
        "\n" in paragraph or not _PROSE_REQUEST.match(paragraph) or not paragraph.rstrip().endswith((".", "?", "!"))
        for paragraph in paragraphs
    ):
        return ()
    if any(_DEPENDENT_PROSE.search(paragraph) for paragraph in paragraphs[1:]):
        return ()
    return tuple(paragraph.strip() for paragraph in paragraphs)


def _review_parts(item):
    parts, preamble = _list_parts(item.body)
    if not parts:
        parts = _prose_parts(item.body)
    if len(parts) < 2:
        return (item,)
    if any(
        line.lstrip().startswith(("Allow test update:", "Verify regression against:"))
        for body in (item.body, *parts)
        for line in _review_prose(body)
    ):
        return (item,)
    return tuple(
        replace(item, key=f"{item.key}:part:{index}", body=body, source_preamble=preamble)
        for index, body in enumerate(parts, 1)
    )


def _review_batch(head, items, retry_at, handled=(), *, seen=()):
    """Ignore only whole-message acknowledgments, retaining mixed requests."""
    actionable, ignored = [], list(handled)
    for source in items:
        for item in _review_parts(source):
            if item.key in seen:
                continue
            if _ACKNOWLEDGMENT.fullmatch(item.body.strip()):
                ignored.append(replace(item, disposition="acknowledgment", reason="whole-message acknowledgment"))
            else:
                actionable.append(item)
    # Keep other reviews in their original order. Within a review, work on
    # current anchored findings before considering a separate body request.
    children = {}
    for item in actionable:
        if item.parent_review and not item.outdated:
            children.setdefault(item.parent_review, []).append(item)
    ordered = {}
    for item in actionable:
        for child in children.get(item.thread, ()):
            ordered[child.key] = child
        ordered[item.key] = item
    return ReviewBatch(head, tuple(ordered.values()), retry_at, tuple(ignored))


def map_feedback(item: Feedback, source: str | None) -> Feedback | None:
    """Map an outdated anchor to a unique line in the pinned file."""
    if not item.outdated:
        return item
    if source is None:
        return None
    if item.original_line is None:
        return item if item.line is None else None
    if not item.diff_hunk or item.diff_side not in {"LEFT", "RIGHT"}:
        return None
    hunk_line = None
    context = {}
    excluded = "+" if item.diff_side == "LEFT" else "-"
    for line in item.diff_hunk.split("\n"):
        header = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if header:
            hunk_line = int(header[1 if item.diff_side == "LEFT" else 2])
            continue
        if (
            hunk_line is not None
            and line[:1] in {" ", "+", "-"}
            and line[0] != excluded
        ):
            context[hunk_line] = line[1:].removesuffix("\r")
            hunk_line += 1
    anchor = context.get(item.original_line)
    if anchor is None or not anchor.strip():
        return None

    lines = [line.removesuffix("\r") for line in source.split("\n")]
    candidates = []
    for index, content in enumerate(lines):
        if content != anchor:
            continue
        score = sum(
            0 <= index + delta < len(lines)
            and lines[index + delta] == context.get(item.original_line + delta)
            for delta in (-3, -2, -1, 1, 2, 3)
        )
        candidates.append((score, index + 1))
    if not candidates:
        return None
    best = max(score for score, _ in candidates)
    matches = [line for score, line in candidates if score == best]
    return replace(item, line=matches[0]) if len(matches) == 1 else None


def _digest(*values) -> str:
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def _author(record: dict, bot_login: str, trusted_apps: Mapping[str, str] = ()) -> str | None:
    author = record.get("author") or {}
    login = author.get("login") or ""
    if not login or login.casefold() == bot_login.casefold():
        return None
    if login.casefold().endswith("[bot]") or author.get("__typename") == "Bot":
        if (
            author.get("__typename") != "Bot" or not trusted_apps
            or not author.get("id") or trusted_apps.get(login.casefold()) != author["id"]
        ):
            return None
    return login


def _review_submitted(review: dict | None) -> bool:
    return bool(
        review and review["state"] in _REVIEW_STATES and review.get("submittedAt")
    )


def _review_time(value: str | None) -> datetime | None:
    if value:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return None


def _review_revision(record):
    return _review_time(record.get("lastEditedAt") or record.get("submittedAt"))


def _review_commit(record):
    return (record.get("commit") or {}).get("oid")


_ADDRESSING_REVIEW = re.compile(
    r"^(?:addressed|addressing|implemented|fixed)\s+(?:the\s+)?(?:review feedback|this feedback)\b",
    re.IGNORECASE,
)
_REVIEW_REFERENCE = re.compile(
    r"(?:pullrequestreview-|\breview\s+#)([1-9]\d*)\b",
    re.IGNORECASE,
)
_INLINE_REFERENCE = re.compile(
    r"(?:[\w -]+ )?(?:issues?|findings?|defects?|bugs?)[\w ,’-]* "
    r"(?:described|documented|noted) inline[.!]?", re.IGNORECASE,
)
_SUMMARY_BACKGROUND = re.compile(
    r"(?:I rechecked [\w -]+|The previous [\w -]+ (?:finding|issue) is fixed|"
    r"All (?:repository )?tests passed(?: locally)?)[.!]?", re.IGNORECASE,
)
_COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_COUNTED_FINDINGS = re.compile(
    r"(?:^|[.!?]\s+)\s*I (?:found|reproduced|identified|observed) "
    r"(?P<count>\d+|\w+) (?:[\w-]+ ){0,3}(?:issues?|findings?|defects?|bugs?)"
    r"(?: (?:using|with) [^.!?\n]+)?[.!]?\s*$",
    re.IGNORECASE,
)
_SEPARATE_BODY_REQUEST = re.compile(
    r"\b(?:please|should|must|can you|could you)\b"
    r"|(?:^|[.!?]\s+)\s*(?:[-*]\s+|\d+\.\s+)?"
    r"(?:add|remove|fix|change|use|make|preserve|update|handle|reject)\b",
    re.IGNORECASE | re.MULTILINE,
)
def _summarizes_threads(body, thread_count):
    if not thread_count or _SEPARATE_BODY_REQUEST.search(body):
        return False
    sentences = [
        sentence for sentence in re.split(r"(?<=[.!?])\s+|\n", body.strip())
        if sentence and not _SUMMARY_BACKGROUND.fullmatch(sentence.strip())
    ]
    if len(sentences) != 1:
        return False
    statement = sentences[0].strip()
    if _INLINE_REFERENCE.fullmatch(statement):
        return True
    match = _COUNTED_FINDINGS.fullmatch(statement)
    if not match:
        return False
    count = match["count"].casefold()
    return count == str(thread_count) or (
        thread_count < len(_COUNT_WORDS) and count == _COUNT_WORDS[thread_count]
    )


def _prior_review_replies(conversation, reviews, bot_login):
    """Match only a verified account's explicit review references."""
    replies = {}
    for comment in conversation:
        login = (comment.get("user") or {}).get("login", "")
        body = comment.get("body") or ""
        if login.casefold() != bot_login.casefold() or not any(
            _ADDRESSING_REVIEW.match(line.strip()) for line in body.splitlines()
        ):
            continue
        posted = _review_time(comment.get("created_at"))
        for identifier in _REVIEW_REFERENCE.findall(body):
            if posted and (identifier not in replies or posted > replies[identifier]):
                replies[identifier] = posted

    for review in reviews:
        author = (review.get("author") or {}).get("login", "")
        posted = _review_revision(review)
        commit = _review_commit(review)
        if (
            author.casefold() != bot_login.casefold()
            or not posted
            or not commit
            or not _ADDRESSING_REVIEW.match((review.get("body") or "").strip())
        ):
            continue
        for identifier in _REVIEW_REFERENCE.findall(review["body"]):
            if identifier not in replies or posted > replies[identifier]:
                replies[identifier] = posted
    return replies


def _next(connection: dict, previous: set[str]) -> str | None:
    page = connection["pageInfo"]
    if not page["hasNextPage"]:
        return None
    cursor = page["endCursor"]
    if not cursor or cursor in previous:
        raise GitHubError("GitHub review pagination repeated or omitted a cursor")
    previous.add(cursor)
    return cursor


def _threads(github, connection):
    for thread in connection["nodes"]:
        if not thread:
            continue
        comments = thread["comments"]
        items = [item for item in comments["nodes"] if item]
        visited = set()
        cursor = _next(comments, visited)
        while cursor is not None:
            result = github.graphql(
                _THREAD_COMMENTS, {"thread": thread["id"], "cursor": cursor}
            )
            node = result["node"]
            if node is None:
                items = []
                break
            if node["isResolved"] != thread["isResolved"]:
                thread = {**thread, "isResolved": node["isResolved"]}
            comments = node["comments"]
            items.extend(item for item in comments["nodes"] if item)
            cursor = _next(comments, visited)
        if items and not items[0].get("replyTo"):
            yield thread, items


def collect_reviews(
    github,
    *,
    repo: str,
    pull: int,
    bot_login: str,
    authorized: Callable[[str], bool],
    known_threads: Iterable[str] = (),
    seen: Iterable[str] = (),
    debounce_seconds: int = 20,
    now: datetime | None = None,
    adopted_at: str | None = None,
    reserve_mentions: bool = False,
    reserved: Callable[[str, str, str, str | None], bool] | None = None,
    trusted_review_apps: Mapping[str, str] | None = None,
) -> ReviewBatch:
    owner, name = validate_repository(repo).split("/")
    params = {"owner": owner, "repo": name, "pull": pull}
    previous_keys = set(seen)
    known = set(known_threads)
    now = now or datetime.now(timezone.utc)
    head = None
    items = []
    retry_at = None
    reviewers = {}
    history = []
    body_items = {}
    review_context = {}
    inline_items = []
    current_threads = {}
    handled = []
    cutoff = _review_time(adopted_at)
    trusted_apps = {login.casefold(): node for login, node in (trusted_review_apps or {}).items()}

    def reviewer(record):
        login = _author(record, bot_login, trusted_apps)
        if not login or record["author"].get("__typename") == "Bot":
            return login
        normalized = login.casefold()
        if normalized not in reviewers:
            reviewers[normalized] = authorized(login)
        return login if reviewers[normalized] else None

    def is_reserved(source, identifier, body, revision):
        if not has_mention(body, bot_login):
            return False
        if reserved is not None:
            return reserved(source, identifier, body, revision)
        return reserve_mentions

    def record(item, source_id, revision, disposition="pending", reason=None):
        return replace(
            item, source_id=str(source_id), source_key=item.key, revision=revision,
            owner="mention" if disposition == "reserved" else "review",
            disposition=disposition, reason=reason,
        )

    def pages(query, field):
        nonlocal head
        cursor = None
        visited = set()
        while True:
            result = github.graphql(query, {**params, "cursor": cursor})
            request = (result.get("repository") or {}).get("pullRequest")
            if request is None or request["state"] != "OPEN":
                raise ClosedPull("pull request is closed or unavailable")
            if head is not None and request["headRefOid"] != head:
                raise StaleHead("pull request head changed while collecting reviews")
            head = request["headRefOid"]
            connection = request[field]
            yield connection
            cursor = _next(connection, visited)
            if cursor is None:
                return

    for page in pages(_REVIEW_BODIES, "reviews"):
        for review in page["nodes"]:
            if review:
                history.append(review)
            if not review or not review.get("submittedAt") or (
                review["state"] != "DISMISSED" and not _review_submitted(review)
            ):
                continue
            login = reviewer(review)
            body = review["body"].strip()
            if not login or not body:
                continue
            identifier = str(review["fullDatabaseId"])
            thread = f"review:{identifier}"
            key = f"{thread}:{_digest(body, review.get('lastEditedAt'))}"
            revision = review.get("lastEditedAt") or review["submittedAt"]
            review_context[thread] = review["body"]
            if key in previous_keys:
                continue
            test_update_head = (
                head if adopted_at and _review_commit(review) == head
                and review["author"].get("__typename") != "Bot" else None
            )
            item = Feedback(
                key, thread, None, review["body"], login,
                test_update_head=test_update_head,
                revision_at=_review_revision(review).timestamp(),
                author_is_app=review["author"].get("__typename") == "Bot",
                published_at=_review_time(review["submittedAt"]).timestamp(),
            )
            if review["state"] == "DISMISSED":
                handled.append(record(item, identifier, revision, "withdrawn", "GitHub review dismissed"))
            elif is_reserved("review", identifier, review["body"], revision):
                if reserved is not None:
                    handled.append(record(item, identifier, revision, "reserved", "accepted by mention intake"))
            else:
                body_items[identifier] = record(item, identifier, revision)

    for page in pages(_REVIEW_THREADS, "reviewThreads"):
        for thread, comments in _threads(github, page):
            root = int(comments[0]["fullDatabaseId"])
            root_review = comments[0].get("pullRequestReview") or {}
            review_id = str(root_review.get("fullDatabaseId") or "")
            parent_review = f"review:{review_id}" if review_id else None
            root_login = reviewer(comments[0])
            if cutoff and root_login and _review_submitted(root_review):
                known.add(thread["id"])
            for comment in comments:
                login = reviewer(comment)
                raw_body = comment["body"]
                body = raw_body.strip()
                if (
                    comment["state"] != "SUBMITTED"
                    or not login
                    or not body
                ):
                    continue
                comment_id = comment["fullDatabaseId"]
                edited_at = comment.get("lastEditedAt")
                revision = edited_at or comment.get("publishedAt")
                key = f"comment:{comment_id}:{_digest(body, edited_at)}"
                review = comment.get("pullRequestReview")
                if review is None:
                    if thread["id"] not in known or not comment.get("replyTo"):
                        continue
                elif not _review_submitted(review) and review["state"] != "DISMISSED":
                    continue
                when = _review_time(revision)
                published = _review_time(comment.get("publishedAt"))
                item = Feedback(
                    key, thread["id"], root, raw_body, login,
                    thread["path"], thread["line"], thread["isOutdated"],
                    thread["originalLine"], comments[0]["diffHunk"], thread.get("diffSide"),
                    revision_at=when.timestamp() if when else None,
                    parent_review=parent_review, review_context=review_context.get(parent_review),
                    author_is_app=comment["author"].get("__typename") == "Bot",
                    published_at=published.timestamp() if published else None,
                )
                owned = is_reserved("inline", str(comment_id), raw_body, revision)
                if (
                    review_id and int(comment_id) == root and _review_submitted(review)
                    and not owned and not _ACKNOWLEDGMENT.fullmatch(body)
                ):
                    current_threads.setdefault(review_id, {})[thread["id"]] = key
                if key in previous_keys:
                    continue
                if thread["isResolved"]:
                    handled.append(record(item, comment_id, revision, "resolved", "GitHub thread resolved"))
                elif review and review["state"] == "DISMISSED":
                    handled.append(record(item, comment_id, revision, "withdrawn", "GitHub review dismissed"))
                elif owned:
                    if reserved is not None:
                        handled.append(record(item, comment_id, revision, "reserved", "accepted by mention intake"))
                elif comment.get("replyTo") and not when:
                    continue
                elif comment.get("replyTo") and (due := when + timedelta(seconds=debounce_seconds)) > now:
                    retry_at = due if retry_at is None else min(retry_at, due)
                else:
                    inline_items.append(record(item, comment_id, revision))

    conversation = list(github.paginate(f"/repos/{repo}/issues/{pull}/comments"))
    for comment in conversation:
        author = comment.get("user") or {}
        login = reviewer({"author": {
            "login": author.get("login"), "__typename": author.get("type"), "id": author.get("node_id"),
        }})
        body = (comment.get("body") or "").strip()
        revision = comment.get("updated_at") or comment.get("created_at")
        when = _review_time(revision)
        if (
            not login or not body or not when or (cutoff and when <= cutoff)
        ):
            continue
        thread = f"conversation:{comment['id']}"
        key = f"{thread}:{_digest(body, revision)}"
        if key in previous_keys:
            continue
        published = _review_time(comment.get("created_at"))
        item = Feedback(key, thread, None, comment["body"], login, revision_at=when.timestamp(),
                        author_is_app=author.get("type") == "Bot",
                        published_at=published.timestamp() if published else None)
        if is_reserved("comment", str(comment["id"]), comment["body"], revision):
            if reserved is not None:
                handled.append(record(item, comment["id"], revision, "reserved", "accepted by mention intake"))
        else:
            items.append(record(item, comment["id"], revision))

    replied = (
        _prior_review_replies(conversation, history, bot_login) if cutoff and body_items else {}
    )
    body_pending = []
    for identifier, item in body_items.items():
        children = current_threads.get(identifier, {})
        revision = _review_time(item.revision)
        if _summarizes_threads(item.body, len(children)):
            handled.append(replace(
                item, disposition="context", reason="summary of identified inline findings",
                related_keys=tuple(children.values()),
            ))
        elif cutoff and revision <= cutoff and identifier in replied and replied[identifier] >= revision:
            handled.append(replace(item, disposition="addressed", reason="explicit historical agent reply"))
        else:
            body_pending.append(item)
    return _review_batch(head, (*body_pending, *inline_items, *items), retry_at, handled, seen=previous_keys)


def recover_legacy_review_reply(github, journal, *, repo, pull, item, commit, bot_login):
    """Recover an existing reply without authorizing a new legacy success claim."""
    repo = validate_repository(repo)
    legacy = _digest(repo, pull, item.thread, commit)
    claim_key = f"reply-legacy:{legacy}"
    claim = journal.get(claim_key)
    if claim is not None and claim["intent"]["item"] != item.key:
        return None
    entry = journal.get(f"reply:{legacy}")
    result = entry.get("result") if entry is not None else None
    if result is None:
        marker = f"<!-- github-harness-agent:{legacy} -->"
        kind = "issues" if item.reply_to is None else "pulls"
        for comment in github.paginate(f"/repos/{repo}/{kind}/{pull}/comments"):
            if (
                (comment.get("user") or {}).get("login", "").casefold() == bot_login.casefold()
                and comment.get("in_reply_to_id") == item.reply_to
                and (comment.get("body") or "").rstrip().endswith(marker)
            ):
                result = {"id": comment["id"]}
                if entry is not None:
                    journal.finish(f"reply:{legacy}", result)
                break
    if result is not None:
        journal.begin(claim_key, {"item": item.key})
        journal.finish(claim_key, result)
    return result


def reply_to_review(
    github,
    journal: Journal,
    authorize: Callable[[], None],
    *,
    repo: str,
    pull: int,
    item: Feedback,
    commit: str | None,
    checks: Iterable[str],
    bot_login: str,
    question: str | None = None,
    answer: str | None = None,
    expected_head: str | None = None,
    changes: Iterable[str] = (),
    behavior: str | None = None,
    before_write: Callable[[], None] | None = None,
) -> int | None:
    repo = validate_repository(repo)
    if sum(map(bool, (commit, question, answer))) != 1:
        raise ValueError(
            "a review reply requires a verified commit, an answer, or a clarification question"
        )
    purpose = commit or (f"answer:{expected_head}" if answer else "clarification")
    attempt = _digest(repo, pull, item.thread, item.key, purpose)
    key = f"reply:{attempt}"
    marker = f"<!-- github-harness-agent:{attempt} -->"
    if item.reply_to is None:
        path = f"/repos/{repo}/issues/{pull}/comments"
        post_path = path
    else:
        path = f"/repos/{repo}/pulls/{pull}/comments"
        post_path = f"{path}/{item.reply_to}/replies"
    body = question or answer
    if commit:
        evidence = "\n".join(f"- {check}" for check in checks)
        if not evidence:
            raise ValueError("a review commit reply requires verification evidence")
        request = (
            " ".join(item.body.split())
            .encode("utf-8")[:240]
            .decode("utf-8", errors="ignore")
        )
        change_evidence = (
            "\n".join(f"- {change}" for change in changes)
            .encode("utf-8")[:4000]
            .decode("utf-8", errors="ignore")
        )
        body = (
            f"Addressed this feedback in [{commit}](https://github.com/{repo}/commit/{commit})."
            f"\n\nRequest: {request}"
            + (f"\n\n{behavior}" if behavior else "")
            + (f"\n{change_evidence}" if change_evidence else "")
            + f"\n\nChecks\n\n{evidence}"
        )
    if item.reply_to is None:
        kind, _, number = item.thread.partition(":")
        reference = f"PR comment #{number}" if kind == "conversation" else f"review #{number}"
        body = f"Following up on {reference}.\n\n{body}"
    intent = {"path": post_path, "body": f"{body}\n\n{marker}"}
    legacy = _digest(repo, pull, item.thread, commit or item.key)
    legacy_marker = f"<!-- github-harness-agent:{legacy} -->"
    claim_key = f"reply-legacy:{legacy}"
    claim = journal.get(claim_key)
    recover_legacy = not answer and (claim is None or claim["intent"]["item"] == item.key)

    def lookup():
        for comment in github.paginate(path):
            login = (comment.get("user") or {}).get("login", "")
            text = (comment.get("body") or "").rstrip()
            if (
                login.casefold() == bot_login.casefold()
                and comment.get("in_reply_to_id") == item.reply_to
                and (text.endswith(marker) or (recover_legacy and text.endswith(legacy_marker)))
            ):
                if text.endswith(legacy_marker):
                    journal.begin(claim_key, {"item": item.key})
                    journal.finish(claim_key, {"id": comment["id"]})
                return comment
        return None

    entry = journal.get(key)
    if entry is not None and "result" in entry:
        return entry["result"]["id"]
    legacy_entry = journal.get(f"reply:{legacy}") if recover_legacy else None
    if legacy_entry is not None:
        journal.begin(claim_key, {"item": item.key})
        if "result" in legacy_entry:
            journal.finish(claim_key, legacy_entry["result"])
            return legacy_entry["result"]["id"]
        # Preserve an interrupted previous release's exact write-ahead intent.
        key = f"reply:{legacy}"
        marker = legacy_marker
        intent = legacy_entry["intent"]
    comment = lookup()
    if entry is not None:
        intent = entry["intent"]
    if comment is not None:
        if journal.get(key) is None:
            journal.begin(key, intent)
        journal.finish(key, {"id": comment["id"]})
        return comment["id"]
    authorize()
    current = github.rest("GET", f"/repos/{repo}/pulls/{pull}")
    if current["state"] != "open":
        raise ClosedPull("pull request is closed")
    head = expected_head or commit
    if head is not None and current["head"]["sha"] != head:
        raise StaleHead("pull request head changed before replying")
    if item.reply_to is not None:
        node = github.graphql(_REPLY_TARGET, {"thread": item.thread}).get("node")
        if not node or node["isResolved"]:
            journal.begin(key, intent)
            journal.finish(key, {"id": None})
            return None
    if before_write is not None:
        before_write()
    authorize()
    journal.begin(key, intent)
    try:
        comment = github.rest("POST", post_path, json={"body": intent["body"]})
    except GitHubError:
        comment = lookup()
        if comment is None:
            raise
    journal.finish(key, {"id": comment["id"]})
    return comment["id"]

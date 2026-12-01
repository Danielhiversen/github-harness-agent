"""Post and recover clarification questions on assigned issues."""

from .github import GitHubError
from .mentions import has_mention


def post_question(api, journal, authorize, repo, issue, question, bot_login):
    key = question["key"]
    marker = f"<!-- github-harness-agent:issue-question:{key} -->"
    text = f"{question['text']}\n\nA maintainer can reply here or update the issue description."
    return post_once(api, journal, authorize, repo, issue, bot_login, f"issue-question:{key}", marker, text)


def post_once(api, journal, authorize, repo, issue, bot_login, journal_key, marker, text, *,
              path=None, post_path=None):
    path = path or f"/repos/{repo}/issues/{issue}/comments"
    post_path = post_path or path
    body = f"{text}\n\n{marker}"
    journal.begin(journal_key, {"path": post_path, "body": body})
    if previous := journal.get(journal_key).get("result"):
        return previous["id"]

    def lookup():
        for row in api.paginate(path):
            login = (row.get("user") or {}).get("login", "")
            if login.casefold() == bot_login.casefold() and (
                row.get("body") or ""
            ).rstrip().endswith(marker):
                return row
        return None

    comment = lookup()
    if comment is None:
        authorize()
        try:
            comment = api.rest("POST", post_path, json={"body": body})
        except GitHubError:
            comment = lookup()
            if comment is None:
                raise
    journal.finish(journal_key, {"id": comment["id"]})
    return comment["id"]


def maintainer_answer(api, repo, issue, question, bot_login, authorized, *, reserve_mentions=False,
                      reserved=None, path=None, matches=None):
    path = path or f"/repos/{repo}/issues/{issue}/comments"
    for comment in api.paginate(path):
        if comment["id"] <= question["comment_id"]:
            continue
        user = comment.get("user") or {}
        login = user.get("login") or ""
        body = (comment.get("body") or "").strip()
        if (
            body
            and not (reserve_mentions and has_mention(comment.get("body"), bot_login))
            and not (reserved and reserved(
                comment["id"], comment.get("body"), comment.get("updated_at") or comment.get("created_at")
            ))
            and (matches is None or matches(comment))
            and login
            and login.casefold() != bot_login.casefold()
            and user.get("type") != "Bot"
            and not login.casefold().endswith("[bot]")
            and authorized(api, repo, login)
        ):
            return {
                "key": question["key"],
                "id": comment["id"],
                "author": login,
                "body": body,
            }
    return None

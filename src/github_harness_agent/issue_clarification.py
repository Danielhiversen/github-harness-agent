"""Post and recover clarification questions on assigned issues."""

from .github import GitHubError


def post_question(api, journal, authorize, repo, issue, question, bot_login):
    key = question["key"]
    marker = f"<!-- github-harness-agent:issue-question:{key} -->"
    path = f"/repos/{repo}/issues/{issue}/comments"
    body = f"{question['text']}\n\nA maintainer can reply here or update the issue description.\n\n{marker}"
    journal_key = f"issue-question:{key}"
    journal.begin(journal_key, {"path": path, "body": body})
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
            comment = api.rest("POST", path, json={"body": body})
        except GitHubError:
            comment = lookup()
            if comment is None:
                raise
    journal.finish(journal_key, {"id": comment["id"]})
    return comment["id"]


def maintainer_answer(api, repo, issue, question, bot_login, authorized):
    for comment in api.paginate(f"/repos/{repo}/issues/{issue}/comments"):
        if comment["id"] <= question["comment_id"]:
            continue
        user = comment.get("user") or {}
        login = user.get("login") or ""
        body = (comment.get("body") or "").strip()
        if (
            body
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

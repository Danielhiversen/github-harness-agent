"""Generate and run the offline qualification cases from a development checkout."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from github_harness_agent.discussion_replay import FrozenGateway
from github_harness_agent.executor import PlainExecutor
from github_harness_agent.rebase import git
from github_harness_agent.replay_worker import run_case, usage_observer, write_result


REPO = "fixture/qualification"
BOT = "fixture[bot]"
BRANCH = "agent/fixture"
DATE = "2026-01-01T00:00:00Z"


def tool(name, **arguments):
    return {"id": name + arguments.get("path", "-1"), "function": {
        "name": name, "arguments": json.dumps(arguments),
    }}


def turn(*tools, content=None, role="coding"):
    return {"role": role, "tool_calls": tools, "content": content}


def edit(path, old, new):
    return turn(tool("edit_file", path=path, old_text=old, new_text=new))


def review_item(number, body, edited=None):
    return {
        "fullDatabaseId": str(number), "body": body, "author": {"login": "maintainer"},
        "state": "COMMENTED", "submittedAt": DATE, "lastEditedAt": edited,
    }


def inline_item(number, path, body, edited=None):
    return {
        "id": "thread-" + str(number), "path": path, "line": 1, "originalLine": 1,
        "isResolved": False, "isOutdated": False,
        "comments": connection([{
            "fullDatabaseId": str(number), "body": body, "author": {"login": "maintainer"},
            "state": "SUBMITTED", "publishedAt": DATE, "lastEditedAt": edited,
            "diffHunk": "@@ -1 +1 @@\n old", "pullRequestReview": review_item(7, ""),
        }]),
    }


def connection(nodes):
    return {"nodes": nodes, "pageInfo": {"hasNextPage": False, "endCursor": None}}


def view(sha, bodies, threads):
    def graph(field, nodes):
        return {"repository": {"pullRequest": {"state": "OPEN", "headRefOid": sha, field: connection(nodes)}}}

    return {
        "ReviewBodies": graph("reviews", bodies), "ReviewThreads": graph("reviewThreads", threads),
        "ReplyTarget": {"node": {"isResolved": False}},
    }


def revision(kind, number, body, edited=None):
    digest = hashlib.sha256(json.dumps([body, edited], separators=(",", ":")).encode()).hexdigest()
    return f"{kind}:{number}:{digest}"


def discussion(common, name, *, script, bodies=(), threads=(), expected, interrupt=False, changed=None):
    sha = common["base_sha"]
    pull = {
        "number": 3, "state": "open", "title": "Offline review fixture", "body": "",
        "head": {"ref": BRANCH, "sha": sha, "repo": {"full_name": REPO}},
        "base": {"ref": "main", "sha": sha, "repo": {"full_name": REPO}},
        "user": {"login": BOT},
    }
    frame = {"branch": BRANCH, "rest": {
        f"GET /repos/{REPO}/pulls/3": pull,
        f"GET /repos/{REPO}/collaborators/maintainer/permission": {"permission": "maintain"},
    }, "graphql": view(sha, bodies, threads)}
    later = {**frame, "advance_seconds": 60}
    switches = {}
    if changed is not None:
        later["graphql"] = view(sha, (), [changed])
        switches["1"] = {"graphql": later["graphql"]}
    return {"id": name, "lane": "discussion", "expected_dispositions": expected, "input": common | {
        "discussion": {
            "bot_login": BOT, "pull": 3,
            "start_time": datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp(),
            "config": {"mode": "canary", "checks": [[sys.executable, "-c", "pass"]]},
            "initial": {"author": BOT, "branch": BRANCH, "title": pull["title"], "body": "",
                        "stage": "watch", "base": "main", "base_sha": sha, "linked_issues": [],
                        "seen": [], "threads": [], "adopted_at": None, "allowed_ci_rounds": 0, "round": 0},
            "frames": [frame | {"interrupt_after_push": interrupt}, later | {"restart": interrupt},
                       later, later | {"restart": True}],
            "model_turns": script, "switch_views": switches,
        },
    }}


def generate(directory):
    directory.mkdir(parents=True)
    checkout = directory / "project"
    checkout.mkdir()
    git(checkout, "init", "-q", "-b", "main")
    (checkout / "retry.py").write_text("def should_retry(failure):\n    return failure < 1\n")
    (checkout / "test_retry.py").write_text(
        "import unittest\nfrom retry import should_retry\n\n"
        "class RetryTests(unittest.TestCase):\n    def test_first_attempt(self):\n"
        "        self.assertTrue(should_retry(0))\n"
    )
    (checkout / "first.txt").write_text("old first\n")
    (checkout / "second.txt").write_text("old second\n")
    git(checkout, "add", ".")
    git(checkout, "-c", "user.name=Frozen Fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "frozen task base", commit_date=DATE)
    sha = git(checkout, "rev-parse", "HEAD").decode().strip()
    git(checkout, "checkout", "-qb", BRANCH)
    (checkout / "human.txt").write_text("A contributor's independent change.\n")
    git(checkout, "add", "human.txt")
    git(checkout, "-c", "user.name=Fixture Contributor", "-c", "user.email=human@example.invalid",
        "commit", "-qm", "keep the contributor change", commit_date=DATE)
    contributor = git(checkout, "rev-parse", "HEAD").decode().strip()
    git(checkout, "checkout", "-q", "main")
    common = {"repository": REPO, "checkout": str(checkout.resolve()), "base_sha": sha,
              "checks": [[sys.executable, "-m", "unittest", "discover"]]}
    page = turn(tool("read_task_context", section="task", page=1))
    done = turn(content="Done")
    regression = (
        "import unittest\nfrom retry import should_retry\n\n"
        "class RetryRegression(unittest.TestCase):\n    def test_retry_after_first_failure(self):\n"
        "        self.assertTrue(should_retry(1))\n"
    )
    patch = {"id": "first-pr-bug", "lane": "patch", "input": common | {
        "title": "Retry once following a failure", "body": "`should_retry(1)` rejects the retry in retry.py:2.",
        "labels": ["bug"], "model_turns": [page, page, turn(
            tool("edit_file", path="retry.py", old_text="failure < 1", new_text="failure < 2"),
            tool("edit_file", path="test_retry_regression.py", new_text=regression),
        ), done],
    }}
    answer = {"id": "explanation", "lane": "answer", "input": common | {
        "instructions": "Why does retry.py:2 reject failure count one?", "model_turns": [
            turn(role="answer", content=json.dumps({"read": "retry.py", "start": 1})),
            turn(role="answer", content=json.dumps({"answer": "The retry predicate requires the failure count to be less than one.",
                                     "citations": [{"path": "retry.py", "start": 2, "end": 2,
                                                    "quote": "    return failure < 1"}]})),
        ],
    }}
    first = "Change first.txt to contain 'first updated'."
    second = "Change second.txt to contain 'second updated'."
    first_edit = edit("first.txt", "old first", "first updated")
    second_edit = edit("second.txt", "old second", "second updated")
    independent = discussion(common, "two-independent-inline-findings", threads=[
        inline_item(8, "first.txt", first), inline_item(9, "second.txt", second),
    ], script=[first_edit, done, second_edit, done], expected={
        revision("comment", 8, first): "addressed", revision("comment", 9, second): "addressed",
    })
    mixed = discussion(common, "mixed-review-push-recovery", bodies=[review_item(7, second)],
                       threads=[inline_item(8, "first.txt", first)], interrupt=True,
                       script=[first_edit, done, second_edit, done], expected={
                           revision("comment", 8, first): "addressed", revision("review", 7, second): "addressed",
                       })
    edited_at = "2026-01-01T00:15:00Z"
    revised = "Change first.txt to contain 'latest revision'."
    changed = discussion(common, "edit-during-execution", threads=[inline_item(8, "first.txt", first)],
                         changed=inline_item(8, "first.txt", revised, edited_at),
                         script=[first_edit, done, edit("first.txt", "old first", "latest revision"), done],
                         expected={revision("comment", 8, first): "superseded",
                                   revision("comment", 8, revised, edited_at): "addressed"})
    tagged_body = "@fixture " + first
    owned = discussion(common, "exact-mention-ownership-restart", threads=[inline_item(8, "first.txt", tagged_body)],
                       script=[edit("first.txt", "old first", "latest revision"), done], expected={
                           revision("comment", 8, tagged_body): "reserved",
                           revision("comment", 8, revised, edited_at): "addressed",
                       })
    mention_replay = owned["input"]["discussion"]
    mention_replay["config"]["mention_users"] = ["maintainer"]
    user = {"login": "maintainer", "type": "User"}
    mention_event = {"id": "mention-original", "type": "pull_request_review_comment", "payload": {
        "action": "created", "sender": user, "pull_request": {"number": 3},
        "comment": {"id": 8, "body": tagged_body, "user": user, "created_at": DATE,
                    "path": "first.txt", "line": 1},
    }}
    frames = mention_replay["frames"]
    frames[0]["events"] = [mention_event, mention_event]
    frames[1].update(restart=True, events=[mention_event, {**mention_event, "id": "mention-redelivered"}])
    for frame in frames:
        frame["pull_only"] = True
    for frame in frames[2:]:
        frame["graphql"] = view(sha, (), [inline_item(8, "first.txt", revised, edited_at)])
    owned["expected_mention_jobs"] = 1
    for case in (independent, mixed, changed, owned):
        case["expected_preserved_heads"] = [contributor]
    command = [sys.executable, str(Path(__file__).resolve()), "--adapter"]
    spec = {"timeout_seconds": 180, "commands": {"baseline": command, "candidate": command},
            "cases": [patch, answer, independent, mixed, changed, owned]}
    (directory / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")


def adapter():
    # This test-only runner executes only locally authored fixture scripts.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from test_executor import FixtureRunner

    case = json.load(sys.stdin)
    turns = case.get("discussion", case)["model_turns"]
    gateway = FrozenGateway(turns)
    usage = os.environ.get("HARNESS_REPLAY_USAGE_FILE")
    observer = usage_observer(Path(usage)) if usage else None
    with tempfile.TemporaryDirectory(prefix="qualification-fixture-") as work:
        executor = PlainExecutor(FixtureRunner(Path(work)), gateway)
        result = run_case(case, "plain", executor, observer)
    gateway.verify_consumed()
    write_result(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--adapter", action="store_true")
    args = parser.parse_args()
    if args.adapter:
        adapter()
    elif args.directory:
        generate(args.directory)
    else:
        parser.error("provide an output directory")

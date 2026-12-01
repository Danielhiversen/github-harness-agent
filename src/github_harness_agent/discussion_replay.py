"""Drive real controller jobs against frozen GitHub responses and a private Git mirror."""

import asyncio
import copy
import hmac
import json
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

import httpx

from .controller import Controller
from .github import GitHubError
from .publish import TargetMoved
from .providers import Completion
from .rebase import git
from .store import Store
from .webhooks import create_app


_COMMENT_MARKER = re.compile(r"<!-- github-harness-agent:[^<>]+ -->")


async def _deliver_events(store, config, repo, bot, events, pull):
    signing_key = b"frozen-replay-fixture"
    app = create_app(store, signing_key, {repo: config}, bot)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://replay.invalid") as client:
        for event in events:
            if "payload" not in event:
                store.receive(event["id"], event["type"], {"repository": {"full_name": repo}}, pull_wake=pull)
                continue
            payload = {"repository": {"full_name": repo}, **event["payload"]}
            body = json.dumps(payload).encode()
            response = await client.post("/webhook", content=body, headers={
                "x-hub-signature-256": "sha256=" + hmac.digest(signing_key, body, "sha256").hex(),
                "x-github-event": event["type"], "x-github-delivery": event["id"],
            })
            response.raise_for_status()


def _timestamp(discovered_at):
    if type(discovered_at) in (int, float):
        return discovered_at
    return datetime.fromisoformat(discovered_at).timestamp()


class FrozenGitHub:
    def __init__(self, mirror, bot_login):
        self.mirror = mirror
        self.bot_login = bot_login
        self.posts = []
        self.pushes = []
        self.reply_times = []
        self.frame = {}

    def advance(self, frame, now):
        self.frame = frame
        self.now = now
        self.interrupt_after_push = bool(frame.get("interrupt_after_push"))
        for name, sha in frame.get("refs", {}).items():
            git(self.mirror, "update-ref", "refs/heads/" + name, sha)

    def _head(self, branch):
        try:
            return git(self.mirror, "show-ref", "--hash", "--verify", "refs/heads/" + branch).decode().strip()
        except subprocess.CalledProcessError:
            raise GitHubError("Frozen ref does not exist", status=404) from None

    def rest(self, method, path, *, params=None, json=None):
        if method == "GET" and "/git/ref/heads/" in path:
            branch = unquote(path.split("/git/ref/heads/", 1)[1])
            return {"object": {"sha": self._head(branch)}}
        if method == "POST" and path.endswith("/git/refs"):
            git(self.mirror, "update-ref", json["ref"], json["sha"], "")
            return {"object": {"sha": json["sha"]}}
        if method == "POST" and (path.endswith("/comments") or path.endswith("/replies")):
            record = {"id": len(self.posts) + 1, "body": json["body"], "user": {"login": self.bot_login}}
            if parent := re.search(r"/comments/(\d+)/replies$", path):
                record["in_reply_to_id"] = int(parent[1])
            collection = re.sub(r"/(?:comments/[^/]+/replies)$", "/comments", path)
            self.posts.append((collection, record))
            self.reply_times.append(self.now)
            return copy.deepcopy(record)
        key = f"{method} {path}"
        if key not in self.frame.get("rest", {}):
            raise ValueError(f"No frozen REST response for {key}")
        response = copy.deepcopy(self.frame["rest"][key])
        if method == "GET" and isinstance(response, dict) and response.get("head", {}).get("ref"):
            response["head"]["sha"] = self._head(response["head"]["ref"])
        return response

    def paginate(self, path, *, params=None):
        return copy.deepcopy([
            *self.frame.get("pages", {}).get(path, ()),
            *(record for collection, record in self.posts if collection == path),
        ])

    def graphql(self, query, variables):
        name = re.search(r"\b(?:query|mutation)\s+(\w+)", query)
        key = name[1] if name else "anonymous"
        if variables.get("cursor"):
            key += ":" + variables["cursor"]
        elif variables.get("thread") and key + ":" + variables["thread"] in self.frame.get("graphql", {}):
            key += ":" + variables["thread"]
        if key not in self.frame.get("graphql", {}):
            raise ValueError(f"No frozen GraphQL response for {key}")
        response = copy.deepcopy(self.frame["graphql"][key])
        pull = (response.get("repository") or {}).get("pullRequest")
        if pull is not None and "branch" in self.frame:
            pull["headRefOid"] = self._head(self.frame["branch"])
        return response

    def fetch(self, repo, checkout, sha):
        git(checkout, "fetch", str(self.mirror), sha)

    def push(self, repo, checkout, branch, expected_head, commit, *, before_write=None, **kwargs):
        if before_write is not None:
            before_write()
        if self._head(branch) != expected_head:
            raise TargetMoved("Frozen branch head changed before push")
        git(self.mirror, "fetch", str(checkout), commit)
        git(self.mirror, "update-ref", "refs/heads/" + branch, commit, expected_head)
        self.pushes.append((branch, commit))
        if self.interrupt_after_push:
            self.interrupt_after_push = False
            raise TargetMoved("Frozen interruption after pushing")


class FrozenGateway:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.completed = 0
        self.on_turn = None

    def complete(self, *, role, messages, **options):
        turn = next(self.turns, None)
        if turn is None or turn["role"] != role or any(
            not any(fragment in (message.get("content") or "") for message in messages)
            for fragment in turn.get("contains", ())
        ):
            raise ValueError(f"Unexpected {role} exchange in frozen discussion")
        self.completed += 1
        if self.on_turn is not None:
            self.on_turn(self.completed)
        return Completion(
            turn.get("content"), tuple(turn.get("tool_calls", ())),
            "frozen", "scripted", role, turn.get("usage", {"input_tokens": 0, "output_tokens": 0}),
            configured_model="scripted",
        )

    def verify_consumed(self):
        if next(self.turns, None) is not None:
            raise ValueError("Frozen model script has unused turns")


def replay_discussion(case, backend, executor, observe=None):
    replay = case["discussion"]
    config = {**replay["config"], "backend": backend}
    bot = replay["bot_login"]
    now = float(replay["start_time"])
    after_restart = 0
    restarted = False

    class ReplayStore(Store):
        def observe_model(self, job, call, phase, role, provider, model, usage=None):
            nonlocal after_restart
            if restarted and phase == "start":
                after_restart += 1
            if observe is not None:
                observe(call, phase, role, provider, model, usage)
            return super().observe_model(job, call, phase, role, provider, model, usage)

    with tempfile.TemporaryDirectory(prefix="harness-discussion-") as directory:
        root = Path(directory)
        mirror = root / "repository.git"
        git(root, "clone", "--bare", "--no-local", str(Path(case["checkout"]).resolve()), str(mirror))
        db = root / "jobs.sqlite"
        store = ReplayStore(db, lambda: now)
        api = FrozenGitHub(mirror, bot)
        if isinstance(executor.gateway, FrozenGateway):
            def switch_view(turn):
                if view := replay.get("switch_views", {}).get(str(turn)):
                    api.advance({**api.frame, **view}, now)

            executor.gateway.on_turn = switch_view
        repo, pull = case["repository"], replay["pull"]
        initial = {**replay["initial"], "pull": pull}
        branch = "refs/heads/" + initial["branch"]
        origin = git(mirror, "rev-parse", branch).decode().strip()
        if not store.adopt_pull(repo, pull, initial, config.get("branch_prefix", "agent/")):
            raise ValueError("Could not adopt the frozen pull request")
        controller = Controller(store, api, executor, config, bot)
        for frame in replay["frames"]:
            now += frame.get("advance_seconds", 0)
            api.advance(frame, now)
            if frame.get("restart"):
                restarted = True
                store = ReplayStore(db, lambda: now)
                controller = Controller(store, api, executor, config, bot)
            events = list(frame.get("events", ()))
            if event := frame.get("event"):
                events.append(event)
            if events:
                asyncio.run(_deliver_events(store, config, repo, bot, events, pull))
            if job := store.claim(pull=(repo, pull) if frame.get("pull_only") else None):
                controller.run(job)

        with store.tx() as connection:
            row = connection.execute(
                "SELECT data FROM tasks WHERE repo=? AND kind='pull' AND issue=?", (repo, pull)
            ).fetchone()
            mention_jobs = connection.execute(
                """SELECT count(*) FROM tasks WHERE repo=? AND kind='mention'
                   AND json_extract(data,'$.mention.number')=?""", (repo, pull),
            ).fetchone()[0]
        data = json.loads(row["data"])
        outcomes = data.get("review_outcomes", {})
        head = git(mirror, "rev-parse", branch).decode().strip()
        pending_ages = [
            max(0, now - _timestamp(outcome["discovered_at"]))
            for outcome in outcomes.values()
            if outcome["status"] in {"pending", "blocked", "reserved"} and outcome.get("discovered_at")
        ]
        posted_ids = {record["id"] for _, record in api.posts}
        return {
            "dispositions": {key: outcome["status"] for key, outcome in outcomes.items()},
            "replied_revisions": [key for key, outcome in outcomes.items()
                                  if outcome.get("comment_id") in posted_ids],
            "replies": [marker for _, record in api.posts for marker in _COMMENT_MARKER.findall(record["body"])],
            "reply_artifacts": [{"path": path, "body": record["body"]} for path, record in api.posts],
            "model_calls_after_restart": after_restart,
            "oldest_pending_seconds": max(pending_ages, default=0),
            "reply_seconds": [at - replay["start_time"] for at in api.reply_times],
            "branch_history": git(mirror, "rev-list", head).decode().splitlines(),
            "origin": origin, "head": head,
            "patch": git(mirror, "diff", "--binary", origin, head).decode(errors="replace"),
            "duplicate_pushes": len(api.pushes) - len(set(api.pushes)),
            "mention_jobs": mention_jobs,
        }

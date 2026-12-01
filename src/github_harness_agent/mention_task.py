"""Run an authorized mention against its issue or the specific pull request head."""

from hashlib import sha256

from .first_pr import has_bug_label
from .github import GitHubError
from .intake import issue_ready
from .issue_clarification import post_once
from .mentions import has_mention, mention_users
from .publish import BranchUpdate, ClosedPull, PublishRequest, TargetMoved
from .rebase import TargetBase
from .store import LeaseLost


class MentionTask:
    def __init__(self, controller, job):
        self.api, self.store, self.cfg = (
            controller.api,
            controller.store,
            controller.config,
        )
        self.bot_login = controller.bot_login
        self.job = job
        self.repo = job["repo"]
        self.data = job["data"]
        self.mention = self.data["mention"]
        self.number = self.mention["number"]
        self.is_pull = self.mention["kind"] == "pull"
        self.key = sha256(self.data["delivery"].encode()).hexdigest()[:24]
        self.subject = self.authorize()
        self.data.update(
            stage="implement",
            title=self.subject["title"],
            body=self.subject.get("body") or "",
            bug_labeled=has_bug_label(
                self.subject.get("labels", ()), self.cfg.get("bug_label", "bug")
            ),
            base=self.cfg["base"],
            branch=f"{self.cfg.get('branch_prefix', 'agent/')}mention-{self.number}-{self.key}",
        )

    def read_subject(self):
        collection = "pulls" if self.is_pull else "issues"
        try:
            subject = self.api.rest(
                "GET", f"/repos/{self.repo}/{collection}/{self.number}"
            )
        except GitHubError as error:
            if error.status == 404:
                raise ClosedPull("Mentioned discussion is unavailable") from error
            raise
        if subject["state"] != "open" or (
            not self.is_pull and "pull_request" in subject
        ):
            raise ClosedPull("Mentioned discussion is closed or changed")
        return subject

    def authorize(self):
        self.store.check(self.job)
        if self.mention["actor"] not in mention_users(self.cfg) or not has_mention(
            self.mention["body"], self.bot_login
        ):
            self.store.save(self.job, "cancelled")
            raise LeaseLost("Mention authorization was withdrawn")
        subject = self.read_subject()
        source = self.mention["source"]
        identifier = self.mention["id"]
        paths = {
            "comment": f"issues/comments/{identifier}",
            "inline": f"pulls/comments/{identifier}",
            "review": f"pulls/{self.number}/reviews/{identifier}",
        }
        current = subject
        if source in paths:
            try:
                current = self.api.rest("GET", f"/repos/{self.repo}/{paths[source]}")
            except GitHubError as error:
                if error.status != 404:
                    raise
                current = {}
        if (
            current.get("body") != self.mention["body"]
            or ((current.get("user") or {}).get("login") or "").casefold()
            != self.mention["actor"]
        ):
            self.store.save(self.job, "cancelled")
            raise LeaseLost("Tagged message was edited, removed or changed owner")
        if not self.is_pull and not issue_ready(
            self.api, self.repo, subject, self.cfg.get("label")
        ):
            self.store.save(self.job, "queued", delay=60)
            raise LeaseLost("Mention is waiting for the issue's eligibility gates")
        return subject

    def pull_target(self):
        self.subject = self.read_subject()
        head = self.subject["head"]
        # The base repository exposes fork commits through the GitHub PR ref.
        current = TargetBase(self.repo, head["ref"], head["sha"])
        prepared = self.data.get("prepared")
        if prepared and head["sha"] == prepared["sha"]:
            # A push may have succeeded just before this worker lost its lease.
            original = TargetBase(**prepared["sync"]["target"])
            if original.ref == current.ref:
                return original
        return current

    def reply(self, journal, text, *, revision=None, before_post=None):
        tag = f"mention:{self.key}"

        def authorize_reply():
            self.authorize()
            if before_post:
                before_post()

        return post_once(
            self.api,
            journal,
            authorize_reply,
            self.repo,
            self.number,
            self.bot_login,
            f"{tag}:{revision}" if revision else tag,
            f"<!-- github-harness-agent:{tag} -->",
            text,
        )

    def publish_pull_change(self, publisher, journal, checkout, target, prepared):
        subject = self.authorize()
        head = subject["head"]
        source_repo = head.get("repo") or {}
        same_repository = (source_repo.get("full_name") or "").casefold() == self.repo.casefold()
        protected_branches = {
            self.cfg["base"],
            subject["base"]["ref"],
            source_repo.get("default_branch"),
        }
        if same_repository and head["ref"] not in protected_branches:
            publisher.advance(
                BranchUpdate(
                    self.repo,
                    target.ref,
                    target.sha,
                    checkout,
                    prepared["sha"],
                    pull=self.number,
                )
            )
            return target.ref

        # Keep the verified commit reachable for cherry-picking from a fork or default branch.
        def current_head():
            if self.pull_target() != target:
                raise TargetMoved("Mentioned pull request head changed")

        current_head()
        branch = f"{self.data['branch']}-{target.sha[:12]}"
        publisher.publish_branch(
            PublishRequest(
                self.repo,
                self.number,
                target.ref,
                target.sha,
                branch,
                checkout,
                prepared["sha"],
                self.data["title"],
                prepared["summary"],
                tuple(prepared["checks"]),
            ),
            before_write=current_head,
        )
        current_head()
        sha = prepared["sha"]
        self.reply(
            journal,
            f"Verified [change {sha[:12]}](https://github.com/{self.repo}/commit/{sha}) "
            f"against PR head `{target.sha[:12]}`. You can cherry-pick this commit.",
            revision=sha,
            before_post=current_head,
        )
        return branch

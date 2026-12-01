"""Run an authorized mention against its issue or the specific pull request head."""

from dataclasses import asdict
from hashlib import sha256

from .first_pr import has_bug_label
from .github import GitHubError
from .intake import adoptable_pull, issue_ready
from .issue_clarification import maintainer_answer, post_once
from .mentions import has_mention, mention_revision_matches, mention_users, same_issue_request
from .publish import BranchUpdate, ClosedPull, PublishRequest, StaleHead, TargetMoved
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
        self.duplicate_issue_pull = None
        self.duplicate_issue_closed = False
        self.issue_route_question = None
        self.issue_publication_pending = False
        self.key = sha256(self.data["delivery"].encode()).hexdigest()[:24]
        if self.data.get("mention_result"):
            return
        if not self.is_pull:
            self._recover_issue_watcher()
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
        if not self.is_pull and not self.data.get("issue_question"):
            self._select_issue_pull()

    @property
    def change_pull(self):
        return self.number if self.is_pull else (self.data.get("followup_pull") or {}).get("number")

    def _owned_followup(self, request, branch):
        if not adoptable_pull(request, self.repo, self.bot_login, branch):
            return False
        head = request["head"]
        return branch not in {
            self.cfg["base"], request["base"]["ref"], head["repo"].get("default_branch"),
        }

    def _select_issue_pull(self):
        prior = self.store.claim_issue_publication(self.job, self.number, reserve=False)
        if prior is None:
            self._clear_issue_pull()
            return
        if prior is False:
            self.issue_publication_pending = True
            return
        url = f"https://github.com/{self.repo}/pull/{prior}"
        try:
            current = self.api.rest("GET", f"/repos/{self.repo}/pulls/{prior}")
        except GitHubError as error:
            if error.status != 404:
                raise
            current = None
        known = self.store.issue_pull_requests(self.repo, self.number, prior)
        duplicate = same_issue_request(
            known, self.data["title"], self.mention["body"],
            self.data.get("issue_clarifications", []), self.bot_login,
        )
        if current and current["state"] == "closed":
            if duplicate and (current.get("merged") is True or current.get("merged_at")):
                self._clear_issue_pull()
                self.duplicate_issue_pull = prior
                self.duplicate_issue_closed = True
                return
            if current.get("merged") is not False and not current.get("merged_at"):
                self._clear_issue_pull()
                self.issue_route_question = (
                    f"[Pull request #{prior}]({url}) is closed and I cannot confirm whether it merged. "
                    "Can you confirm whether this work is still needed?"
                )
                return
            self.store.retire_closed_issue_pull(self.job, self.number, prior)
            self._clear_issue_pull()
            return
        branches = {row["branch"] for kind, row in known if row.get("branch") and
                    (kind != "mention" or row.get("last_commit"))}
        if len(branches) != 1 or current is None or not self._owned_followup(current, next(iter(branches))):
            self._clear_issue_pull()
            self.issue_route_question = (
                f"This issue is linked to [pull request #{prior}]({url}). "
                "Can you confirm the bot-owned pull request and branch for this change?"
            )
            return
        branch = next(iter(branches))
        if duplicate:
            self.data.update(followup_pull={"number": prior, "branch": branch}, pull=prior, branch=branch)
            self.duplicate_issue_pull = prior
        elif not self.store.bind_issue_followup(self.job, prior, branch):
            self.issue_publication_pending = True

    def _clear_issue_pull(self):
        if self.data.pop("followup_pull", None):
            # Evidence tied to the old target is ineligible for a new branch.
            for key in ("prepared", "draft_checkpoints", "pending_answer"):
                self.data.pop(key, None)
        self.data.pop("pull", None)

    def change_subject(self):
        if self.is_pull:
            return self.read_subject()
        route = self.data["followup_pull"]
        try:
            current = self.api.rest("GET", f"/repos/{self.repo}/pulls/{route['number']}")
        except GitHubError as error:
            if error.status == 404:
                raise TargetMoved("The issue's pull request became unavailable") from error
            raise
        if not self._owned_followup(current, route["branch"]):
            raise TargetMoved("The issue's pull request changed its verified branch or owner")
        return current

    def issue_watcher(self, pull, branch, target, prepared):
        return {
            "stage": "watch", "pull": pull, "branch": branch,
            "author": self.bot_login.casefold(), "mention_issue": self.number,
            "base": target.ref, "base_sha": target.sha,
            "title": self.data["title"], "body": self.data["body"],
            "linked_issues": [self.number], "round": 0, "seen": [], "threads": [],
            "last_commit": prepared["sha"], "last_target": asdict(target),
            "last_checks": prepared["checks"],
        }

    def _recover_issue_watcher(self):
        prepared = self.data.get("prepared") or {}
        target_data = (prepared.get("sync") or {}).get("target")
        branch = self.data.get("branch")
        if not target_data or not branch:
            return
        target = TargetBase(**target_data)
        entry = self.data.get("github_operations", {}).get(f"pull:{self.repo}:{branch}:{target.ref}")
        if not entry:
            return

        # A GitHub POST may have succeeded before the worker saved its result.
        # Reconcile a proven publication even if authority for fresh writes is gone.
        owner, _, _ = self.repo.partition("/")
        prior_number = (entry.get("result") or {}).get("number")
        matches = [
            row for row in self.api.paginate(f"/repos/{self.repo}/pulls", params={
                "state": "all", "head": f"{owner}:{branch}", "base": target.ref,
            })
            if adoptable_pull(row, self.repo, self.bot_login, branch)
            and (row["number"] == prior_number if prior_number else row["head"]["sha"] == prepared["sha"])
        ]
        if len(matches) == 1 and self.store.claim_issue_publication(self.job, self.number) is None:
            number = matches[0]["number"]
            self.store.record_issue_publication(
                self.job, self.number, number, watcher=self.issue_watcher(number, branch, target, prepared),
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
        current_revision = None
        if source in {"comment", "inline"}:
            current_revision = current.get("updated_at") or current.get("created_at")
        if (
            not mention_revision_matches(self.mention, {
                "body": current.get("body"), "revision_at": current_revision,
            })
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
        subject = self.change_subject()
        if self.is_pull:
            self.subject = subject
        head = subject["head"]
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
        legacy_tag = f"mention:{self.key}"
        legacy_key = (legacy_tag if revision and revision.startswith("question-")
                      else f"{legacy_tag}:{revision}" if revision else legacy_tag)
        tag = f"mention-reply:{self.key}"
        if revision:
            tag += f":{revision}"
        root = _inline_root(self.mention)
        path = f"/repos/{self.repo}/pulls/{self.number}/comments" if root else None
        source = self.mention["source"]
        if source in {"comment", "review"}:
            anchor = (
                f"#issuecomment-{self.mention['id']}" if source == "comment"
                else f"#pullrequestreview-{self.mention['id']}"
            )
            section = "pull" if self.is_pull else "issues"
            text += f"\n\n[Original request](https://github.com/{self.repo}/{section}/{self.number}{anchor})"

        def authorize_reply():
            self.authorize()
            if before_post:
                before_post()

        if legacy := journal.get(legacy_key):
            marker = f"<!-- github-harness-agent:{legacy_tag} -->"
            intent = legacy["intent"]
            return post_once(
                self.api, journal, authorize_reply, self.repo, self.number, self.bot_login,
                legacy_key, marker, intent["body"].removesuffix(f"\n\n{marker}"),
                path=intent["path"], post_path=intent["path"],
            )
        return post_once(
            self.api,
            journal,
            authorize_reply,
            self.repo,
            self.number,
            self.bot_login,
            tag,
            f"<!-- github-harness-agent:{tag} -->",
            text,
            path=path,
            post_path=f"{path}/{root}/replies" if root else None,
        )

    def finish_publication(self, journal):
        result = self.data["mention_result"]
        if result.get("watcher"):
            self.store.record_issue_publication(
                self.job, self.number, result["pull"], watcher=result["watcher"],
            )
        if result.get("followup"):
            self.store.record_issue_followup(
                self.job, result["pull"], result["previous_head"], result["sha"], result["checks"],
            )
        expected = result.get("proposal_head")

        def current_proposal():
            if expected and self.read_subject()["head"]["sha"] != expected:
                raise TargetMoved("Mentioned pull request head changed")
            if result.get("duplicate"):
                self.change_subject()

        try:
            result["reply_id"] = self.reply(
                journal, result["text"], revision=result["revision"], before_post=current_proposal,
            )
        except TargetMoved:
            self.data.pop("mention_result")
            self.data["stage"] = "implement"
            raise
        self.data.update(stage="complete", last_commit=result.get("sha"))
        self.store.save(self.job, "complete")

    def publish_pull_change(self, publisher, journal, checkout, target, prepared):
        self.authorize()
        subject = self.change_subject()
        head = subject["head"]
        source_repo = head.get("repo") or {}
        same_repository = (source_repo.get("full_name") or "").casefold() == self.repo.casefold()
        protected_branches = {
            self.cfg["base"],
            subject["base"]["ref"],
            source_repo.get("default_branch"),
        }
        if same_repository and head["ref"] not in protected_branches:
            def current_followup():
                self.authorize()
                self.change_subject()

            try:
                publisher.advance(
                    BranchUpdate(self.repo, target.ref, target.sha, checkout, prepared["sha"], pull=self.change_pull),
                    before_write=current_followup if not self.is_pull else None,
                )
            except StaleHead as error:
                raise TargetMoved("Mentioned pull request head changed") from error
            except ClosedPull as error:
                if self.is_pull:
                    raise
                raise TargetMoved("The issue's pull request closed before publication") from error
            return target.ref

        if not self.is_pull:
            raise TargetMoved("The issue's pull request no longer accepts updates")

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
        return branch


def _inline_root(mention):
    if mention["source"] == "inline":
        return mention.get("in_reply_to_id") or mention["id"]
    return None


def refresh_waiting_mentions(api, store, repo, config, bot_login):
    pending = store.waiting_mentions(repo)
    for row in pending:
        mention = row["data"]["mention"]
        number = mention["number"]
        root = _inline_root(mention)
        question = row["data"]["issue_question"]
        if mention["actor"] not in mention_users(config):
            store.cancel(repo, row["issue"], kind="mention")
            continue
        require_reference = sum(
            other["data"]["mention"]["number"] == number
            and _inline_root(other["data"]["mention"]) == root
            and other["data"]["mention"]["actor"] == mention["actor"]
            for other in pending
        ) > 1
        source = "inline" if root else "comment"
        path = f"/repos/{repo}/pulls/{number}/comments" if root else None
        answer = maintainer_answer(
            api, repo, number, question, bot_login,
            lambda api, repo, login: login.casefold() == mention["actor"],
            path=path,
            matches=lambda comment: (
                (root is None or comment.get("in_reply_to_id") == root)
                and (
                    not require_reference or
                    f"{'discussion_r' if root else 'issuecomment-'}{question['comment_id']}"
                    in (comment.get("body") or "")
                )
            ),
            reserved=lambda identifier, body, revision: store.owns_mention_revision(
                repo, source, identifier, body, revision,
            ),
        )
        if answer:
            store.resume_mention(row, answer)

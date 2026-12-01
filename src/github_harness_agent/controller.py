"""Run one leased implementation or review pass and checkpoint external writes."""

import base64
import dataclasses
import hashlib
import json
import logging
import subprocess
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from .activity import EMPTY_ATTEMPTS_BEFORE_FOCUSED_RETRY
from .answers import (
    AlreadySatisfied,
    AnswerBudgetExhausted,
    MIXED_ANSWER_REQUESTS,
    exact_line_request,
    prove_exact_line,
    requests_answer,
    requests_change_and_answer,
)
from .check_artifacts import check_label
from .checkpoint import DraftCheckpoint, SolverRecovery
from .ci import CI_BATCH_SIZE, format_ci_feedback, read_ci_report
from .executor import (
    AttemptRejected,
    ExecutionError,
    GroupProofMissing,
    Limits,
    LimitExceeded,
    NeedsClarification,
    ReviewRoundExhausted,
    TaskSnapshot,
    _ProtectedPatchError,
    is_review_round_record,
)
from .intake import adoptable_pull, eligible, maintainer
from .harness2_adapter import base_guidance
from .issue_context import issue_source_context
from .issue_clarification import post_once, post_question
from .mention_context import build_mention_context
from .mention_task import MentionTask
from .mentions import codex_request, same_issue_request
from .publish import (
    BranchUpdate,
    ClosedPull,
    Journal,
    Publisher,
    PublishRequest,
    StaleHead,
    TargetMoved,
)
from .providers import CODEX_ROUTE, MODEL_ID, PUBLIC_ALIASES
from .rebase import (
    BOT_IDENTITY,
    RebaseConflict,
    TargetBase,
    branch_parent,
    git,
    transplant_patch,
)
from .review_recovery import plan_recovery
from .review_groups import configured_groups, select_group
from .review_grounding import changed_review_paths, ground_review_change, named_regression_witness, review_source
from .review_followup import bind_answers, clarification_location, question_reference, question_root
from .reviews import (
    ReviewItem,
    collect_reviews,
    map_feedback,
    recover_legacy_review_reply,
    reply_to_review,
)
from .first_pr import (
    FIRST_PR_REGRESSION_INSTRUCTIONS,
    append_verified_sections,
    pull_summary,
    reproducible_bug,
    verified_line_summary,
)
from .test_updates import (
    authorized_regression_request,
    authorized_test_update,
    first_pr_test_runner,
    requests_new_tests,
    validation_label,
)
from .store import LeaseLost
from .worker import DockerRunner
from .task_context import build_task_context, github_history, review_source_context


class _ReviewChanged(RuntimeError):
    """The selected review revision is no longer actionable."""


def _log_candidate_rejection(job, error, parent):
    cause = error.__cause__ or error
    candidate = error.candidate
    provider = getattr(candidate, "route", None)
    model = getattr(candidate, "configured_model", None)
    if provider not in PUBLIC_ALIASES and provider != CODEX_ROUTE:
        provider = model = None
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        model = None
    checks = getattr(cause, "checks", ())
    failed_checks = [
        f"{index}:{check_label(check.command, ()) or 'configured-check'}:{check.returncode}"
        for index, check in enumerate(checks, 1)
        if check.returncode
    ][:16]
    if isinstance(error, ReviewRoundExhausted):
        reason = "review_round_exhausted"
    elif error.empty_patch:
        reason = "empty_patch"
    elif failed_checks:
        reason = "verification_failed"
    else:
        reason = type(cause).__name__
    logging.getLogger(__name__).info(
        "candidate_rejected repo=%s kind=%s job=%s pull=%s generation=%s attempt=%s "
        "base=%.12s reason=%s provider=%s model=%s model_calls=%s failed_checks=%s",
        job["repo"], job["kind"], job["issue"], job["data"].get("pull"),
        job["generation"], job["attempts"] + 1, parent, reason, provider or "-",
        model or "-", len(error.route_trace), ",".join(failed_checks) or "-",
    )


def prepare_commit(path, parent, patch, issue, identity=BOT_IDENTITY, *, adopted=False):
    # Stage patch directly in the index. No checked-out project code runs here.
    git(path, "read-tree", parent)
    git(path, "apply", "--cached", "--binary", "-", data=patch)
    tree = git(path, "write-tree").decode().strip()
    return (
        git(
            path,
            "-c",
            f"user.name={identity[0]}",
            "-c",
            f"user.email={identity[1]}",
            "commit-tree",
            tree,
            "-p",
            parent,
            "-m",
            f"Address review feedback on PR #{issue}"
            if adopted
            else f"Address issue #{issue}",
        )
        .decode()
        .strip()
    )


def verified_commit(
    path,
    parent,
    patch,
    issue,
    checks,
    origin,
    target,
    identity,
    previous_base,
    *,
    adopted=False,
):
    sha = prepare_commit(path, parent, patch, issue, identity, adopted=adopted)
    return {
        "patch": base64.b64encode(patch).decode(),
        "sha": sha,
        "object": base64.b64encode(git(path, "cat-file", "commit", sha)).decode(),
        "checks": [
            validation_label(check.command) + f" (exit {check.returncode})" for check in checks
        ],
        "review_regression_test": named_regression_witness(checks),
        "digest": hashlib.sha256(patch).hexdigest(),
        "sync": {
            "target": dataclasses.asdict(target),
            "origin": origin,
            "parent": parent,
            "identity": list(identity),
            "previous_base": dataclasses.asdict(previous_base)
            if previous_base
            else None,
        },
    }


def acknowledge_feedback(data, item):
    if item.key not in data["seen"]:
        data["seen"].append(item.key)
    if item.thread and item.thread not in data["threads"]:
        data["threads"].append(item.thread)


def forget_review_question(data, source):
    questions = data.get("review_questions", {})
    for key, entry in tuple(questions.items()):
        if key == source or question_root(key, entry) == source:
            del questions[key]


def retire_review_continuations(data, source, status, reason):
    forget_review_question(data, source)
    outcomes = data.get("review_outcomes", {})
    selected = [
        key for key, related in outcomes.items()
        if related.get("original_review") == source and related.get("status") in {"pending", "blocked", "clarification"}
    ]
    for key in selected:
        for member in (key, *outcomes[key].get("related_keys", ())):
            outcomes.setdefault(member, {}).update(status=status, reason=reason)
            if member not in data["seen"]:
                data["seen"].append(member)


def remember_review_batch(data, batch, active=()):
    outcomes = data.setdefault("review_outcomes", {})
    current_sources = {}
    handled = {item.key for item in batch.handled}
    for item in (*batch.items, *batch.handled):
        entry = outcomes.setdefault(item.key, {})
        entry.update(
            source_id=item.source_id, source_key=item.source_key, thread=item.thread,
            revision=item.revision, owner=item.owner, path=item.path, line=item.line,
            related_keys=list(item.related_keys), original_review=item.clarifies,
        )
        if item.source_key:
            current_sources[item.source_key.rsplit(":", 1)[0]] = item.source_key
        entry.setdefault("discovered_at", item.revision_at)
        if item.key in handled and item.key not in active:
            entry.update(status=item.disposition, reason=item.reason)
            if item.disposition not in {"context", "reserved"}:
                acknowledge_feedback(data, item)
                retire_review_continuations(data, item.key, item.disposition, item.reason)
            elif item.disposition == "reserved":
                retire_review_continuations(data, item.key, "withdrawn", item.reason)
        else:
            entry.setdefault("status", "pending")
            if entry.get("status") == "clarification" and item.key in data["seen"]:
                entry.update(status="pending", reason="the previous clarification no longer applies")
                data["seen"].remove(item.key)
    for key, entry in outcomes.items():
        source = entry.get("source_key")
        if (
            source and entry.get("status") in {"pending", "blocked", "clarification", "context"}
            and (replacement := current_sources.get(source.rsplit(":", 1)[0])) and replacement != source
        ):
            entry.update(status="superseded", reason="GitHub source was edited", replacement_key=replacement)
            retire_review_continuations(data, key, "superseded", entry["reason"])


def pending_review_items(data, batch):
    outcomes = data.get("review_outcomes", {})
    changed_paths = set(data.get("last_review_paths", ()))
    return tuple(
        item for item in batch.items
        if (entry := outcomes.get(item.key, {})).get("status") != "blocked"
        or (entry.get("head") != batch.head and (
            data.get("last_commit") != batch.head or item.path in changed_paths
        ))
    )


def block_review_finding(data, key, head, progress, reason):
    entry = data.setdefault("review_outcomes", {}).setdefault(key, {})
    entry.update(
        status="blocked", head=head, progress=progress, reason=reason,
    )
    if draft := data.get("draft_checkpoints"):
        entry["draft"] = draft
    selected = next((item for item in data.get("feedback", ()) if item["key"] == key), {})
    if original := selected.get("clarifies"):
        data["review_outcomes"].setdefault(original, {}).update(
            response_key=key, continuation_status="blocked",
        )
    data["stage"] = "watch"
    for name in ("draft_checkpoints", "active_review_key", "finding_progress",
                 "model_attempt_failures", "prior_model_attempt_failures"):
        data.pop(name, None)


def review_change_evidence(patch, budget=4000):
    """Retain bounded file/hunk locations from the verified patch."""
    evidence = []
    for line in patch.splitlines():
        if not line.startswith((b"diff --git ", b"@@ ", b"Binary files ")):
            continue
        snippet = line[:max(0, budget - 1)].decode("utf-8", errors="ignore")
        if not snippet:
            break
        evidence.append(snippet)
        budget -= len(snippet.encode("utf-8")) + 1
        if budget <= 1:
            break
    return evidence


def review_commit_survives(api, repo, commit, head, paths):
    """Check that the verified commit and its edited files are still present."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        git(path, "init", "-q", "--template=")
        api.fetch(repo, path, head)
        try:
            git(path, "merge-base", "--is-ancestor", commit, head)
            if not paths:
                _, *parents = git(path, "rev-list", "--parents", "-n", "1", commit).decode().split()
                if len(parents) != 1:
                    return False
                paths = changed_review_paths(path, parents[0], commit)
                if not paths:
                    return False
            git(path, "--literal-pathspecs", "diff", "--quiet", commit, head, "--", *paths)
        except subprocess.CalledProcessError:
            return False
    return True


def draft_scope(job, stage, origin, target, config):
    data = job["data"]
    reviews = (
        sorted(item["key"] for item in data.get("feedback", ()))
        if stage == "repair"
        else []
    )
    ci_keys = (
        sorted(item["key"] for item in data.get("ci_feedback", ()))
        if stage == "repair"
        else []
    )
    owner = ("pull", data["pull"]) if stage == "repair" else (job["kind"], job["issue"])
    identity = [
        job["repo"],
        owner,
        stage,
        origin,
        target.repo,
        target.ref,
        reviews,
        ci_keys,
        (data["title"], data["body"]) if stage == "implement" else (),
        config.get("reviewed_guidance", ""),
        config.get("protected_paths", ()),
        config.get("checks", ()),
    ]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest(), reviews


def base_draft(parent, patch, config):
    if config.get("backend", "plain") == "plain":
        return DraftCheckpoint("plain/coding", parent, patch)
    return DraftCheckpoint(
        "harness2/base", parent, patch, guidance=base_guidance(config.get("reviewed_guidance", ""))
    )


def prepared_draft(seed, scope, config):
    draft = base_draft(seed["parent"], base64.b64decode(seed["patch"], validate=True), config)
    return {
        **{name: value for name, value in seed.items() if name != "patch"},
        "scope": scope,
        "drafts": {draft.key: draft.to_data()},
    }


def restore_drafts(api, checkout, repo, origin, parent, scope, envelope):
    if envelope.get("scope") != scope:
        return {}
    try:
        old_parent = envelope["parent"]
        drafts = {
            key: DraftCheckpoint.from_data(value)
            for key, value in envelope["drafts"].items()
        }
        if envelope["head"] != origin or any(
            key != draft.key or draft.base_sha != old_parent
            for key, draft in drafts.items()
        ):
            raise ValueError("inconsistent draft metadata")
        if old_parent == parent or not drafts:
            return drafts
        old_target = TargetBase(**envelope["target"])
        old_base = (
            TargetBase(**envelope["previous_base"])
            if envelope.get("previous_base")
            else None
        )
        recreated = branch_parent(
            api,
            checkout,
            repo,
            origin,
            old_target,
            tuple(envelope["identity"]),
            old_base,
        )
        if recreated != old_parent:
            raise RebaseConflict("could not reproduce the saved draft checkout")
        try:
            return {
                key: dataclasses.replace(
                    draft,
                    base_sha=parent,
                    patch=transplant_patch(checkout, parent, draft.patch),
                    progress=(),
                    seed_patch_digest=None,
                )
                for key, draft in drafts.items()
            }
        except RebaseConflict as error:
            raise RebaseConflict(
                "saved draft conflicts with the current target base"
            ) from error
        finally:
            git(checkout, "checkout", "--detach", "--force", parent)
    except (KeyError, TypeError, ValueError) as error:
        raise RebaseConflict("saved draft metadata could not be recovered") from error


def restore_solver_recovery(envelope, scope, head, parent):
    if (envelope.get("scope"), envelope.get("head"), envelope.get("parent")) != (
        scope,
        head,
        parent,
    ):
        return None
    try:
        return SolverRecovery.from_data(envelope.get("solver_recovery"))
    except ValueError:
        # Invalid optional counters must never retire a valid independent draft.
        return None


_PRIVATE_RECOVERY_KEYS = {"alternate", "test_seed", "red_witness", "tradeoff", "counterexample"}


def _retired_draft_envelope(envelope):
    recovery = envelope.get("solver_recovery")
    if not isinstance(recovery, dict) or _PRIVATE_RECOVERY_KEYS.isdisjoint(recovery):
        return envelope
    retired = dict(envelope)
    retired.pop("solver_recovery")
    if recovery.get("goals"):
        retired["solver_recovery"] = {
            key: value for key, value in recovery.items() if key not in _PRIVATE_RECOVERY_KEYS
        }
    return retired


def _retire_drafts(data):
    envelope = data.pop("draft_checkpoints", None)
    # Legacy checkpoints may have an empty drafts mapping and still fence a review.
    if envelope is not None and (
        envelope.get("drafts") or "solver_recovery" not in envelope
    ):
        data["retired_draft_checkpoints"] = _retired_draft_envelope(envelope)
        return True
    return False


def _resume_review_items(data, batch):
    """Reconcile the leased request with the current review and any saved draft."""
    key = data.get("active_review_key")
    envelope = data.get("draft_checkpoints") or {}
    recovery = envelope.get("solver_recovery") or {}
    has_draft = bool(envelope.get("drafts")) or not _PRIVATE_RECOVERY_KEYS.isdisjoint(recovery)
    previous_items = data.get("feedback", ())
    if not key and has_draft and len(previous_items) == 1:
        key = previous_items[0]["key"]
    ready = pending_review_items(data, batch)
    if group := data.get("active_group"):
        members = group["selectors"]
        current = tuple(item for item in ready if item.key in members)
        if len(current) == len(members):
            return current
        data.setdefault("split_groups", {})[group["name"]] = members
        data.pop("active_group")
        return current[:1]
    if not key:
        return ready
    current = batch.current(key, include_context=has_draft)
    previous = next((item for item in previous_items if item["key"] == key), {})
    parent = previous.get("thread")
    sibling = next((
        item for item in ready if item.parent_review
        and item.parent_review == parent and not item.outdated
    ), None)
    if sibling:
        if not has_draft:
            current = sibling
    data["deferred_review_keys"] = [item.key for item in ready if item != current]
    if current:
        data["active_review_key"] = current.key
    return (current,) if current else ()


class Controller:
    def __init__(self, store, api, executor, config, bot_login):
        self.store, self.api, self.executor = store, api, executor
        self.config, self.bot_login = config, bot_login

    def run(self, job):
        try:
            self._run(job)
        except TargetMoved:
            self.store.save(job, "queued", delay=5)
        except RebaseConflict as error:
            job["data"]["pause_reason"] = str(error)
            self.store.save(job, "paused")
        except ClosedPull:
            self.store.save(job, "cancelled" if job.get("kind") == "mention" else "complete")

    def _run(self, job):
        data = job["data"]
        repo, issue = job["repo"], job["issue"]
        api, store, cfg = self.api, self.store, self.config
        mention = MentionTask(self, job) if job.get("kind") == "mention" else None
        codex_text = codex_request(mention.mention["body"], self.bot_login) if mention else None
        if mention:
            issue = mention.number
        mention_pull = mention.change_pull if mention else None
        pull_number = mention_pull or data.get("pull")
        pull_checks = cfg.get("pull_checks", {}).get(str(pull_number), [])
        groups = configured_groups(cfg.get("review_groups", {}).get(str(pull_number), {}), pull_checks)

        def split_group(reason):
            group = data.pop("active_group")
            data.setdefault("split_groups", {})[group["name"]] = group["selectors"]
            for key in group["selectors"]:
                data.setdefault("review_outcomes", {}).setdefault(key, {})["group_split_reason"] = reason
            for name in ("prepared", "draft_checkpoints", "active_review_key", "model_attempt_failures",
                         "prior_model_attempt_failures", "finding_progress"):
                data.pop(name, None)
            data["stage"] = "watch"
            store.save(job, "queued")
        if pull_checks:
            if not isinstance(pull_checks, list) or not all(
                isinstance(cmd, list)
                and cmd
                and all(isinstance(arg, str) and arg for arg in cmd)
                for cmd in pull_checks
            ):
                raise ValueError(
                    "Each pull check must be a nonempty command argument list"
                )
            cfg = {**cfg, "checks": [*cfg["checks"], *pull_checks]}
        adopted = job.get("kind") == "pull"
        label = cfg.get("label")
        branch = (
            data.get("branch") or cfg.get("branch_prefix", "agent/") + f"issue-{issue}"
        )

        def read_pull():
            result = api.rest("GET", f"/repos/{repo}/pulls/{data['pull']}")
            if result["state"] != "open":
                raise ClosedPull("pull request is closed")
            if adopted and not adoptable_pull(result, repo, self.bot_login, branch):
                raise ClosedPull(
                    "pull request no longer matches its adopted branch and author"
                )
            return result

        def authorize():
            store.check(job)
            if mention:
                mention.authorize()
            elif adopted:
                read_pull()
                for source_issue in data.get("assignment_issues", ()):
                    current = api.rest("GET", f"/repos/{repo}/issues/{source_issue}")
                    if not eligible(
                        api, repo, current, cfg.get("assignee") or self.bot_login, label
                    ):
                        store.cancel(repo, issue, kind="pull")
                        raise LeaseLost("Originating issue is no longer assigned")
            else:
                current = api.rest("GET", f"/repos/{repo}/issues/{issue}")
                if not eligible(api, repo, current, cfg.get("assignee") or self.bot_login, label):
                    store.cancel(repo, issue)
                    raise LeaseLost()
                if store.refresh_issue(repo, issue, current, bug_label=cfg.get("bug_label", "bug")):
                    raise LeaseLost("Issue requirements changed; refreshed work is queued")
            store.check(job)

        def cancelled():
            try:
                store.check(job)
            except LeaseLost:
                return True
            return False

        def request_text():
            if stage == "repair":
                return data["feedback"][0]["body"] if data.get("feedback") else ""
            if mention:
                return mention.mention["body"]
            return f"{data['title']}\n{data['body']}"

        journal = Journal(data, lambda: store.save(job))
        if mention and data.get("mention_result"):
            mention.finish_publication(journal)
            return
        if data.get("stage") in {"reply", "question"}:
            store.check(job)
        else:
            authorize()
        publisher = Publisher(api, journal, authorize)

        def deliver_answer():
            answer = data["pending_answer"]
            if cfg.get("mode", "shadow") == "shadow":
                data["last_answer"] = data.pop("pending_answer")
                store.save(job, "shadow_complete")
                return

            def current_answer():
                authorize()
                current = mention.pull_target() if mention_pull else publisher.target(repo, data["base"])
                if current.sha != answer["head"]:
                    data.pop("pending_answer", None)
                    store.save(job)
                    raise TargetMoved("The source cited in the answer changed before publication")

            if mention:
                comment = mention.reply(journal, answer["text"], revision=answer["key"], before_post=current_answer)
            else:
                key = "answer:" + answer["key"]
                comment = post_once(api, journal, current_answer, repo, issue, self.bot_login, key,
                                    f"<!-- github-harness-agent:{key} -->", answer["text"])
            answer["comment_id"] = comment
            data["last_answer"] = data.pop("pending_answer")
            data["stage"] = "complete"
            store.save(job, "complete")

        def record_answer(answer, requested, head, *, disposition="answered"):
            body = answer.render(repo)
            authorize()
            if stage == "repair":
                item = data["feedback"][0]
                try:
                    require_current_review((item,), head)
                except (StaleHead, _ReviewChanged):
                    data["stage"] = "watch"
                    store.save(job, "queued")
                    return
                outcome = data.setdefault("review_outcomes", {}).setdefault(item["key"], {})
                for key in ("question", "commit", "checks", "changes", "behavior", "paths"):
                    outcome.pop(key, None)
                outcome.update(status=disposition, answer=body, head=head)
                data["stage"] = "reply"
                store.save(job, "shadow_complete" if cfg.get("mode", "shadow") == "shadow" else "queued")
            else:
                key = hashlib.sha256((head + "\0" + requested).encode()).hexdigest()
                data["pending_answer"] = {"text": body, "key": key, "head": head, "status": disposition}
                store.save(job)
                deliver_answer()

        if data.get("pending_answer"):
            deliver_answer()
            return

        def wait_for_issue_answer():
            authorize()
            question = data["issue_question"]
            if cfg.get("mode", "shadow") == "shadow":
                store.save(job, "shadow_complete")
                return
            if mention:
                question["comment_id"] = mention.reply(
                    journal, question["text"] + "\n\nReply here with your answer.",
                    revision=f"question-{question['key']}",
                )
                store.save(job, "waiting")
                return
            question["comment_id"] = post_question(
                api, journal, authorize, repo, issue, question, self.bot_login
            )
            store.save(job, "waiting")

        if data.get("issue_question"):
            wait_for_issue_answer()
            return
        if mention and mention.issue_publication_pending:
            store.save(job, "queued", delay=45)
            return
        if mention and mention.issue_route_question:
            data["issue_question"] = {"key": uuid4().hex, "text": mention.issue_route_question}
            store.save(job)
            wait_for_issue_answer()
            return
        if mention and (previous := mention.duplicate_issue_pull):
            pull_label = "closed pull request" if mention.duplicate_issue_closed else "pull request"
            data.update(stage="mention_reply", pull=previous, mention_result={
                "text": f"This request was previously associated with [{pull_label} #{previous}]"
                f"(https://github.com/{repo}/pull/{previous}).",
                "revision": f"existing-pull-{previous}",
                "duplicate": not mention.duplicate_issue_closed,
            })
            if cfg.get("mode", "shadow") == "shadow":
                store.save(job, "shadow_complete")
            else:
                store.save(job)
                mention.finish_publication(journal)
            return
        stage = data["stage"]
        resumed_repair = stage == "repair"
        if adopted and (stage == "implement" or data["pull"] != issue):
            raise ValueError("adopted jobs can only review their existing pull request")
        if not mention and not adopted and stage == "implement":
            prior = store.claim_issue_publication(job, issue, reserve=False)
            if prior is False:
                store.save(job, "queued", delay=45)
                return
            if type(prior) is int:
                records = store.issue_pull_requests(repo, issue, prior)
                if same_issue_request(
                    records, data["title"], data["body"], data.get("issue_clarifications", []), self.bot_login,
                ):
                    current = api.rest("GET", f"/repos/{repo}/pulls/{prior}")
                    if any(
                        record.get("branch") and adoptable_pull(current, repo, self.bot_login, record["branch"])
                        for _, record in records
                    ):
                        store.save(job, "superseded")
                        return
        origin = None
        instructions = f"{data['title']}\n\n{data['body']}"
        if stage == "implement" and data.get("issue_clarifications"):
            exchanges = "\n\n".join(
                f"Question: {entry['question']}\nAnswer: {entry['answer']}"
                for entry in reversed(data["issue_clarifications"])
            )
            instructions = f"Clarifications on this issue (newest first):\n{exchanges}\n\n{instructions}"
        if previous := data.get("issue_revision_previous"):
            instructions += (
                "\n\nThe issue requirements changed. Reassess any saved draft against the current "
                "requirements above, update it as needed, and rerun verification. "
                "Previous requirements (background only):\n"
                f"{previous['title']}\n\n{previous['body']}"
            )
        checks = tuple(tuple(check) for check in cfg["checks"])
        if not checks:
            raise ValueError("Configure at least one trusted check")
        verification_policy = {
            "checks": [list(command) for command in checks],
            "pull_checks": pull_checks,
            "image": cfg.get("verification_image", cfg.get("worker_image")),
            "runtime": cfg.get("worker_runtime", "runsc"),
            "protected_paths": list(cfg.get("protected_paths", ())),
            "regression_runner": list(cfg.get("regression_runner", ())),
        }

        def review_batch():
            try:
                questions = data.get("review_questions", {})
                question_sources = set(questions) | {question_root(key, entry) for key, entry in questions.items()}
                batch = collect_reviews(
                    api,
                    repo=repo,
                    pull=data["pull"],
                    bot_login=self.bot_login,
                    authorized=lambda user: maintainer(api, repo, user),
                    known_threads=data["threads"],
                    seen=[key for key in data["seen"] if key not in question_sources],
                    adopted_at=data["adopted_at"] if adopted else None,
                    now=datetime.fromtimestamp(store.clock(), timezone.utc),
                    trusted_review_apps=cfg.get("trusted_review_apps"),
                    reserved=lambda source, number, body, revision: store.owns_mention_revision(
                        repo, source, int(number), body, revision
                    ),
                )
                return bind_answers(batch, questions)
            except StaleHead as error:
                raise TargetMoved(
                    "pull request head changed while collecting feedback"
                ) from error

        def require_current_review(items, head, *, include_context=False):
            batch = review_batch()
            if batch.head != head:
                raise StaleHead("pull request head changed while checking review feedback")
            for item in items:
                current = batch.current(item["key"], include_context=include_context)
                if current is None or (current.clarifies, current.clarification_key) != (
                    item.get("clarifies"), item.get("clarification_key") or item.get("clarifies"),
                ):
                    raise _ReviewChanged("selected review feedback revision is no longer actionable")

        def save_review_question(raw, message, head, *, draft=None):
            key = raw["key"]
            questions = data.setdefault("review_questions", {})
            pending = questions.get(key)
            if not pending or pending.get("head") != head:
                pending = questions[key] = {
                    "source": raw, "question": message, "head": head, "initiated_at": store.clock(),
                }
                if original := raw.get("clarifies"):
                    prior = questions.get(raw.get("clarification_key") or original, {})
                    if root_source := prior.get("root_source") or prior.get("source"):
                        pending["root_source"] = root_source
            if draft:
                pending["draft"] = draft
            prompt = pending["question"]
            if not raw.get("reply_to") or (raw.get("source_key") and raw["source_key"] != key):
                prompt += f"\n\nStart your reply with `{question_reference(key)}` followed by a colon."
            outcome = data.setdefault("review_outcomes", {}).setdefault(key, {})
            outcome.update(status="clarification", question=prompt, head=head)
            return prompt, outcome

        def record_review_reply(item, outcome, reply_id, *, question=False):
            questions = data.get("review_questions", {})
            acknowledge_feedback(data, item)
            outcome.update(replied=reply_id is not None, comment_id=reply_id)
            if reply_id is None:
                outcome.update(status="resolved", reason="GitHub thread resolved before reply")
                forget_review_question(data, item.key)
            elif question and item.key in questions:
                questions[item.key]["comment_id"] = reply_id
                outcome["question_comment_id"] = reply_id
                if item.clarifies:
                    questions.pop(item.clarification_key or item.clarifies, None)
                return
            if item.clarifies:
                original = data["review_outcomes"].setdefault(item.clarifies, {})
                original.update({name: outcome[name] for name in ("status", "commit", "checks", "reason", "replied") if name in outcome})
                original.update(response_key=item.key, comment_id=reply_id)
                original.pop("continuation_status", None)
                forget_review_question(data, item.clarifies)
                for key in (item.clarifies, *item.related_keys):
                    if key not in data["seen"]:
                        data["seen"].append(key)
                for key in item.related_keys:
                    data["review_outcomes"].setdefault(key, {}).update(
                        status="context", reason="part of a resolved clarification response", response_key=item.key,
                    )
                related_status = "resolved" if reply_id is None else "superseded"
                related_reason = "the original review clarification is resolved"
                retire_review_continuations(data, item.clarifies, related_status, related_reason)

        def retire_ci_failures(head):
            selected = data.get("ci_feedback")
            if not selected:
                return False
            report = read_ci_report(api, repo, head)
            active = {failure.key for failure in report.failures}
            retired = {
                failure["key"]
                for failure in selected
                if failure["source"] in report.sources and failure["key"] not in active
            }
            if not retired:
                return False
            data["ci_feedback"] = [
                failure for failure in selected if failure["key"] not in retired
            ]
            data["ci_seen"] = [
                key for key in data.get("ci_seen", []) if key not in retired
            ]
            data.pop("prepared", None)
            data.pop("draft_checkpoints", None)
            return True

        if stage != "implement":
            pr = read_pull() if stage not in {"reply", "question"} else None
            if adopted and pr:
                instructions = (
                    "The pull request implementation is already present. Treat its description as "
                    "background. Change only what the outstanding review requests or CI failures "
                    "require, and add the requested regression tests.\n\n"
                    f"{pr['title']}\n\n{pr.get('body') or ''}"
                )
            if stage == "watch":
                data.pop("active_group", None)
                data.pop("draft_checkpoints", None)
                data.pop("active_review_key", None)
                data.pop("deferred_review_keys", None)
                data.pop("finding_progress", None)
                batch = review_batch()
                remember_review_batch(data, batch)
                ready = pending_review_items(data, batch)
                head = data.get("last_commit")
                ci_feedback = []
                ci_round_limit = data.get("allowed_ci_rounds", cfg.get("allowed_ci_rounds", data.get("allowed_rounds", 3)))
                if (
                    not ready
                    and data.get("ci_round", 0) < ci_round_limit
                    and head
                    and head == batch.head == pr["head"]["sha"]
                    and adoptable_pull(pr, repo, self.bot_login, branch)
                    and publisher.branch_head(repo, branch) == head
                ):
                    seen = {
                        key
                        for key in data.get("ci_seen", ())
                        if key.startswith(f"{head}:")
                    }
                    attempted = data.get("ci_attempted", ())
                    report = read_ci_report(api, repo, head)
                    ci_feedback = [
                        failure
                        for failure in report.failures
                        if failure.key not in seen and failure.identity not in attempted
                    ][: max(0, min(CI_BATCH_SIZE, 128 - len(seen)))]
                if not ready and not ci_feedback:
                    delay = 45
                    if batch.retry_at:
                        delay = max(0, min(delay, batch.retry_at.timestamp() - store.clock()))
                    store.save(job, "queued", delay=delay)
                    return
                data["feedback"] = [dataclasses.asdict(item) for item in ready]
                if ready:
                    entry = data["review_outcomes"][ready[0].key]
                    if entry.get("head") == batch.head and entry.get("status") == "pending":
                        if "progress" in entry:
                            data["finding_progress"] = entry.pop("progress")
                        if "draft" in entry:
                            data["draft_checkpoints"] = entry.pop("draft")
                    elif entry.get("status") == "blocked":
                        entry.update(status="pending", reason=None)
                        entry.pop("draft", None)
                data["ci_feedback"] = [dataclasses.asdict(item) for item in ci_feedback]
                if ci_feedback:
                    data["ci_seen"] = sorted(seen | {item.key for item in ci_feedback})
                data["review_head"] = batch.head
                data["stage"] = stage = "repair"
                data.pop("model_attempt_failures", None)
                data.pop("prior_model_attempt_failures", None)
                store.save(job)
            elif stage == "repair" and data.get("ci_feedback"):
                head = data["review_head"]
                current_branch = publisher.branch_head(repo, branch)
                pushed = data.get("prepared", {}).get("sha")
                if not pushed or current_branch != pushed:
                    if head == data.get("last_commit") == pr["head"][
                        "sha"
                    ] == current_branch and adoptable_pull(
                        pr, repo, self.bot_login, branch
                    ):
                        if retire_ci_failures(head) and not (
                            data["ci_feedback"] or data["feedback"]
                        ):
                            data["stage"] = "watch"
                            store.save(job, "queued", delay=45)
                            return
                    else:
                        data.pop("ci_feedback", None)
                        data.pop("prepared", None)
                        data.pop("draft_checkpoints", None)
                        data["stage"] = "watch"
                        store.save(job, "queued")
                        return
            if resumed_repair and "prepared" not in data:
                batch = review_batch()
                if batch.head != data["review_head"]:
                    data["stage"] = "watch"
                    data.pop("ci_feedback", None)
                    if _retire_drafts(data):
                        raise RebaseConflict(
                            "Pull request head changed. The previous draft was retired. "
                            "Use resume to remap outstanding feedback on the current head."
                        )
                    store.save(job, "queued")
                    return
                if batch.head != pr["head"]["sha"]:
                    raise TargetMoved("pull request head views do not agree yet")
                previous_keys = {item["key"] for item in data.get("feedback", ())}
                selected = _resume_review_items(data, batch)
                current_keys = {item.key for item in selected}
                if current_keys != previous_keys:
                    _retire_drafts(data)
                    data.pop("model_attempt_failures", None)
                    data.pop("prior_model_attempt_failures", None)
                remember_review_batch(data, batch, current_keys)
                data["feedback"] = [dataclasses.asdict(item) for item in selected]
                if not data["feedback"] and not data.get("ci_feedback"):
                    data["stage"] = "watch"
                    store.save(job, "queued", delay=45)
                    return
                store.save(job)
            origin = data["review_head"]

        if stage not in {"reply", "question"}:
            verifier = getattr(self.executor, "verification_runner", None)
            if isinstance(verifier, DockerRunner):
                verification_policy["image_id"] = verifier.pin_image(cancelled)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                @lru_cache(maxsize=8)
                def pinned_source(commit, name):
                    return review_source(path, commit, name)

                git(path, "init", "-q", "--template=")
                pull = data["pull"] if stage == "repair" else None
                def current_target():
                    if mention_pull:
                        return mention.pull_target()
                    return publisher.target(repo, data["base"], pull)

                latest = current_target()
                identity = getattr(api, "commit_identity", None) or BOT_IDENTITY
                prepared = data.get("prepared")
                if mention_pull and prepared and prepared["sync"]["target"] != dataclasses.asdict(latest):
                    data.pop("prepared")
                    data.pop("draft_checkpoints", None)
                    store.save(job)
                    prepared = None
                previous_base = None
                if pull is not None:
                    previous_base = (
                        TargetBase(**data["last_target"])
                        if data.get("last_target")
                        else (TargetBase(repo, data["base"], data["base_sha"]))
                    )
                if prepared is None:
                    target = latest
                    parent = branch_parent(
                        api, path, repo, origin, target, identity, previous_base
                    )
                elif sync := prepared.get("sync"):
                    target = TargetBase(**sync["target"])
                    identity = tuple(sync["identity"])
                    previous_base = (
                        TargetBase(**sync["previous_base"])
                        if sync.get("previous_base")
                        else None
                    )
                    if sync["origin"] != origin:
                        raise RebaseConflict(
                            "stored patch has a different original task branch"
                        )
                    parent = branch_parent(
                        api, path, repo, origin, target, identity, previous_base
                    )
                    if parent != sync["parent"]:
                        raise RebaseConflict(
                            "could not reproduce the verified rebased parent"
                        )
                else:
                    # Continue jobs prepared before syncing was introduced.
                    target = TargetBase(repo, data["base"], data["base_sha"])
                    parent = origin or target.sha
                    api.fetch(repo, path, parent)
                git(path, "checkout", "--detach", "--force", parent)
                guide_commit = parent
                if mention_pull:
                    guide_commit = mention.change_subject()["base"]["sha"]
                    api.fetch(repo, path, guide_commit)
                guides = git(path, "ls-tree", "--name-only", guide_commit).splitlines()
                guide = (
                    git(path, "show", guide_commit + ":AGENTS.md").decode(errors="replace")
                    if b"AGENTS.md" in guides
                    else ""
                )

                def current_context():
                    feedback = data.get("feedback", ()) if stage == "repair" else ()
                    failures = (
                        data.get("model_attempt_failures")
                        or data.get("prior_model_attempt_failures")
                        or ()
                    )
                    previous = (
                        failures[-1].get("reason")
                        if failures
                        else data.get("last_error")
                    )
                    if mention:
                        clarification = "\n\n".join(
                            f"Question: {exchange['question']}\nAnswer: {exchange['answer']}"
                            for exchange in data.get("issue_clarifications", ())
                        )
                        extra = "\n\n".join(part for part in (
                            FIRST_PR_REGRESSION_INSTRUCTIONS if first_pr_regression else "",
                            clarification,
                        ) if part)
                        return build_mention_context(
                            api, repo, mention.mention, mention.subject,
                            request_text=codex_text,
                            extra_instructions=extra,
                            repository_guide=guide,
                            previous_failure=previous or "",
                            issue_source=issue_source_context(path, parent, mention.mention["body"]),
                        )
                    return build_task_context(
                        instructions,
                        repository_guide=guide,
                        feedback=feedback,
                        previous_failure=previous or "",
                        extra_evidence=format_ci_feedback(data.get("ci_feedback", ())),
                        history=github_history(api, repo, issue, pull, feedback),
                        issue_source=issue_source_context(
                            path, parent, f"{data['title']}\n\n{data['body']}"
                        ) if stage == "implement" else None,
                        source_context=review_source_context(
                            feedback,
                            lambda name: pinned_source(parent, name),
                            test_selector=current_test_update(),
                        ),
                    )

                def current_test_update():
                    if not adopted or stage != "repair" or pr["head"]["sha"] != origin:
                        return None
                    return authorized_test_update(
                        item
                        for item in data.get("feedback", ())
                        if item.get("test_update_head") == origin
                    )

                def needs_new_tests():
                    return first_pr_regression or (stage == "repair" and (
                        bool(regression_edit_path) or any(
                            requests_new_tests(item["body"]) for item in data.get("feedback", ())
                        )
                    ))

                first_pr_regression = (
                    stage == "implement"
                    and not data.get("followup_pull")
                    and first_pr_test_runner(checks, cfg.get("regression_runner", ()))
                    and (data.get("bug_labeled") or reproducible_bug(
                        data["title"], mention.mention["body"] if mention else data["body"]
                    ))
                )
                try:
                    regression_base, regression_edit_path = (
                        authorized_regression_request(
                            data.get("feedback", ())
                            if stage == "repair" and prepared is not None
                            else ()
                        )
                    )
                except ValueError as error:
                    raise ExecutionError(str(error)) from error
                if first_pr_regression:
                    regression_base = parent
                    instructions += FIRST_PR_REGRESSION_INSTRUCTIONS
                if regression_base and target.repo.casefold() != repo.casefold():
                    raise ExecutionError("Regression verification requires a same-repository ancestor")

                if "prepared" not in data:
                    if stage == "repair":
                        mapped = []
                        for raw in data["feedback"]:
                            item = ReviewItem(**raw)
                            if item.path and (item.outdated or parent != origin):
                                source = pinned_source(parent, item.path)
                                current = map_feedback(
                                    dataclasses.replace(item, outdated=True), source
                                )
                            else:
                                current = item
                            if item.clarifies and (current is None or current.path is None):
                                if location := clarification_location(item.clarification):
                                    clarified_path, clarified_line = location
                                    clarified_source = pinned_source(parent, clarified_path)
                                    if clarified_source and clarified_line <= len(clarified_source.splitlines()):
                                        current = dataclasses.replace(
                                            item, path=clarified_path, line=clarified_line, outdated=False,
                                            original_line=None, diff_hunk=None, diff_side=None,
                                        )
                            if current is not None:
                                mapped.append(dataclasses.asdict(current))
                                continue
                            if cfg.get("mode", "shadow") != "shadow":
                                question = (
                                    "Could you point me to the line or section on the "
                                    "current pull request that this request applies to?"
                                )
                                question, outcome = save_review_question(raw, question, origin)
                                store.save(job)
                                try:
                                    reply_id = reply_to_review(
                                        api,
                                        journal,
                                        authorize,
                                        repo=repo,
                                        pull=data["pull"],
                                        item=item,
                                        commit=None,
                                        checks=(),
                                        bot_login=self.bot_login,
                                        question=question,
                                        expected_head=origin,
                                        before_write=lambda: require_current_review((raw,), origin),
                                    )
                                except StaleHead:
                                    forget_review_question(data, item.key)
                                    outcome.update(status="pending", reason="PR head changed before clarification")
                                    data["stage"] = "watch"
                                    store.save(job, "queued")
                                    return
                                except _ReviewChanged as error:
                                    forget_review_question(data, item.key)
                                    outcome.update(status="withdrawn", reason=str(error), replied=False)
                                    acknowledge_feedback(data, item)
                                    continue
                                record_review_reply(item, outcome, reply_id, question=True)
                                store.save(job)
                            else:
                                save_review_question(raw, "The review anchor no longer maps to the current pull request.", origin)
                        disabled = {name for name, spec in data.get("split_groups", {}).items()
                                    if spec == groups.get(name)}
                        choice = select_group(mapped, groups, disabled)
                        if choice and not data.get("active_group") and data.get("draft_checkpoints"):
                            choice = None
                        if choice:
                            name, selected = choice
                            data["active_group"] = {"name": name, "selectors": groups[name]}
                        else:
                            data.pop("active_group", None)
                            selected = mapped[:1]
                        data["feedback"] = selected
                        keys = {item["key"] for item in selected}
                        data["deferred_review_keys"] = list(dict.fromkeys([
                            *(item["key"] for item in mapped if item["key"] not in keys),
                            *(key for key in data.get("deferred_review_keys", ()) if key not in keys),
                        ]))
                        if mapped:
                            data["active_review_key"] = mapped[0]["key"]
                            # CI gets its own verified pass and cannot stand in as
                            # evidence that the human request was implemented.
                            deferred_ci = {
                                failure["key"]
                                for failure in data.get("ci_feedback", ())
                            }
                            data["ci_seen"] = [
                                key
                                for key in data.get("ci_seen", ())
                                if key not in deferred_ci
                            ]
                            data["ci_feedback"] = []
                        store.save(job)
                        if not mapped and not data.get("ci_feedback"):
                            data["stage"] = "watch"
                            if cfg.get("mode", "shadow") == "shadow":
                                store.save(job, "shadow_complete")
                            else:
                                store.save(job, "queued", delay=45)
                            return
                        try:
                            regression_base, regression_edit_path = (
                                authorized_regression_request(data["feedback"])
                            )
                        except ValueError as error:
                            raise ExecutionError(str(error)) from error
                        if (
                            regression_base
                            and target.repo.casefold() != repo.casefold()
                        ):
                            raise ExecutionError(
                                "Regression verification requires a same-repository ancestor"
                            )
                    failures = data.get("model_attempt_failures", [])
                    rejections = (
                        *data.get("prior_model_attempt_failures", ()),
                        *failures,
                    )
                    excluded = tuple(
                        (
                            record["candidate"]["route"],
                            record["candidate"]["configured_model"],
                        )
                        for record in failures
                        if not is_review_round_record(record)
                    )
                    retry_after_provider = None
                    if rejections and is_review_round_record(rejections[-1]):
                        last_round = rejections[-1]
                        retry_after_provider = last_round.get(
                            "last_route"
                        ) or last_round.get("candidate", {}).get("route")
                    scope, review_keys = draft_scope(job, stage, origin, target, cfg)
                    existing = data.get("draft_checkpoints", {})
                    if len(data.get("feedback", ())) == 1 and not existing:
                        selected = data["feedback"][0]
                        followup = selected.get("clarification_key") or selected.get("clarifies")
                        previous = data.get("review_questions", {}).get(followup, {})
                        envelope = previous.get("draft")
                        if envelope and previous["head"] == origin and previous["source"].get("path") == selected.get("path"):
                            original_job = {**job, "data": {**data, "feedback": [previous["source"]]}}
                            original_scope, _ = draft_scope(original_job, stage, origin, target, cfg)
                            if envelope.get("scope") == original_scope:
                                existing = {**envelope, "scope": scope, "reviews": review_keys}
                                existing.pop("solver_recovery", None)
                                data["draft_checkpoints"] = existing
                    if stage == "implement" and (seed := data.get("revision_prepared_draft")):
                        existing = prepared_draft(seed, scope, cfg)
                        data["draft_checkpoints"] = existing
                        data.pop("revision_prepared_draft")
                        store.save(job)
                    resumed_issue = stage == "implement" and existing.get("requirements_changed")
                    if resumed_issue:
                        existing = {**existing, "scope": scope}
                    if existing and existing.get("scope") != scope:
                        data.pop("draft_checkpoints")
                        store.save(job)
                    try:
                        checkpoints = restore_drafts(
                            api, path, repo, origin, parent, scope, existing
                        )
                    except RebaseConflict as error:
                        data["retired_draft_checkpoints"] = _retired_draft_envelope(
                            data.pop("draft_checkpoints")
                        )
                        raise RebaseConflict(
                            f"{error}. The previous draft was retired. Use resume to start from the current checkout."
                        ) from error
                    if resumed_issue:
                        # A composed implementation may have progressed beyond its base draft.
                        # Reuse one patch under fresh guidance after validating its old slot and SHA.
                        slots = (
                            ("harness2/c1", "harness2/base")
                            if cfg.get("backend") == "harness2" else ("plain/coding",)
                        )
                        reusable = next((
                            checkpoints[slot] for slot in slots
                            if slot in checkpoints and checkpoints[slot].patch
                        ), None)
                        checkpoints = {}
                        if reusable:
                            draft = base_draft(parent, reusable.patch, cfg)
                            checkpoints[draft.key] = draft
                    saved = {
                        "scope": scope,
                        "head": origin,
                        "reviews": review_keys,
                        "ci_keys": sorted(
                            item["key"] for item in data.get("ci_feedback", ())
                        ),
                        "target": dataclasses.asdict(target),
                        "parent": parent,
                        "identity": identity,
                        "previous_base": dataclasses.asdict(previous_base)
                        if previous_base
                        else None,
                        "drafts": {
                            key: draft.to_data() for key, draft in checkpoints.items()
                        },
                    }
                    solver_recovery = restore_solver_recovery(
                        existing, scope, origin, parent
                    )
                    if solver_recovery is not None:
                        saved["solver_recovery"] = solver_recovery.to_data()
                    if resumed_issue:
                        data["draft_checkpoints"] = saved
                        store.save(job)
                    checkpoint_lock = Lock()
                    retry_offset = data.get("provider_retry_count", 0)
                    if (
                        checkpoints
                        and job.get("state") == "running"
                        and not any(draft.last_editor for draft in checkpoints.values())
                    ):
                        retry_offset = max(retry_offset, 1)

                    def require_current_draft():
                        if data["stage"] != stage or (
                            stage == "repair" and data.get("review_head") != origin
                        ):
                            raise LeaseLost()

                    def retain_envelope():
                        if saved["drafts"] or "solver_recovery" in saved:
                            data["draft_checkpoints"] = saved
                        else:
                            data.pop("draft_checkpoints", None)

                    def save_checkpoint(draft):
                        with checkpoint_lock:
                            require_current_draft()
                            if draft.base_sha != parent:
                                raise LeaseLost()
                            if draft.patch:
                                saved["drafts"][draft.key] = draft.to_data()
                            else:
                                saved["drafts"].pop(draft.key, None)
                            retain_envelope()
                            store.save(job)

                    def save_solver_recovery(recovery, durable):
                        with checkpoint_lock:
                            require_current_draft()
                            if recovery is None:
                                saved.pop("solver_recovery", None)
                            else:
                                saved["solver_recovery"] = recovery.to_data()
                            retain_envelope()
                            if durable:
                                store.save(job)

                    progress = None
                    if len(review_keys) == 1:
                        key = review_keys[0]
                        progress = data.get("finding_progress", {})
                        if progress.get("key") != key or progress.get("head") != origin:
                            progress = {
                                "head": origin,
                                "key": key,
                                "attempts": 0,
                                "empty_attempts": 0,
                                "consecutive_empty": 0,
                                "model_turns": 0,
                                "accepted_edits": 0,
                                "rejected_edits": 0,
                                "strategy": "standard",
                                "last_verification": "not_run",
                            }
                    focused_edit = (
                        progress is not None
                        and progress["consecutive_empty"] >= EMPTY_ATTEMPTS_BEFORE_FOCUSED_RETRY
                    )
                    token_limit = cfg.get("max_review_tokens")
                    if review_keys and token_limit is not None:
                        if type(token_limit) is not int or token_limit <= 0:
                            raise ValueError("max_review_tokens must be a positive integer")
                        for member in review_keys:
                            original = next((raw.get("clarifies") for raw in data["feedback"] if raw["key"] == member), None)
                            usage = store.review_usage(job, original or member)
                            if progress is not None:
                                progress["token_budget"] = {**usage, "limit": token_limit}
                            spent = usage["reported_tokens"]
                            next_cost = usage["last_lease_tokens"] or 0
                            if not usage["incomplete_calls"] and spent < token_limit and spent + next_cost <= token_limit:
                                continue
                            reason = (
                                "Token use is incomplete for this review revision."
                                if usage["incomplete_calls"] else "The review revision has insufficient tokens for another attempt."
                            )
                            if data.get("active_group"):
                                split_group(reason)
                            else:
                                block_review_finding(data, member, origin, progress, reason)
                                store.save(job, "queued")
                            return
                    if focused_edit:
                        # The same candidate can now work under the focused edit policy.
                        excluded = ()

                    def observe_rollout(*, model_turns=0, accepted_edits=0, rejected_edits=0):
                        with checkpoint_lock:
                            require_current_draft()
                            progress["model_turns"] += model_turns
                            progress["accepted_edits"] += accepted_edits
                            progress["rejected_edits"] += rejected_edits
                            store.save(job)

                    context = current_context()
                    question_text = request_text()
                    public_head = origin or target.sha
                    existing_line = (
                        exact_line_request(question_text, self.bot_login)
                        if parent == public_head and not data.get("ci_feedback")
                        and (stage != "repair" or len(data.get("feedback", ())) == 1) else None
                    )
                    task = TaskSnapshot(
                        repo,
                        parent,
                        context.instructions,
                        checks,
                        use_codex=codex_text is not None,
                        answer_only=requests_answer(question_text, self.bot_login),
                        required_existing_line=existing_line,
                        verify_before_refinement=cfg.get("verify_before_refinement", False),
                        review_solver_fallback=cfg.get("review_solver_fallback", False),
                        group_selectors=tuple(data.get("active_group", {}).get("selectors", {}).items()),
                        protected_paths=tuple(cfg.get("protected_paths", ())),
                        repository_guidance=cfg.get("reviewed_guidance", ""),
                        excluded_models=excluded,
                        provider_offset=retry_offset,
                        retry_after_provider=retry_after_provider,
                        checkpoint_scope=scope,
                        checkpoints=checkpoints,
                        save_checkpoint=save_checkpoint,
                        solver_recovery=solver_recovery,
                        save_solver_recovery=save_solver_recovery,
                        observe_model=lambda *event: store.observe_model(job, *event),
                        observe_rollout=observe_rollout if progress is not None else None,
                        focused_review_edit=focused_edit,
                        context=context,
                        verify_base_first=stage == "repair"
                        and bool(data.get("feedback") or data.get("ci_feedback")),
                        inline_review_threads=len(
                            {
                                item["thread"]
                                for item in data.get("feedback", ())
                                if item.get("thread")
                                and item.get("path")
                                and item.get("reply_to")
                            }
                        )
                        if stage == "repair"
                        else 0,
                        test_update=current_test_update(),
                        require_new_tests=needs_new_tests(),
                        pull_checks=tuple(map(tuple, pull_checks)),
                        review_recovery=plan_recovery(
                            data.get("feedback", ()),
                            len(rejections),
                            (rejections[-1].get("reason") or "") if rejections else "",
                            grouped=bool(data.get("active_group")),
                        )
                        if stage == "repair"
                        else None,
                        first_pr_regression=first_pr_regression,
                        regression_runner=tuple(cfg.get("regression_runner", ())),
                        regression_base=regression_base,
                        regression_edit_path=regression_edit_path,
                        regression_head=origin if regression_edit_path else None,
                    )

                    try:
                        if current_target() != target:
                            raise TargetMoved("target ref changed before editing")
                        if (
                            pull is not None
                            and publisher.branch_head(repo, branch) != origin
                        ):
                            if checkpoints:
                                data["retired_draft_checkpoints"] = _retired_draft_envelope(
                                    data.pop("draft_checkpoints")
                                )
                                data["stage"] = "watch"
                                raise RebaseConflict(
                                    "Pull request head changed. The previous draft was retired. "
                                    "Use resume to remap outstanding feedback on the current head."
                                )
                            data["stage"] = "watch"
                            store.save(job, "queued")
                            return
                        logging.getLogger(__name__).info(
                            "Starting %s %s #%s at %.12s (provider retry %s, generation %s, attempt %s)",
                            repo,
                            job["kind"],
                            issue,
                            parent,
                            task.provider_offset,
                            job["generation"],
                            job["attempts"] + 1,
                        )
                        if progress is not None:
                            data["finding_progress"] = progress
                            progress.pop("next_retry_at", None)
                            progress["attempts"] += 1
                            store.save(job)
                        if task.answer_only:
                            answer = self.executor.answer(dataclasses.replace(task, base_sha=public_head), path, cancelled=cancelled)
                            record_answer(answer, question_text, public_head)
                            return
                        result = self.executor.execute(task, path, cancelled=cancelled)
                        if isinstance(result, AlreadySatisfied):
                            deadline = monotonic() + 5
                            proof = prove_exact_line(
                                path, public_head, task.existing_line_proof_request(),
                                lambda: max(0, deadline - monotonic()), cancelled,
                            )
                            if proof != result:
                                raise ExecutionError("The existing-line result did not prove the selected public revision")
                            record_answer(proof, question_text, public_head, disposition="already_satisfied")
                            return
                        if progress is not None:
                            progress["last_verification"] = "passed"
                    except GroupProofMissing as err:
                        split_group(str(err))
                        return
                    except AttemptRejected as err:
                        if data.get("active_group"):
                            split_group(str(err))
                            return
                        _log_candidate_rejection(job, err, parent)
                        candidate = err.candidate
                        trace = [dataclasses.asdict(route) for route in err.route_trace]
                        if progress is not None:
                            progress["rejected_attempts"] = progress.get("rejected_attempts", 0) + 1
                            if err.verification_failed:
                                progress["last_verification"] = "failed"
                            if err.empty_patch:
                                progress["empty_attempts"] += 1
                                progress["consecutive_empty"] += 1
                                if progress["consecutive_empty"] >= EMPTY_ATTEMPTS_BEFORE_FOCUSED_RETRY:
                                    progress["strategy"] = "focused_edit"
                            else:
                                progress["consecutive_empty"] = 0
                                progress["strategy"] = "standard"
                        budget_spent = progress is not None and progress["rejected_attempts"] >= cfg.get(
                            "max_review_attempts", 5
                        )
                        if isinstance(err, ReviewRoundExhausted):
                            last_route = candidate or (
                                err.route_trace[-1] if err.route_trace else None
                            )
                            failures.append(
                                {
                                    "kind": "review_round_exhausted",
                                    "last_route": last_route.route
                                    if last_route
                                    else None,
                                    "reason": str(err),
                                    "trace": trace,
                                }
                            )
                            data["model_attempt_failures"] = failures
                            if budget_spent:
                                block_review_finding(data, key, origin, progress, str(err))
                                store.save(job, "queued")
                                return
                            store.save(job)
                            raise
                        if (candidate.route, candidate.configured_model) in excluded:
                            data["pause_reason"] = (
                                "gateway selected an excluded coding candidate"
                            )
                            store.save(job, "paused")
                            return
                        failures.append(
                            {
                                "candidate": dataclasses.asdict(candidate),
                                "reason": str(err),
                                "trace": trace,
                            }
                        )
                        data["model_attempt_failures"] = failures
                        if budget_spent or (focused_edit and err.empty_patch):
                            reason = (
                                f"Three consecutive attempts produced no patch for review {key} "
                                f"at {origin[:12]}, including a focused edit attempt. "
                                if focused_edit and err.empty_patch else str(err)
                            )
                            block_review_finding(data, key, origin, progress, reason.strip())
                            store.save(job, "queued")
                            return
                        store.save(job, "queued")
                        return
                    except LimitExceeded as err:
                        if data.get("active_group"):
                            split_group(str(err))
                            return
                        if progress is not None:
                            progress["rejected_attempts"] = progress.get("rejected_attempts", 0) + 1
                            if progress["rejected_attempts"] >= cfg.get("max_review_attempts", 5):
                                block_review_finding(data, key, origin, progress, str(err))
                            store.save(job, "queued")
                            return
                        raise
                    except NeedsClarification as err:
                        if data.get("active_group"):
                            split_group(str(err))
                            return
                        if stage == "implement":
                            data["issue_question"] = {"key": uuid4().hex, "text": str(err)}
                            store.save(job)
                            wait_for_issue_answer()
                            return
                        if not data["feedback"] and data.get("ci_feedback"):
                            data.pop("ci_feedback")
                            data.pop("draft_checkpoints", None)
                            data["stage"] = "watch"
                            data["ci_diagnostic"] = (
                                "CI evidence needs maintainer investigation"
                            )
                            store.save(job, "shadow_complete" if cfg.get("mode", "shadow") == "shadow" else "queued", delay=45)
                            return
                        prompt, _ = save_review_question(
                            data["feedback"][0], str(err), origin, draft=data.pop("draft_checkpoints", None),
                        )
                        data.update(stage="question", question=prompt)
                        store.save(job, "shadow_complete" if cfg.get("mode", "shadow") == "shadow" else "queued")
                        return
                    if progress is not None:
                        progress["consecutive_empty"] = 0
                    data["prepared"] = {
                        **verified_commit(
                            path,
                            parent,
                            result.patch,
                            issue,
                            result.checks,
                            origin,
                            target,
                            identity,
                            previous_base,
                            adopted=adopted or bool(mention_pull),
                        ),
                        "summary": pull_summary(
                            data["title"],
                            result.patch,
                            [dataclasses.asdict(check) for check in result.checks],
                        ),
                        "trace": [
                            dataclasses.asdict(route) for route in result.route_trace
                        ],
                        "model_attempt_failures": data.pop(
                            "model_attempt_failures", []
                        ),
                        "prior_model_attempt_failures": data.pop(
                            "prior_model_attempt_failures", []
                        ),
                        "usage": result.usage,
                        "verified_new_tests": task.require_new_tests,
                        "verification_policy": verification_policy,
                        "pull_checks": pull_checks,
                        "review_keys": [
                            item["key"] for item in data.get("feedback", ())
                        ]
                        if stage == "repair"
                        else [],
                        "review_changes": review_change_evidence(result.patch),
                        "group_proofs": getattr(result, "group_proofs", {}),
                        "group": data.get("active_group"),
                        **(
                            {"regression_base": regression_base}
                            if regression_base
                            else {}
                        ),
                        **(
                            {"regression_edit_path": regression_edit_path}
                            if regression_edit_path
                            else {}
                        ),
                        "refinement": dataclasses.asdict(result.refinement)
                        if result.refinement
                        else None,
                    }
                    if counterexample := getattr(result, "regression_counterexample", None):
                        data["prepared"]["regression_counterexample"] = {
                            "base": parent,
                            "patch": base64.b64encode(counterexample).decode("ascii"),
                        }
                    data.pop("draft_checkpoints", None)
                    store.save(job)
                prepared = data["prepared"]
                latest = current_target()
                if mention_pull and latest != target:
                    # A different PR head changes the task input. Obtain fresh context and rerun.
                    data.pop("prepared", None)
                    store.save(job, "queued")
                    return
                published_head = publisher.branch_head(repo, branch)
                group = prepared.get("group")
                if group and groups.get(group["name"]) != group["selectors"] and published_head != prepared["sha"]:
                    data["active_group"] = group
                    split_group("The operator changed the group's acceptance checks")
                    return
                if pull is not None and published_head not in {origin, prepared["sha"]}:
                    del data["prepared"]
                    data["stage"] = "watch"
                    store.save(job, "queued")
                    return
                if (
                    pull is not None
                    and published_head == origin
                    and retire_ci_failures(origin)
                ):
                    if not (data["ci_feedback"] or data["feedback"]):
                        data["stage"] = "watch"
                    store.save(job, "queued")
                    return
                must_rebase = latest != target and published_head != prepared["sha"]
                policy_changed = (
                    prepared.get("verification_policy") != verification_policy
                    or (needs_new_tests() and not prepared.get("verified_new_tests"))
                    or prepared.get("regression_base") != regression_base
                    or prepared.get("regression_edit_path") != regression_edit_path
                )
                if must_rebase or policy_changed:
                    patch = base64.b64decode(prepared["patch"], validate=True)
                if must_rebase:
                    if regression_base and latest.repo.casefold() != repo.casefold():
                        raise RebaseConflict("Regression verification requires a same-repository ancestor")
                    parent = branch_parent(
                        api, path, repo, origin, latest, identity, previous_base
                    )
                    patch = transplant_patch(path, parent, patch)
                    if first_pr_regression:
                        regression_base = parent
                if must_rebase or policy_changed:
                    context = current_context()
                    verify_task = TaskSnapshot(
                        repo,
                        parent,
                        context.instructions,
                        checks,
                        use_codex=codex_text is not None,
                        protected_paths=tuple(cfg.get("protected_paths", ())),
                        repository_guidance=cfg.get("reviewed_guidance", ""),
                        test_update=current_test_update(),
                        require_new_tests=needs_new_tests(),
                        pull_checks=tuple(map(tuple, pull_checks)),
                        group_selectors=tuple(group["selectors"].items()) if group else (),
                        verify_base_first=bool(regression_base or stage == "repair"),
                        first_pr_regression=first_pr_regression,
                        regression_runner=tuple(cfg.get("regression_runner", ())),
                        regression_base=regression_base,
                        regression_edit_path=regression_edit_path,
                        regression_head=origin if regression_edit_path else None,
                    )

                    proof = prepared.get("regression_counterexample") if regression_edit_path else None
                    verification_options = {}
                    if proof is not None:
                        verification_options["regression_counterexample"] = (
                            proof["base"], base64.b64decode(proof["patch"], validate=True),
                        )
                    try:
                        verified = self.executor.verify_patch(
                            verify_task,
                            path,
                            patch,
                            cancelled=cancelled,
                            **verification_options,
                        )
                    except ExecutionError as error:
                        store.check(job)
                        if group and published_head != prepared["sha"]:
                            split_group(str(error))
                            return
                        finding = data.get("finding_progress")
                        if finding and prepared.get("review_keys") == [finding["key"]]:
                            finding["last_verification"] = "failed"
                        if policy_changed and not must_rebase:
                            if published_head != prepared["sha"] and prepared.get("sync"):
                                if isinstance(error, _ProtectedPatchError):
                                    data.pop("draft_checkpoints", None)
                                else:
                                    scope, review_keys = draft_scope(job, stage, origin, target, cfg)
                                    seed = {
                                        **prepared["sync"], "head": origin, "patch": prepared["patch"],
                                        "reviews": review_keys,
                                        "ci_keys": [item["key"] for item in data.get("ci_feedback", ())],
                                    }
                                    data["draft_checkpoints"] = prepared_draft(seed, scope, cfg)
                                del data["prepared"]
                                data["last_error"] = "Saved patch failed the current verification policy: " + str(error)[:800]
                                store.save(job, "queued")
                                return
                            raise RebaseConflict("saved patch failed the current verification policy") from error
                        raise RebaseConflict(
                            "required verification failed after rebasing"
                        ) from error
                    if must_rebase:
                        target = latest
                        prepared.update(
                            verified_commit(
                                path, parent, verified.patch, issue, verified.checks,
                                origin, target, identity, previous_base, adopted=adopted,
                            )
                        )
                    else:
                        # Rechecking the same bytes preserves the commit and its journaled writes.
                        if verified.patch != patch:
                            raise ExecutionError("Verification returned a different saved patch")
                        prepared["checks"] = [
                            validation_label(c.command) + f" (exit {c.returncode})" for c in verified.checks
                        ]
                    prepared["verification_policy"] = verification_policy
                    prepared["pull_checks"] = pull_checks
                    prepared["group_proofs"] = getattr(verified, "group_proofs", {})
                    prepared["verified_new_tests"] = needs_new_tests()
                    prepared["review_regression_test"] = named_regression_witness(verified.checks)
                    prepared["regression_base"] = regression_base
                    prepared["regression_edit_path"] = regression_edit_path
                    prepared["review_changes"] = review_change_evidence(verified.patch)
                    prepared["summary"] = pull_summary(
                        data["title"],
                        verified.patch,
                        [dataclasses.asdict(check) for check in verified.checks],
                    )
                    store.save(job)
                patch = base64.b64decode(prepared["patch"])
                git(path, "read-tree", parent)
                git(path, "apply", "--cached", "--binary", "-", data=patch)
                git(path, "write-tree")
                sha = (
                    git(
                        path,
                        "hash-object",
                        "-w",
                        "-t",
                        "commit",
                        "--stdin",
                        data=base64.b64decode(prepared["object"]),
                    )
                    .decode()
                    .strip()
                )
                if sha != prepared["sha"]:
                    raise ValueError("Stored commit digest mismatch")
                authorize()
                grounded = {}
                if stage == "repair":
                    for raw in data.get("feedback", ()):
                        item = ReviewItem(**raw)
                        if evidence := ground_review_change(
                            path, parent, sha, item,
                            verified_new_tests=prepared.get("verified_new_tests", False),
                            regression_test=prepared.get("review_regression_test"),
                            independent_proof=bool(prepared.get("group_proofs", {}).get(item.key)),
                        ):
                            grounded[item.key] = evidence
                    if group and (grounded.keys() != group["selectors"].keys()
                                  or prepared.get("group_proofs", {}).keys() != group["selectors"].keys()):
                        if published_head != sha:
                            split_group("The candidate lacks independent evidence for every member")
                            return
                        grounded.clear()
                    if data.get("feedback") and not grounded and published_head != sha:
                        question = "The checks passed, but I could not tie the verified diff to the request. Which behavior or source location should I verify?"
                        for raw in data["feedback"]:
                            prompt, _ = save_review_question(raw, question, origin)
                        data.pop("prepared", None)
                        data.update(stage="question", question=prompt)
                        if cfg.get("mode", "shadow") == "shadow":
                            store.save(job, "shadow_complete")
                            return
                        store.save(job, "queued")
                        return
                verified_lines = verified_line_summary(patch, repo, sha)
                prepared["verified_lines"] = verified_lines
                explanation = ""
                requested = request_text()
                if group and any(
                    requests_answer(raw["body"], self.bot_login)
                    or requests_change_and_answer(raw["body"], self.bot_login)
                    for raw in data.get("feedback", ())
                ):
                    split_group("A request for an explanation requires its own verified answer")
                    return
                if requests_change_and_answer(requested, self.bot_login):
                    clarification = {
                        "issue": data.get("issue_clarifications", ()),
                        "review": [
                            raw.get("review_context") for raw in data.get("feedback", ())
                            if raw.get("clarifies")
                        ],
                    }
                    identity = hashlib.sha256(json.dumps((sha, requested, clarification)).encode()).hexdigest()
                    explanation_evidence = prepared.get("explanation")
                    if not explanation_evidence or explanation_evidence.get("identity") != identity:
                        explanation_evidence = {"identity": identity, "head": sha}
                        prepared["explanation"] = explanation_evidence
                        store.save(job)

                    def explanation_draft():
                        if sync := prepared.get("sync"):
                            scope, keys = draft_scope(job, stage, origin, target, cfg)
                            seed = {**sync, "head": origin, "patch": prepared["patch"], "reviews": keys}
                            return prepared_draft(seed, scope, cfg)
                        return None

                    def stop_explanation(reason):
                        if stage == "repair":
                            if draft := explanation_draft():
                                data["draft_checkpoints"] = draft
                            key = data["feedback"][0]["key"]
                            block_review_finding(data, key, origin, data.get("finding_progress"), reason)
                            data.pop("prepared")
                            store.save(job, "queued")
                        else:
                            data["pause_reason"] = reason
                            store.save(job, "paused")

                    if not (explanation_evidence.get("text") or explanation_evidence.get("question")):
                        calls = explanation_evidence.get("calls", 0)
                        if calls >= MIXED_ANSWER_REQUESTS:
                            stop_explanation("The verified draft reached the explanation's model request limit.")
                            return
                        total_requests = getattr(getattr(self.executor, "limits", None), "model_requests", Limits.model_requests)
                        remaining_requests = min(MIXED_ANSWER_REQUESTS - calls, total_requests - store.lease_model_calls(job))
                        if remaining_requests <= 0:
                            # Keep the verified bytes and reserve a new lease only when
                            # the coding and verification lease has no model requests left.
                            store.save(job, "queued")
                            return
                        allowance = None
                        if stage == "repair" and (token_limit := cfg.get("max_review_tokens")) is not None:
                            raw = data["feedback"][0]
                            revisions = {raw["key"], raw.get("clarifies")} - {None}
                            usage = [store.review_usage(job, revision) for revision in revisions]
                            if any(cost["incomplete_calls"] for cost in usage):
                                stop_explanation("Token use is incomplete for this review revision.")
                                return
                            allowance = token_limit - max(cost["reported_tokens"] for cost in usage)
                            if allowance <= 0:
                                stop_explanation("The review revision has insufficient tokens for an explanation.")
                                return

                        def observe_explanation(*event):
                            store.observe_model(job, *event)
                            if event[1] == "start":
                                explanation_evidence["calls"] = explanation_evidence.get("calls", 0) + 1
                                store.save(job)

                        answer_task = TaskSnapshot(
                            repo, sha,
                            "Explain the requested behavior after the verified change. Cite the "
                            "specific code that supports the explanation.\n\n"
                            f"Request\n{requested}\n\nChanged lines\n{verified_lines}\n\n"
                            f"Clarifications\n{json.dumps(clarification)}",
                            checks, use_codex=codex_text is not None,
                            answer_request_limit=remaining_requests, answer_token_allowance=allowance,
                            repository_guidance=cfg.get("reviewed_guidance", ""),
                            observe_model=observe_explanation,
                        )
                        try:
                            answer = self.executor.answer(answer_task, path, cancelled=cancelled)
                        except NeedsClarification as unclear:
                            explanation_evidence["question"] = str(unclear)
                        except AnswerBudgetExhausted as exhausted:
                            if exhausted.token_limited or explanation_evidence.get("calls", 0) >= MIXED_ANSWER_REQUESTS:
                                stop_explanation(str(exhausted))
                            else:
                                store.save(job, "queued")
                            return
                        else:
                            if answer.head != sha:
                                raise ExecutionError("The explanation cites a different commit")
                            explanation_evidence["text"] = answer.render(repo)
                        store.save(job)
                    if not explanation_evidence.get("text"):
                        question = explanation_evidence["question"]
                        if stage == "repair":
                            raw = data["feedback"][0]
                            prompt, _ = save_review_question(raw, question, origin, draft=explanation_draft())
                            data.pop("prepared")
                            data.pop("draft_checkpoints", None)
                            data.update(stage="question", question=prompt)
                            store.save(job, "shadow_complete" if cfg.get("mode", "shadow") == "shadow" else "queued")
                        else:
                            data["issue_question"] = {"key": uuid4().hex, "text": question}
                            store.save(job)
                            wait_for_issue_answer()
                        return
                    explanation = explanation_evidence["text"]
                if cfg.get("mode", "shadow") == "shadow":
                    store.save(job, "shadow_complete")
                    return
                ci_evidence = []
                if mention_pull:
                    result_branch = mention.publish_pull_change(publisher, journal, path, target, prepared)
                    proposal = result_branch != target.ref
                    link = f"[change {sha[:12]}](https://github.com/{repo}/commit/{sha})"
                    outcome = (
                        f"Verified {link} against PR head `{target.sha[:12]}`. You can cherry-pick this commit."
                        if proposal else f"Pushed the verified {link} to this pull request."
                    )
                    followup = not mention.is_pull
                    if followup:
                        outcome = (
                            f"Updated [pull request #{mention_pull}](https://github.com/{repo}/pull/{mention_pull}) "
                            f"with the verified {link}."
                        )
                    data.update(stage="mention_reply", branch=result_branch, mention_result={
                        "text": append_verified_sections(
                            outcome + "\n\nChecks passed: " + ", ".join(prepared["checks"]),
                            verified_lines, explanation,
                        ),
                        "revision": sha, "sha": sha, "proposal_head": target.sha if proposal else None,
                        "verified_lines": verified_lines, "explanation": explanation,
                        **({"followup": True, "pull": mention_pull, "checks": prepared["checks"],
                            "previous_head": target.sha} if followup else {}),
                    })
                    store.save(job)
                    mention.finish_publication(journal)
                    return
                if stage == "implement":
                    prior = store.claim_issue_publication(job, issue)
                    if type(prior) is int:
                        previous = api.rest("GET", f"/repos/{repo}/pulls/{prior}")
                        if previous["state"] == "closed":
                            store.retire_closed_issue_pull(job, issue, prior)
                            prior = store.claim_issue_publication(job, issue)
                    if prior is False:
                        store.save(job, "queued", delay=45)
                        return
                    if prior is not None:
                        if mention:
                            # The owner appeared after the preflight. Select the current
                            # verified branch before deciding whether this patch can be reused.
                            store.save(job, "queued")
                        else:
                            store.save(job, "superseded")
                        return
                    published = publisher.publish(
                        PublishRequest(
                            repo,
                            issue,
                            target.ref,
                            parent,
                            branch,
                            path,
                            sha,
                            data["title"],
                            append_verified_sections(
                                prepared.get("summary") or pull_summary(data["title"], patch, prepared["checks"]),
                                verified_lines, explanation,
                            ),
                            tuple(prepared["checks"]),
                            ready=True,
                            target=target,
                        )
                    )
                    if mention:
                        data.update(pull=published.number, stage="mention_reply", mention_result={
                            "text": append_verified_sections(
                                f"Opened [pull request #{published.number}]"
                                f"(https://github.com/{repo}/pull/{published.number})."
                                "\n\nChecks passed: " + ", ".join(prepared["checks"]),
                                verified_lines, explanation,
                            ),
                            "revision": sha, "sha": sha, "pull": published.number,
                            "verified_lines": verified_lines, "explanation": explanation,
                            "watcher": mention.issue_watcher(published.number, branch, target, prepared),
                        })
                        store.save(job)
                        mention.finish_publication(journal)
                        return
                    store.record_issue_publication(job, issue, published.number)
                    data.update(pull=published.number, stage="watch")
                else:
                    def require_current_feedback():
                        require_current_review(
                            data["feedback"], origin, include_context=True,
                        )

                    try:
                        publisher.advance(
                            BranchUpdate(
                                repo,
                                branch,
                                origin,
                                path,
                                sha,
                                pull=data["pull"],
                                target=target,
                                verified_parent=parent,
                            ),
                            before_write=require_current_feedback if data["feedback"] else None,
                        )
                    except (StaleHead, _ReviewChanged):
                        del data["prepared"]
                        data["stage"] = "watch"
                        store.save(job, "queued")
                        return
                    human_feedback = bool(data["feedback"])
                    attempted = [] if human_feedback else data.get("ci_attempted", [])
                    ci_evidence = data.pop("ci_feedback", [])
                    addressed = [item["identity"] for item in ci_evidence]
                    data["ci_attempted"] = list(
                        dict.fromkeys([*attempted, *addressed])
                    )[-32:]
                    data.pop("ci_diagnostic", None)
                    data.update(
                        stage="reply" if human_feedback else "watch",
                        round=data["round"] + 1,
                    )
                    if ci_evidence and not human_feedback:
                        data["ci_round"] = data.get("ci_round", 0) + 1
                data["last_commit"] = sha
                data["last_target"] = dataclasses.asdict(target)
                data["last_checks"] = prepared["checks"]
                if stage == "repair":
                    data["last_review_paths"] = changed_review_paths(path, parent, sha)
                    verified_keys = prepared.get("review_keys", [])
                    for raw in data.get("feedback", ()):
                        proof = prepared.get("group_proofs", {}).get(raw["key"]) if group else None
                        if (verified_keys == [raw["key"]] or proof) and raw["key"] in grounded:
                            outcome = {
                                "status": "addressed",
                                "commit": sha,
                                "checks": prepared["checks"],
                                "changes": [] if group else prepared.get("review_changes", []),
                                **grounded[raw["key"]],
                            }
                            if explanation:
                                outcome["behavior"] += "\n\n### Explanation\n\n" + explanation
                            if proof:
                                outcome["behavior"] += "\n\n" + proof
                        else:
                            outcome = {
                                "status": "clarification",
                                "head": sha,
                                "question": "I could not verify this request independently in the previous batch. "
                                "Could you confirm what remains to be changed on the current pull request?",
                            }
                        data.setdefault("review_outcomes", {}).setdefault(raw["key"], {}).update(outcome)
                data["last_evidence"] = {
                    key: prepared[key]
                    for key in (
                        "trace",
                        "usage",
                        "refinement",
                        "digest",
                        "model_attempt_failures",
                        "prior_model_attempt_failures",
                        "verified_lines",
                        "explanation",
                    )
                    if key in prepared
                }
                if ci_evidence:
                    data["last_evidence"]["ci_failures"] = ci_evidence
                del data["prepared"]
                store.save(job)
        if data["stage"] in {"reply", "question"}:
            for raw in data["feedback"]:
                item = ReviewItem(**raw)
                if item.key in data["seen"]:
                    continue
                outcomes = data.setdefault("review_outcomes", {})
                outcome = outcomes.get(item.key)
                if not outcome or not any(outcome.get(name) for name in ("commit", "question", "answer")):
                    outcome = None
                if outcome is None and data["stage"] == "reply" and data.get("last_commit"):
                    recovered = recover_legacy_review_reply(
                        api,
                        journal,
                        repo=repo,
                        pull=data["pull"],
                        item=item,
                        commit=data["last_commit"],
                        bot_login=self.bot_login,
                    )
                    if recovered is not None:
                        recovered_outcome = outcomes.setdefault(item.key, {})
                        recovered_outcome.update(status="recovered", commit=data["last_commit"])
                        record_review_reply(item, recovered_outcome, recovered["id"])
                        store.save(job)
                        continue
                if outcome is None:
                    _, outcome = save_review_question(
                        raw, data.get("question") or
                        "I do not have independent verification for this request. Could you confirm what remains to be changed?",
                        data.get("review_head"),
                    )
                question = outcome.get("question")
                if question and item.key not in data.get("review_questions", {}):
                    question, outcome = save_review_question(raw, question, outcome.get("head"))
                answer = outcome.get("answer")
                commit = outcome.get("commit")
                store.save(job)

                def post(expected_head):
                    return reply_to_review(
                        api,
                        journal,
                        authorize,
                        repo=repo,
                        pull=data["pull"],
                        item=item,
                        commit=commit,
                        checks=outcome.get("checks", ()),
                        bot_login=self.bot_login,
                        question=question,
                        answer=answer,
                        expected_head=expected_head,
                        changes=outcome.get("changes", ()),
                        behavior=outcome.get("behavior"),
                        before_write=lambda: require_current_review(
                            (raw,), expected_head, include_context=bool(commit),
                        ),
                    )

                try:
                    try:
                        expected_head = outcome.get("head") or commit or data.get("review_head")
                        if expected_head is None:
                            expected_head = read_pull()["head"]["sha"]
                        reply_id = post(expected_head)
                    except StaleHead:
                        if not commit:
                            raise
                        head = publisher.branch_head(repo, branch)
                        if head == commit or read_pull()["head"]["sha"] != head:
                            # The two GitHub head views can disagree briefly after a push.
                            store.save(job, "queued", delay=15)
                            return
                        if not head or not review_commit_survives(api, repo, commit, head, outcome.get("paths", ())):
                            raise
                        reply_id = post(head)
                except _ReviewChanged as error:
                    outcome.update(status="withdrawn", reason=str(error), replied=False)
                    forget_review_question(data, item.key)
                    acknowledge_feedback(data, item)
                    store.save(job)
                    continue
                except StaleHead:
                    data.pop("question", None)
                    if question:
                        forget_review_question(data, item.key)
                    outcome.update(status="pending", reason="PR head changed before reply")
                    for name in ("commit", "checks", "changes", "behavior", "paths", "question", "answer"):
                        outcome.pop(name, None)
                    data["stage"] = "watch"
                    store.save(job, "queued")
                    return
                record_review_reply(item, outcome, reply_id, question=bool(question))
                store.save(job)
            data.pop("question", None)
            data["stage"] = "watch"
        store.save(job, "queued", delay=45)

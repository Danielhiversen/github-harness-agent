"""Run one leased implementation or review pass and checkpoint external writes."""

import base64
import dataclasses
import hashlib
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .activity import EMPTY_ATTEMPTS_BEFORE_FOCUSED_RETRY
from .check_artifacts import check_label
from .checkpoint import DraftCheckpoint, SolverRecovery
from .ci import CI_BATCH_SIZE, format_ci_feedback, read_ci_report
from .executor import (
    AttemptRejected,
    ExecutionError,
    NeedsClarification,
    ReviewRoundExhausted,
    TaskSnapshot,
    _ProtectedPatchError,
    is_review_round_record,
)
from .intake import adoptable_pull, eligible, maintainer
from .harness2_adapter import base_guidance
from .issue_context import issue_source_context
from .issue_clarification import post_question
from .mention_context import build_mention_context
from .mention_task import MentionTask
from .mentions import codex_request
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
from .reviews import (
    ReviewItem,
    collect_reviews,
    map_feedback,
    recover_legacy_review_reply,
    reply_to_review,
)
from .first_pr import FIRST_PR_REGRESSION_INSTRUCTIONS, pull_summary, reproducible_bug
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


def review_source(path: Path, parent: str, review_path: str) -> str | None:
    if "\0" in review_path:
        return None
    object_name = f"{parent}:{review_path}"
    try:
        size = int(git(path, "cat-file", "-s", object_name))
        if size > 1_048_576:
            return None
        blob = git(path, "cat-file", "blob", object_name)
        return None if b"\0" in blob else blob.decode()
    except (subprocess.CalledProcessError, UnicodeDecodeError):
        return None


def acknowledge_feedback(data, item):
    if item.key not in data["seen"]:
        data["seen"].append(item.key)
    if item.thread and item.thread not in data["threads"]:
        data["threads"].append(item.thread)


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
    if not key:
        return batch.items
    current = next((item for item in batch.items if item.key == key), None)
    previous = next((item for item in previous_items if item["key"] == key), {})
    parent = previous.get("thread")
    sibling = next((
        item for item in batch.items if item.parent_review
        and item.parent_review == parent and not item.outdated
    ), None)
    if sibling:
        if not has_draft:
            current = sibling
        elif current is None:
            # Newly visible inline feedback can reclassify its parent as context.
            # Finish an existing draft against its original request.
            current = next((item for item in batch.handled if item.key == key), None)
    data["deferred_review_keys"] = [item.key for item in batch.items if item != current]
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
        pull_number = issue if mention and mention.is_pull else data.get("pull")
        pull_checks = cfg.get("pull_checks", {}).get(str(pull_number), [])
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

        authorize()
        journal = Journal(data, lambda: store.save(job))
        publisher = Publisher(api, journal, authorize)

        def wait_for_issue_answer():
            authorize()
            question = data["issue_question"]
            if cfg.get("mode", "shadow") == "shadow":
                store.save(job, "shadow_complete")
                return
            if mention:
                mention.reply(journal, question["text"] + "\n\nTag me again with your answer.")
                store.save(job, "complete")
                return
            question["comment_id"] = post_question(
                api, journal, authorize, repo, issue, question, self.bot_login
            )
            store.save(job, "waiting")

        if data.get("issue_question"):
            wait_for_issue_answer()
            return
        stage = data["stage"]
        resumed_repair = stage == "repair"
        if adopted and (stage == "implement" or data["pull"] != issue):
            raise ValueError("adopted jobs can only review their existing pull request")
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
                return collect_reviews(
                    api,
                    repo=repo,
                    pull=data["pull"],
                    bot_login=self.bot_login,
                    authorized=lambda user: maintainer(api, repo, user),
                    known_threads=data["threads"],
                    seen=data["seen"],
                    adopted_at=data["adopted_at"] if adopted else None,
                    **({"reserve_mentions": True} if "mention_users" in cfg else {}),
                )
            except StaleHead as error:
                raise TargetMoved(
                    "pull request head changed while collecting feedback"
                ) from error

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
            pr = read_pull()
            if adopted:
                instructions = (
                    "The pull request implementation is already present. Treat its description as "
                    "background. Change only what the outstanding review requests or CI failures "
                    "require, and add the requested regression tests.\n\n"
                    f"{pr['title']}\n\n{pr.get('body') or ''}"
                )
            if stage == "watch":
                data.pop("draft_checkpoints", None)
                data.pop("active_review_key", None)
                data.pop("deferred_review_keys", None)
                data.pop("finding_progress", None)
                batch = review_batch()
                for item in batch.handled:
                    data.setdefault("review_outcomes", {}).setdefault(
                        item.key, {"status": "ignored"}
                    )
                    acknowledge_feedback(data, item)
                head = data.get("last_commit")
                ci_feedback = []
                if (
                    not batch.items
                    and data["round"] < data.get("allowed_rounds", 3)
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
                    attempted = () if batch.items else data.get("ci_attempted", ())
                    report = read_ci_report(api, repo, head)
                    ci_feedback = [
                        failure
                        for failure in report.failures
                        if failure.key not in seen and failure.identity not in attempted
                    ][: max(0, min(CI_BATCH_SIZE, 128 - len(seen)))]
                if not batch.items and not ci_feedback:
                    store.save(job, "queued", delay=45)
                    return
                data["feedback"] = [dataclasses.asdict(item) for item in batch.items]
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
                for item in batch.handled:
                    if item.key not in current_keys:
                        acknowledge_feedback(data, item)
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
                git(path, "init", "-q", "--template=")
                pull = data["pull"] if stage == "repair" else None
                def current_target():
                    if mention and mention.is_pull:
                        return mention.pull_target()
                    return publisher.target(repo, data["base"], pull)

                latest = current_target()
                identity = getattr(api, "commit_identity", None) or BOT_IDENTITY
                prepared = data.get("prepared")
                if mention and mention.is_pull and prepared and prepared["sync"]["target"] != dataclasses.asdict(latest):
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
                if mention and mention.is_pull:
                    guide_commit = mention.subject["base"]["sha"]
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
                        return build_mention_context(
                            api, repo, mention.mention, mention.subject,
                            request_text=codex_text,
                            extra_instructions=FIRST_PR_REGRESSION_INSTRUCTIONS if first_pr_regression else "",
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
                            lambda name: review_source(path, parent, name),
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
                                source = review_source(path, parent, item.path)
                                current = map_feedback(
                                    dataclasses.replace(item, outdated=True), source
                                )
                            else:
                                current = item
                            if current is not None:
                                mapped.append(dataclasses.asdict(current))
                                continue
                            if cfg.get("mode", "shadow") != "shadow":
                                question = (
                                    "Could you point me to the line or section on the "
                                    "current pull request that this request applies to?"
                                )
                                outcome = {
                                    "status": "clarification",
                                    "question": question,
                                    "head": origin,
                                }
                                data.setdefault("review_outcomes", {})[item.key] = (
                                    outcome
                                )
                                store.save(job)
                                try:
                                    reply_to_review(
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
                                    )
                                except StaleHead:
                                    data["stage"] = "watch"
                                    store.save(job, "queued")
                                    return
                                acknowledge_feedback(data, item)
                                outcome["replied"] = True
                                store.save(job)
                        # Verify one request at a time. Other requests remain unseen and
                        # are collected again against the newly published head.
                        data["feedback"] = mapped[:1]
                        data["deferred_review_keys"] = list(dict.fromkeys([
                            *(item["key"] for item in mapped[1:]),
                            *data.get("deferred_review_keys", ()),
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
                    task = TaskSnapshot(
                        repo,
                        parent,
                        context.instructions,
                        checks,
                        use_codex=codex_text is not None,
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
                            progress["attempts"] += 1
                            store.save(job)
                        result = self.executor.execute(task, path, cancelled=cancelled)
                        if progress is not None:
                            progress["last_verification"] = "passed"
                    except AttemptRejected as err:
                        _log_candidate_rejection(job, err, parent)
                        candidate = err.candidate
                        trace = [dataclasses.asdict(route) for route in err.route_trace]
                        if progress is not None:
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
                        if focused_edit and err.empty_patch:
                            data["pause_reason"] = (
                                f"Three consecutive attempts produced no patch for review {key} "
                                f"at {origin[:12]}, including a focused edit attempt. "
                                "Inspect the finding and its edit counts before resuming."
                            )
                            store.save(job, "paused")
                            return
                        store.save(job, "queued")
                        return
                    except NeedsClarification as err:
                        if stage == "implement":
                            data["issue_question"] = {"key": uuid4().hex, "text": str(err)}
                            store.save(job)
                            wait_for_issue_answer()
                            return
                        if cfg.get("mode", "shadow") == "shadow":
                            data.pop("draft_checkpoints", None)
                            store.save(job, "shadow_complete")
                            return
                        if not data["feedback"] and data.get("ci_feedback"):
                            data.pop("ci_feedback")
                            data.pop("draft_checkpoints", None)
                            data["stage"] = "watch"
                            data["ci_diagnostic"] = (
                                "CI evidence needs maintainer investigation"
                            )
                            store.save(job, "queued", delay=45)
                            return
                        data.update(stage="question", question=str(err))
                        data.pop("draft_checkpoints", None)
                        store.save(job, "queued")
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
                            adopted=adopted or bool(mention and mention.is_pull),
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
                if mention and mention.is_pull and latest != target:
                    # A different PR head changes the task input. Obtain fresh context and rerun.
                    data.pop("prepared", None)
                    store.save(job, "queued")
                    return
                published_head = publisher.branch_head(repo, branch)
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
                    prepared["verified_new_tests"] = needs_new_tests()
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
                if cfg.get("mode", "shadow") == "shadow":
                    store.save(job, "shadow_complete")
                    return
                ci_evidence = []
                if mention and mention.is_pull:
                    result_branch = mention.publish_pull_change(publisher, journal, path, target, prepared)
                    data.update(stage="complete", last_commit=sha, branch=result_branch)
                    store.save(job, "complete")
                    return
                if stage == "implement":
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
                            prepared.get("summary")
                            or pull_summary(data["title"], patch, prepared["checks"]),
                            tuple(prepared["checks"]),
                            ready=True,
                            target=target,
                        )
                    )
                    if mention:
                        data.update(pull=published.number, stage="complete", last_commit=sha)
                        store.save(job, "complete")
                        return
                    data.update(pull=published.number, stage="watch")
                else:
                    def require_current_feedback():
                        batch = review_batch()
                        if batch.head != origin:
                            raise TargetMoved("pull request head changed before pushing review repair")
                        current_keys = {item.key for item in batch.items}
                        if any(item["key"] not in current_keys for item in data["feedback"]):
                            raise _ReviewChanged("selected review feedback changed before push")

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
                data["last_commit"] = sha
                data["last_target"] = dataclasses.asdict(target)
                data["last_checks"] = prepared["checks"]
                if stage == "repair":
                    verified_keys = prepared.get("review_keys", [])
                    for raw in data.get("feedback", ()):
                        if verified_keys == [raw["key"]]:
                            outcome = {
                                "status": "addressed",
                                "commit": sha,
                                "checks": prepared["checks"],
                                "changes": prepared.get("review_changes", []),
                            }
                        else:
                            outcome = {
                                "status": "clarification",
                                "head": sha,
                                "question": "I could not verify this request independently in the previous batch. "
                                "Could you confirm what remains to be changed on the current pull request?",
                            }
                        data.setdefault("review_outcomes", {})[raw["key"]] = outcome
                data["last_evidence"] = {
                    key: prepared[key]
                    for key in (
                        "trace",
                        "usage",
                        "refinement",
                        "digest",
                        "model_attempt_failures",
                        "prior_model_attempt_failures",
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
                if (
                    outcome is None
                    and data["stage"] == "reply"
                    and data.get("last_commit")
                ):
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
                        outcomes[item.key] = {
                            "status": "recovered",
                            "commit": data["last_commit"],
                            "replied": True,
                        }
                        acknowledge_feedback(data, item)
                        store.save(job)
                        continue
                if outcome is None:
                    outcome = {
                        "status": "clarification",
                        "question": data.get("question")
                        or "I do not have independent verification for this request. Could you confirm what remains to be changed?",
                        "head": data.get("review_head"),
                    }
                    outcomes[item.key] = outcome
                question = outcome.get("question")
                store.save(job)
                try:
                    reply_to_review(
                        api,
                        journal,
                        authorize,
                        repo=repo,
                        pull=data["pull"],
                        item=item,
                        commit=outcome.get("commit"),
                        checks=outcome.get("checks", ()),
                        bot_login=self.bot_login,
                        question=question,
                        expected_head=outcome.get("head") if question else None,
                        changes=outcome.get("changes", ()),
                    )
                except StaleHead:
                    if not question:
                        ref = api.rest("GET", f"/repos/{repo}/git/ref/heads/{branch}")
                        if ref["object"]["sha"] == data["last_commit"]:
                            # GitHub can serve the previous PR head briefly after a push.
                            # Keep the verified reply pending while the PR view catches up.
                            store.save(job, "queued", delay=15)
                            return
                    data.pop("question", None)
                    data["stage"] = "watch"
                    store.save(job, "queued")
                    return
                acknowledge_feedback(data, item)
                outcome["replied"] = True
                store.save(job)
            data.pop("question", None)
            data["stage"] = "watch"
        store.save(job, "queued", delay=45)

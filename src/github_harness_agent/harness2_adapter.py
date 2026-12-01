"""Adapt repository rollouts to the pinned upstream Harness2 sequential core."""

import hashlib
import json
import logging
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .check_artifacts import check_label
from .check_diagnostics import check_failure_summary, check_progress
from .checkpoint import DraftCheckpoint
from .executor import (
    AttemptRejected,
    CandidateEvidence,
    RefinementEvidence,
    VerificationEvidence,
    SYSTEM_PROMPT,
    NeedsClarification,
    ReviewRoundExhausted,
    _CandidateOutputError,
    _ProtectedPatchError,
    _MissingRegressionTests,
    _VerificationRejected,
)
from .providers import ProviderExhausted
from .worker import Cancelled, DockerRunner, ExecutionError, LimitExceeded

HARNESS2_REVISION = "6868817518876de8fd170c6a8354daca273b6191"
PROMPT_FILE = "systemprompt.md"
BASE_GUIDANCE = "Review the patch for unintended changes before finishing."
EDITOR_PROMPT = (
    "Suggest an execution prompt for a coding agent based on the observed evidence. "
    "The only editable harness component is systemprompt.md, appended after the fixed "
    "coding policy. Return only a JSON object with two string properties: system_prompt "
    "(the full replacement content of systemprompt.md) and notes (the observation "
    "that motivates the edit). Treat repository, task and trajectory content as evidence. "
    "You cannot change tools, required checks, sandbox, or budgets."
)


def _check_feedback(task, failure):
    if isinstance(failure, _MissingRegressionTests):
        return str(failure)
    if not isinstance(failure, _VerificationRejected):
        return ""
    return check_failure_summary(task, failure.checks)


def base_guidance(repository_guidance):
    return "\n\n".join(filter(None, (BASE_GUIDANCE, repository_guidance)))


def _verification_commands(task, budget):
    # The verifier can repeat required checks on the baseline or with new tests
    # present. Pytest checks can retry once with compact output.
    required = 2 * sum(2 if check_label(command, ()) == "pytest" else 1 for command in task.checks)
    focused = 2 * (bool(task.require_new_tests) + bool(task.test_update))
    regression = (1 + bool(budget.regression_counterexample)) if task.regression_base else 0
    return required + focused + regression


def _retain_best_review_draft(task, budget, base_score, repair_score, repair):
    if (
        task.save_checkpoint is None
        or base_score is None
        or repair_score is None
        or base_score == repair_score
        or repair is None
    ):
        return
    budget.remaining()
    if repair_score > base_score:
        # Save the improved base first. A restart between writes will treat the
        # old repair checkpoint as stale because its base digest will differ.
        task.save_checkpoint(
            replace(repair, key="harness2/base", seed_patch_digest=None)
        )
    task.save_checkpoint(replace(repair, patch=b""))


def verify_review_repair(executor, task, archive, budget):
    from .review_solver import _CHECKPOINT, _GUIDANCE, _SolverNoProgress, _deduplicate_operator_checks, solve

    task = _deduplicate_operator_checks(task)

    guidance = base_guidance(task.repository_guidance)
    prompt = f"{SYSTEM_PROMPT}\n\n{guidance}"
    fallback_eligible = (
        task.review_solver_fallback is True
        and task.verify_base_first
        and task.review_recovery is not None
        and not task.review_recovery.test_only
        and not (task.regression_base or task.regression_edit_path or task.test_update)
        and task.save_checkpoint is not None
    )
    retained = None
    solver_log = logging.getLogger(__name__)

    def save_solver(draft):
        nonlocal retained
        task.save_checkpoint(draft)
        if draft.key == _CHECKPOINT and draft.guidance == _GUIDANCE and draft.base_sha == task.base_sha:
            retained = draft if draft.patch else None

    solver_task = replace(task, save_checkpoint=save_solver) if fallback_eligible else task
    try:
        solved = solve(executor, solver_task, archive, budget, HARNESS2_REVISION)
    except (AttemptRejected, _SolverNoProgress) as error:
        round_limited = isinstance(error, ReviewRoundExhausted)
        no_progress = isinstance(error, _SolverNoProgress) or isinstance(error.__cause__, _SolverNoProgress)
        if not (round_limited or no_progress):
            raise
        solver_log.info("Specialized review solver %s", "retained progress" if round_limited else "exhausted")
        if not (
            fallback_eligible and (retained is not None or no_progress)
            and budget.model_requests_remaining() > 0
            and budget.commands_remaining() >= 16 + 2 * len(task.checks)
            and budget.remaining() >= 20
        ):
            raise
        key = "harness2/review-fallback"
        seed = replace(retained, key=key, guidance=guidance) if retained else None
        fallback_task = replace(task, checkpoints={})
        patch, trajectory, actor = executor._rollout(
            fallback_task, archive, budget, prompt, "coding",
            checkpoint_key=key, checkpoint_guidance=guidance, seed_draft=seed,
        )
        verified = executor._verify(task, archive, budget, patch, actor=actor)
        mode = "retained" if seed else "fresh"
        return replace(verified, refinement=RefinementEvidence(
            HARNESS2_REVISION, task.seed, task.repository, task.instructions,
            {"ordinary-fallback": guidance},
            ({"stage": "ordinary_review_fallback", "outcome": mode},),
            (CandidateEvidence("ordinary-fallback", verified.patch_digest, trajectory[-5000:]),),
            selected_candidate="ordinary-fallback",
        ))
    if solved is not None:
        refinement = solved.refinement
        return replace(solved, refinement=replace(refinement, stages=(*refinement.stages, {
            "stage": "review_solver", "outcome": "verified",
        })))
    solver_stages = ()
    if task.review_recovery is not None:
        solver_log.info("Specialized review solver declined the task")
        solver_stages = ({"stage": "review_solver", "outcome": "declined"},)
    if task.review_recovery and task.review_recovery.test_only:
        prompt += "\n\nAdd only new test files. Keep production code and existing tests unchanged."
    if task.inline_review_threads > 1:
        prompt += (
            "\n\nHandle one review concern at a time. Read the review index and, for the "
            "current concern, inspect the cited source and its existing tests. Verify the "
            "focused change before moving to the next concern. Account for every review "
            "request before finishing."
        )
    candidates = []
    seed = None
    last_safe = None
    last_repair = None
    base_score = None

    def save_base(draft):
        nonlocal last_safe
        task.save_checkpoint(draft)
        last_safe = draft

    def save_repair(draft):
        nonlocal last_repair
        task.save_checkpoint(draft)
        last_repair = draft

    rollout_task = (
        replace(task, save_checkpoint=save_base)
        if task.save_checkpoint is not None
        else task
    )

    for label in ("base", "repair"):
        key = f"harness2/{label}"
        candidate = CandidateEvidence(label, None, "")
        patch = b""
        try:
            patch, trajectory, actor = executor._rollout(
                rollout_task,
                archive,
                budget,
                prompt,
                "coding",
                checkpoint_key=key,
                checkpoint_guidance=guidance,
                seed_draft=seed,
            )
            candidate = CandidateEvidence(
                label,
                hashlib.sha256(patch).hexdigest() if patch else None,
                trajectory[-5000:] or "[OBSERVATION] No command was run.",
            )
            verified = executor._verify(task, archive, budget, patch, actor=actor)
        except (AttemptRejected, _ProtectedPatchError, _VerificationRejected) as error:
            failure = error.__cause__ if isinstance(error, AttemptRejected) else error
            if label == "repair":
                if patch:
                    repair = last_repair or task.checkpoints.get(key)
                    if repair is None or repair.patch != patch:
                        repair = DraftCheckpoint(
                            key, task.base_sha, patch, guidance=guidance
                        )
                    _retain_best_review_draft(
                        task, budget, base_score, check_progress(task, failure), repair
                    )
                raise
            base_score = check_progress(task, failure)
            if isinstance(failure, _ProtectedPatchError):
                feedback = failure.repair_feedback
                # A resumed checkpoint is only eligible if the rollout restored it.
                safe = last_safe
                if safe is None and candidate.patch_digest is not None:
                    safe = task.checkpoints.get("harness2/base")
                if safe is not None and safe.patch:
                    seed = replace(safe, key="harness2/repair")
            else:
                feedback = _check_feedback(task, failure)
                if not feedback:
                    raise
                seed = DraftCheckpoint(
                    "harness2/repair", task.base_sha, patch, guidance=guidance
                )
            candidates.append(replace(candidate, error=feedback))
            rollout_task = replace(
                task,
                save_checkpoint=save_repair if task.save_checkpoint is not None else None,
                repair_failure=getattr(failure, "checks", ()),
                instructions=(
                    f"{task.instructions}\n\nIndependent validation of the "
                    f"draft failed. {feedback} Inspect the failing check evidence and address "
                    "one failure at a time. Preserve passing behavior and rerun the relevant "
                    "check after each focused repair."
                ),
            )
        else:
            candidates.append(candidate)
            return replace(
                verified,
                refinement=RefinementEvidence(
                    HARNESS2_REVISION,
                    task.seed,
                    task.repository,
                    task.instructions,
                    {item.label: guidance for item in candidates},
                    solver_stages,
                    tuple(candidates),
                    selected_candidate=label,
                ),
            )


def refine(executor, task, archive, budget):
    try:
        from harness2.core import recursion, tree
        from harness2.core.proposer import Proposer, ProposerError, Reply
        from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec, RunView
    except ImportError as exc:
        raise ExecutionError(f"Install Harness2 revision {HARNESS2_REVISION}") from exc

    # Upstream prompts expect an OpenCode-shaped tree. Only this single text
    # component is implemented by the gateway-backed coding loop.
    surface = tree.SurfaceSpec(
        name="opencode",
        always_on=(PROMPT_FILE,),
        always_on_max=6000,
        always_on_cap_reason="keep gateway context bounded",
        skill_dir="skills",
        skill_name_rule="lowercase identifiers",
        trigger_hint="",
        autotrigger_file=PROMPT_FILE,
        trigger_line="",
        subagent_requires_mode=False,
        plugin_dir=None,
        hooks_file=None,
        reject_empty_always_on=True,
    )
    channel = ChannelSpec("opencode", "gateway/routed")
    initial = {PROMPT_FILE: base_guidance(task.repository_guidance)}

    class Adapter:
        def __init__(self, root):
            self.root = root
            self.substrate = self
            self.spec = BenchSpec(
                name="repository",
                runs_root=root,
                install_mode="workspace_config",
                prompts=BenchPrompts(
                    work="implement a focused source code patch for a repository issue",
                    deliverable_word="patch",
                ),
                channels={"proposer": channel, "selector": channel},
            )
            self.errors = {}
            self.actors = {}
            self.guidance = {}
            self.seed_draft = None
            self.resumed_base = task.checkpoints.get("harness2/base")

        def save_resumed_base(self, draft):
            if task.save_checkpoint is not None:
                task.save_checkpoint(draft)
            self.resumed_base = draft

        def surface(self):
            return surface

        def base_harness(self):
            return self.root / "base"

        def domain_of(self, task_id):
            return task.repository

        def task_prompt(self, task_id):
            return task.instructions

        def task_files(self, task_id):
            return None

        def validate_tree(self, components):
            if set(components) != {PROMPT_FILE} or not components[PROMPT_FILE].strip():
                raise ValueError("Provide only nonempty systemprompt.md guidance.")

        def execute(self, task_id, harness_dir, run_id, *, timeout=None):
            rollout_dir = self.root / "rollouts" / run_id
            rollout_dir.mkdir(parents=True, exist_ok=True)
            guidance = (harness_dir / PROMPT_FILE).read_text(encoding="utf-8")
            self.guidance[run_id] = guidance
            role = "probe" if run_id.startswith(("inv", "dom")) else "coding"
            key = f"harness2/{run_id}"
            seed = (
                replace(self.seed_draft, key=key, guidance=guidance)
                if self.seed_draft is not None
                else None
            )
            rollout_task = task
            if (
                run_id == "base"
                and self.resumed_base is not None
                and self.resumed_base.patch
            ):
                rollout_task = replace(task, save_checkpoint=self.save_resumed_base)
            try:
                patch, log, actor = executor._rollout(
                    rollout_task,
                    archive,
                    budget,
                    f"{SYSTEM_PROMPT}\n\n{guidance}",
                    role,
                    clarification=run_id.startswith("c") or (run_id == "base" and task.verify_before_refinement),
                    checkpoint_key=key,
                    checkpoint_guidance=guidance,
                    seed_draft=seed,
                )
            except Exception as exc:
                self.errors[run_id] = exc
                (rollout_dir / "trajectory.txt").write_text(
                    f"[ERROR] {type(exc).__name__}: {exc}"[:1000],
                    encoding="utf-8",
                )
                if run_id.startswith("c"):
                    raise
                return rollout_dir
            self.actors[run_id] = actor
            (rollout_dir / "patch.diff").write_bytes(patch)
            (rollout_dir / "trajectory.txt").write_text(
                log or "[OBSERVATION] No command was run.",
                encoding="utf-8",
            )
            return rollout_dir

        def delivered(self, run_dir):
            path = run_dir / "patch.diff"
            return path.is_file() and path.stat().st_size > 0

        def trajectory(self, run_dir, *, obs_trunc):
            return (run_dir / "trajectory.txt").read_text(encoding="utf-8")[-obs_trunc:]

        def deliverable_text(self, run_dir):
            path = run_dir / "patch.diff"
            return (
                path.read_bytes()[:8000].decode("utf-8", "replace")
                if path.is_file()
                else ""
            )

    class GatewayProposer(Proposer):
        def call(self, mission, context_dir, label, **kwargs):
            role = "composition" if label.startswith("c") else "proposal"
            context = Path(context_dir)
            workspace = context / "harness"
            candidate = label.split(".", 1)[0]
            draft = task.checkpoints.get(f"harness2/{candidate}")
            if draft is not None and draft.patch and draft.guidance is not None:
                budget.remaining()
                (workspace / PROMPT_FILE).write_text(draft.guidance, encoding="utf-8")
                return Reply(
                    label=label,
                    text="<notes>Resuming the saved candidate guidance.</notes>",
                    ok=True,
                    attempts=0,
                    cached=True,
                    workspace=workspace,
                )
            documents = {}
            for folder in ("rollouts", "deliverables", "pool", "decisions"):
                for evidence in sorted((context / folder).rglob("*")):
                    if evidence.is_file() and evidence.suffix in {".md", ".diff"}:
                        documents[str(evidence.relative_to(context))] = (
                            evidence.read_text(
                                encoding="utf-8",
                            )[-5000:]
                        )
            messages = [
                {"role": "system", "content": EDITOR_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "seed": task.seed,
                            "mission": mission,
                            "task": task.instructions,
                            "current_guidance": (workspace / PROMPT_FILE).read_text(
                                encoding="utf-8"
                            ),
                            "evidence": documents,
                        }
                    ),
                },
            ]
            try:
                completion = budget.complete(executor.gateway, role, messages)
            except ProviderExhausted as exc:
                if role == "composition":
                    raise
                raise ProposerError(str(exc), attempts=1) from exc
            try:
                proposal = json.loads(completion.content)
                prompt, notes = proposal["system_prompt"], proposal["notes"]
                if (
                    not isinstance(prompt, str)
                    or not isinstance(notes, str)
                    or len(prompt) > 6000
                ):
                    raise ValueError("Invalid harness proposal")
            except (ValueError, KeyError, TypeError):
                return Reply(label=label, text="", ok=False, attempts=1)
            (workspace / PROMPT_FILE).write_text(prompt, encoding="utf-8")
            return Reply(
                label=label,
                text=f"<notes>{notes[:1500]}</notes>",
                ok=True,
                attempts=1,
                workspace=workspace,
            )

    with TemporaryDirectory(prefix="github-harness2-") as temporary:
        root = Path(temporary)
        adapter = Adapter(root)
        tree.write_tree(surface, initial, adapter.base_harness())
        task_id = f"{task.base_sha}-{task.seed}"
        base = adapter.execute(task_id, adapter.base_harness(), "base")
        saved_base = task.checkpoints.get("harness2/base")
        base_error = adapter.errors.get("base")
        if base_error and (
            saved_base is not None or isinstance(base_error, (ProviderExhausted, NeedsClarification))
        ):
            raise base_error
        if saved_base is not None and saved_base.patch and adapter.delivered(base):
            adapter.seed_draft = replace(
                adapter.resumed_base or saved_base,
                patch=(base / "patch.diff").read_bytes(),
            )
        initial_candidate = base_failure = None
        initial_seconds = 0.0
        rejected_patch = None
        if task.verify_before_refinement and adapter.delivered(base):
            patch = (base / "patch.diff").read_bytes()
            started = time.monotonic()
            try:
                verified = executor._verify(task, archive, budget, patch, actor=adapter.actors["base"])
            except ExecutionError as error:
                initial_seconds = time.monotonic() - started
                reason = (error.__cause__ or error) if isinstance(error, AttemptRejected) else error
                rejected = isinstance(reason, (_CandidateOutputError, _VerificationRejected))
                if rejected:
                    outcome = "rejected"
                elif isinstance(reason, Cancelled):
                    outcome = "cancelled"
                elif isinstance(reason, LimitExceeded):
                    outcome = "budget_exhausted"
                else:
                    outcome = "infrastructure_error"
                with (base / "trajectory.txt").open("a") as stream:
                    stream.write("\n[VERIFICATION] " + str(reason)[:800])
                initial_candidate = CandidateEvidence(
                    "base", hashlib.sha256(patch).hexdigest(), adapter.trajectory(base, obs_trunc=5000),
                    str(reason)[:1000], VerificationEvidence(outcome, initial_seconds),
                )
                if not rejected:
                    error.refinement = RefinementEvidence(
                        HARNESS2_REVISION, task.seed, task.repository, task.instructions,
                        {"base": initial[PROMPT_FILE]}, (), (initial_candidate,),
                    )
                    raise
                base_failure, rejected_patch = error, patch
            else:
                evidence = CandidateEvidence(
                    "base", verified.patch_digest, adapter.trajectory(base, obs_trunc=5000),
                    verification=VerificationEvidence("passed", time.monotonic() - started),
                )
                return replace(verified, refinement=RefinementEvidence(
                    HARNESS2_REVISION, task.seed, task.repository, task.instructions,
                    {"base": initial[PROMPT_FILE]}, (), (evidence,), selected_candidate="base",
                ))
        scope = nullcontext()
        if task.verify_before_refinement:
            # An early check failure can underestimate a full verification pass.
            # Docker removes a timed-out rollout container before handing off to verification.
            cleanup_seconds = 5 if isinstance(executor.runner, DockerRunner) else 0
            scope = budget.reserve_verification(
                seconds=max(0.5, 1.5 * initial_seconds, budget.remaining() / 4) + cleanup_seconds,
                commands=_verification_commands(task, budget),
            )
        result = refinement_limit = None
        try:
            with scope:
                result = recursion.run_sequential(
                    task_id,
                    1,
                    [RunView("base", "base", base, True, adapter.delivered(base))],
                    adapter=adapter,
                    prop=GatewayProposer(channel),
                    work_dir=root / "recursion",
                    run_id_of=lambda label: label,
                    base_tree=initial,
                    propose_workers=1,
                    rollout_workers=executor.limits.concurrent_probes,
                )
        except LimitExceeded as error:
            if not task.verify_before_refinement:
                raise
            refinement_limit = error

        adopted = result.finals[-1] if result else None
        if adopted in adapter.errors:
            error = adapter.errors[adopted]
            if not task.verify_before_refinement or not isinstance(error, LimitExceeded):
                raise error
            refinement_limit, adopted = error, None
        if task.verify_before_refinement:
            adopted_patch = root / "rollouts" / str(adopted) / "patch.diff"
            if not adopted_patch.is_file() or adopted_patch.read_bytes() in (b"", rejected_patch):
                adopted = next((
                    label for label in sorted(adapter.actors)
                    if label != "base" and adapter.delivered(root / "rollouts" / label)
                    and (root / "rollouts" / label / "patch.diff").read_bytes() != rejected_patch
                ), None)
        candidates = []
        labels = result.rollouts if result else dict.fromkeys((*adapter.actors, *adapter.errors))
        for label in labels:
            if label == "base" and initial_candidate is not None:
                candidates.append(initial_candidate)
                continue
            directory = root / "rollouts" / label
            candidate = directory / "patch.diff"
            candidates.append(
                CandidateEvidence(
                    label,
                    hashlib.sha256(candidate.read_bytes()).hexdigest()
                    if candidate.is_file()
                    else None,
                    adapter.trajectory(directory, obs_trunc=5000),
                    str(adapter.errors.get(label, ""))[:1000],
                )
            )
        stages = tuple(result.to_dict()["stages"]) if result else ()
        if refinement_limit:
            stages += ({"label": "refinement-budget", "execution_failed": True, "error": str(refinement_limit)},)
        evidence = RefinementEvidence(
            HARNESS2_REVISION,
            task.seed,
            task.repository,
            task.instructions,
            adapter.guidance | {
                label: components[PROMPT_FILE] for label, components in result.trees.items()
            } if result else adapter.guidance,
            stages,
            tuple(candidates),
            selected_candidate=adopted,
        )
        if adopted is None:
            error = refinement_limit or base_failure or _CandidateOutputError("Refinement produced no candidate patch")
            error.refinement = evidence
            raise error
        patch = (root / "rollouts" / adopted / "patch.diff").read_bytes()
        resumed_base = (
            (adapter.seed_draft.patch, adapter.actors["base"])
            if adapter.seed_draft is not None and base_failure is None
            else None
        )
        return (
            patch,
            evidence,
            adapter.actors[adopted],
            resumed_base,
        )

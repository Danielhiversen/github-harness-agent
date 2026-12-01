"""A replay arm for the qualification runner. Emit only the result on stdout."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .answers import AlreadySatisfied, exact_line_request
from .executor import (
    DockerRunner,
    Harness2Executor,
    Limits,
    PlainExecutor,
    TaskSnapshot,
)
from .providers import ModelGatewayClient
from .activity import token_counts
from .first_pr import FIRST_PR_REGRESSION_INSTRUCTIONS, has_bug_label, reproducible_bug
from .issue_context import issue_source_context
from .task_context import build_task_context
from .test_updates import first_pr_test_runner


def usage_observer(path):
    """Append each call separately so a timed-out replay retains completed work."""
    path.touch()

    def observe(call, phase, role, provider, model, usage=None):
        if phase == "attempt":
            return
        if phase in {"upstream_start", "upstream_finish"}:
            record = {"upstream": {**usage, "exchange": call, "role": role}}
        elif phase == "read_metrics":
            record = {"reads": [call, usage["read_requests"], usage["repeat_reads"]]}
        else:
            inputs, outputs, complete = token_counts(usage)
            record = [call, inputs, outputs, complete]
            if usage and "cached_input_tokens" in usage:
                record.append(usage["cached_input_tokens"])
        line = json.dumps(record) + "\n"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)

    return observe


class ReplayOutputError(ValueError):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["plain", "harness2"])
    arm = parser.parse_args().arm
    case = json.load(sys.stdin)
    meter = os.environ.get("HARNESS_REPLAY_USAGE_FILE")
    observer = usage_observer(Path(meter)) if meter else None
    lane = case.get("lane", "patch")
    backend = Harness2Executor if arm == "harness2" else PlainExecutor
    runtime = case.get("worker_runtime", "runsc")
    if lane == "discussion":
        from .discussion_replay import FrozenGateway

        gateway = FrozenGateway(case["discussion"].get("model_turns", ()))
    else:
        gateway = ModelGatewayClient.from_env()
    executor = backend(
        DockerRunner(case["worker_image"], runtime=runtime),
        gateway,
        Limits(**case.get("limits", {})),
        verification_runner=(
            DockerRunner(case["verification_image"], runtime=runtime)
            if "verification_image" in case else None
        ),
    )
    try:
        result = run_case(case, arm, executor, observer)
    except ReplayOutputError as error:
        raise SystemExit(str(error)) from None
    if lane == "discussion":
        gateway.verify_consumed()
    write_result(result)


def write_result(result):
    if isinstance(result, bytes):
        sys.stdout.buffer.write(result)
    else:
        print(json.dumps(result))


def run_case(case, arm, executor, observer=None):
    lane = case.get("lane", "patch")
    if lane == "discussion":
        from .discussion_replay import replay_discussion

        return replay_discussion(case, arm, executor, observer)
    checkout = Path(case["checkout"])
    if "title" in case:
        title, body = case["title"], case.get("body", "")
        issue_text = f"{title}\n\n{body}"
    else:
        issue_text = case["instructions"]
        title, _, body = issue_text.partition("\n")
    checks = tuple(tuple(c) for c in case["checks"])
    runner = case.get("regression_runner", ())
    require_regression = first_pr_test_runner(checks, runner) and (
        has_bug_label(case.get("labels", ()), case.get("bug_label", "bug"))
        or reproducible_bug(title, body)
    )
    if lane == "answer":
        require_regression = False
    instructions = case.get("instructions", issue_text)
    existing_line = exact_line_request(instructions, case.get("bot_login", "")) if lane == "patch" else None
    if require_regression:
        instructions += FIRST_PR_REGRESSION_INSTRUCTIONS
    context = build_task_context(
        instructions,
        repository_guide=case.get("repository_guide", ""),
        issue_source=issue_source_context(checkout, case["base_sha"], issue_text),
    )
    snapshot = TaskSnapshot(
        case["repository"],
        case["base_sha"],
        context.instructions,
        checks,
        seed=case.get("seed", 0),
        protected_paths=tuple(case.get("protected_paths", ())),
        repository_guidance=case.get("reviewed_guidance", ""),
        context=context,
        require_new_tests=require_regression,
        first_pr_regression=require_regression,
        regression_base=case["base_sha"] if require_regression else None,
        regression_runner=tuple(runner),
        observe_model=observer,
        use_codex=case.get("use_codex", False),
        required_existing_line=existing_line,
        **({"answer_only": True} if lane == "answer" else {}),
    )
    if not snapshot.checks:
        raise ValueError("Required checks are missing")
    if lane == "answer":
        result = executor.answer(snapshot, checkout)
        return {
            "text": result.text, "citations": [asdict(item) for item in result.citations],
            "head": result.head,
        }
    result = executor.execute(snapshot, checkout)
    if isinstance(result, AlreadySatisfied):
        raise ReplayOutputError("Patch replay requires a verified patch. The pinned revision already satisfies the request.")
    return result.patch


if __name__ == "__main__":
    main()

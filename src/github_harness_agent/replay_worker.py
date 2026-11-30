"""A replay arm for the qualification runner. Emit only the verified patch on stdout."""

import argparse
import json
import os
import sys
from pathlib import Path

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
        inputs, outputs, complete = token_counts(usage)
        line = json.dumps([call, inputs, outputs, complete]) + "\n"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)

    return observe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["plain", "harness2"])
    arm = parser.parse_args().arm
    case = json.load(sys.stdin)
    meter = os.environ.get("HARNESS_REPLAY_USAGE_FILE")
    backend = Harness2Executor if arm == "harness2" else PlainExecutor
    runtime = case.get("worker_runtime", "runsc")
    executor = backend(
        DockerRunner(case["worker_image"], runtime=runtime),
        ModelGatewayClient.from_env(),
        Limits(**case.get("limits", {})),
        verification_runner=(
            DockerRunner(case["verification_image"], runtime=runtime)
            if "verification_image" in case else None
        ),
    )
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
    instructions = case.get("instructions", issue_text)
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
        context=context,
        require_new_tests=require_regression,
        first_pr_regression=require_regression,
        regression_base=case["base_sha"] if require_regression else None,
        regression_runner=tuple(runner),
        observe_model=usage_observer(Path(meter)) if meter else None,
    )
    if not snapshot.checks:
        raise ValueError("Required checks are missing")
    result = executor.execute(snapshot, checkout)
    sys.stdout.buffer.write(result.patch)


if __name__ == "__main__":
    main()

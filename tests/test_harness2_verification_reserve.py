import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_executor
from github_harness_agent import executor as backend
from github_harness_agent.executor import Harness2Executor, Limits
from github_harness_agent.rebase import git
from github_harness_agent.worker import ExecutionError, LimitExceeded


fixture = test_executor.fixture


class Gateway:
    def __init__(self):
        self.calls = []

    def complete(self, **request):
        self.calls.append(request)
        role = request["role"]
        tools = ()
        if role in {"proposal", "composition"}:
            content = json.dumps({"system_prompt": "Set the value to four.", "notes": "repair"})
        elif request["messages"][-1]["role"] == "user":
            guidance = request["messages"][0]["content"]
            value = 4 if "Set the value to four." in guidance else 9
            tools = ({"id": "edit", "function": {"name": "edit_file", "arguments": json.dumps({
                "path": "number.txt", "old_text": "3\n", "new_text": f"{value}\n",
            })}},)
            content = None
        else:
            content = "Done"
        return SimpleNamespace(
            role=role, route="fixture", model="deterministic", configured_model="deterministic",
            tool_calls=tools, content=content, usage={"input_tokens": 1, "output_tokens": 1},
        )


@pytest.mark.parametrize(("commands", "selected"), [(7, ("inv", "dom")), (10, ("c1",))])
def test_failed_base_keeps_command_and_time_reserve_for_final_verification(fixture, commands, selected):
    task, checkout, runner = fixture
    (checkout / "test_number.py").write_text(
        "from pathlib import Path\nassert Path('number.txt').read_text() in {'3\\n', '4\\n'}\n"
    )
    git(checkout, "add", "test_number.py")
    git(checkout, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "green base")
    head = git(checkout, "rev-parse", "HEAD").decode().strip()
    task = replace(task, base_sha=head, verify_before_refinement=True)
    gateway = Gateway()
    verifier = test_executor.FixtureRunner(checkout.parent / "verification")
    verifier.path.mkdir()
    limits = Limits(commands=commands, wall_time=45)
    result = Harness2Executor(runner, gateway, limits, verification_runner=verifier).execute(task, checkout)
    assert b"+4" in result.patch and result.checks[0].returncode == 0
    assert len(verifier.workspaces) == 3
    assert result.refinement.selected_candidate.startswith(selected)
    base = next(candidate for candidate in result.refinement.candidates if candidate.label == "base")
    assert base.patch_digest and base.error and base.verification.outcome == "rejected"
    assert base.verification.seconds >= 0
    optional_timeout = next(call["timeout"] for call in gateway.calls if call["role"] == "proposal")
    assert optional_timeout < limits.wall_time - 5


def test_initial_verification_infrastructure_failure_does_not_propose(fixture):
    task, checkout, runner = fixture
    task = replace(task, checks=((sys.executable, "-c", "raise SystemExit(126)"),), verify_before_refinement=True)
    gateway = Gateway()
    with pytest.raises(ExecutionError) as failure:
        Harness2Executor(runner, gateway).execute(task, checkout)
    assert {call["role"] for call in gateway.calls} == {"coding"}
    base, = failure.value.refinement.candidates
    assert base.patch_digest and base.verification.outcome == "infrastructure_error"
    assert base.verification.seconds >= 0 and failure.value.refinement.selected_candidate is None


def test_refinement_scope_does_not_let_work_consume_verification_reserve(fixture, monkeypatch):
    task, _, _ = fixture
    now = [0.0]
    monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=lambda: now[0]))
    limits = Limits(commands=3, wall_time=30)
    budget = backend._Budget(limits, lambda: False, task)
    with budget.reserve_verification(seconds=8, commands=2):
        assert budget.remaining() == 22
        budget.claim("model request", limits.model_requests)
        budget.claim("command", limits.commands)
        with pytest.raises(LimitExceeded):
            budget.claim("command", limits.commands)
        now[0] = 22
        with pytest.raises(LimitExceeded):
            budget.remaining()
    assert budget.remaining() == 8 and budget.commands_remaining() == 2
    assert budget.model_requests_remaining() == limits.model_requests - 1

import sys
from dataclasses import replace

import pytest

from github_harness_agent.executor import GroupProofMissing, PlainExecutor
from github_harness_agent.review_groups import configured_groups, group_proof
import test_executor
from test_executor import ScriptedGateway


fixture = test_executor.fixture


@pytest.mark.parametrize("unchanged", [False, True])
def test_group_requires_two_independent_red_green_assertions(fixture, tmp_path, unchanged):
    task, source, runner = fixture
    external = tmp_path / "test_contract.py"
    external.write_text(
        "from pathlib import Path\n"
        "def value(): return int(Path('number.txt').read_text())\n"
        "def test_even(): assert value() % 2 == 0\n"
        + ("def test_second(): assert value() > 0\n" if unchanged else "def test_second(): assert value() > 3\n")
    )
    commands = [(sys.executable, "-m", "pytest", "-q", f"{external}::{name}")
                for name in ("test_even", "test_second")]
    config = {"related": {key: list(cmd) for key, cmd in zip(("first", "second"), commands)}}
    group = configured_groups(config, list(config["related"].values()))["related"]
    task = replace(task, verify_base_first=True, pull_checks=tuple(commands),
                   group_selectors=tuple(group.items()))
    gateway = ScriptedGateway("open('number.txt','w').write('4\\n')")
    worker = PlainExecutor(runner, gateway)
    patch = b"diff --git a/number.txt b/number.txt\n--- a/number.txt\n+++ b/number.txt\n@@ -1 +1 @@\n-3\n+4\n"
    if unchanged:
        with pytest.raises(GroupProofMissing):
            worker.verify_patch(task, source, patch)
    else:
        result = worker.verify_patch(task, source, patch)
        assert set(result.group_proofs) == set(group)
        assert "test_even" in result.group_proofs["first"] and "test_second" in result.group_proofs["second"]


def test_group_refuses_ambiguous_reports_or_unregistered_commands():
    with pytest.raises(ValueError, match="configured pull check"):
        configured_groups({"group": {"first": ["cmd"], "second": ["cmd2"]}}, [])
    case = '<testcase classname="parser" name="test_parse">{}</testcase>'
    red = case.format('<failure message="AssertionError: false"/>')
    green = case.format("")
    assert group_proof(f"<testsuite>{red}</testsuite>", f"<testsuite>{green}{green}</testsuite>") is None
    assert group_proof(f"<testsuite>{red.replace('AssertionError', 'ImportError')}</testsuite>",
                       f"<testsuite>{green}</testsuite>") is None

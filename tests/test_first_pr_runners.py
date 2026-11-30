import shutil
import sys

import pytest

from github_harness_agent.executor import ExecutionError, PlainExecutor, TaskSnapshot
from github_harness_agent.rebase import git
from github_harness_agent.review_solver import patch_for
from test_executor import FixtureRunner
from test_regression_gate import commit


def verify(tmp_path, path, before, after, test_path, test, checks, runner=()):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "-q")
    (checkout / path).write_text(before)
    sha = commit(checkout, "baseline")
    patch = patch_for({path: before, test_path: ""}, {path: after, test_path: test})
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    task = TaskSnapshot(
        "owner/repo", sha, "Fix the reported bug", checks, require_new_tests=True,
        first_pr_regression=True, regression_base=sha, regression_runner=runner,
    )
    return PlainExecutor(FixtureRunner(sandbox), None).verify_patch(task, checkout, patch)


@pytest.mark.skipif(not shutil.which("node"), reason="requires node:test")
@pytest.mark.parametrize(("suffix", "case"), [("test.js", "assertion"), ("spec.ts", "assertion"),
                                              ("test.js", "setup"), ("test.js", "vacuous")])
def test_node_first_pr_assertion_on_original_and_fixed_production(tmp_path, suffix, case):
    before = "module.exports = 1;\n"
    after = "module.exports = 2;\n"
    setup = ""
    assertion = "assert.equal(value, 2)"
    if case == "setup":
        setup = "before(() => assert.equal(value, 2));\n"
        assertion = "assert.ok(true)"
    if case == "vacuous":
        assertion = "assert.ok(value)"
    test = (
        "const {test, before} = require('node:test');\n"
        "const assert = require('node:assert/strict');\n"
        "const value = require('./value.js');\n" + setup +
        f"test('reads the corrected value', () => {assertion});\n"
    )
    args = (tmp_path, "value.js", before, after, "value." + suffix, test, (("node", "--test"),))
    if case == "assertion":
        result = verify(*args)
        assert "reads_the_corrected_value" in result.checks[-1].output
    else:
        with pytest.raises(ExecutionError, match="Setup, import|tests also pass"):
            verify(*args)


def test_configured_regression_adapter_runs_on_both_go_checkouts(tmp_path):
    # Exercise the trusted image adapter protocol independently of the host toolchain.
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        "from pathlib import Path\n"
        "import sys, xml.etree.ElementTree as ET\n"
        "report, test_path = sys.argv[1:]\n"
        "assert test_path == 'value_test.go' and 'func TestValue(' in Path(test_path).read_text()\n"
        "passed = 'return 2' in Path('value.go').read_text()\n"
        "suite = ET.Element('testsuite')\n"
        "case = ET.SubElement(suite, 'testcase', classname='sample', name='TestValue')\n"
        "if not passed: ET.SubElement(case, 'failure', message='AssertionError: wrong value')\n"
        "ET.ElementTree(suite).write(report)\n"
        "sys.exit(0 if passed else 1)\n"
    )
    before = "package sample\nfunc Value() int { return 1 }\n"
    test = 'package sample\nimport "testing"\nfunc TestValue(t *testing.T) { if Value() != 2 { t.Error("wrong value") } }\n'
    result = verify(
        tmp_path, "value.go", before, before.replace("return 1", "return 2"),
        "value_test.go", test, ((sys.executable, "-c", "pass"),), (sys.executable, str(adapter)),
    )
    assert "TestValue" in result.checks[-1].output


def test_verification_protects_the_configured_regression_adapter(tmp_path):
    with pytest.raises(ExecutionError, match="protected path: proof.py"):
        verify(tmp_path, "proof.py", "version = 1\n", "version = 2\n",
               "test_change.py", "def test_version():\n    assert 1 == 1\n",
               ((sys.executable, "-c", "pass"),), (sys.executable, "./proof.py"))


def test_first_pr_runner_detection():
    from github_harness_agent.test_updates import first_pr_test_runner

    assert first_pr_test_runner((("node", "--test"),), ())
    assert first_pr_test_runner((("pytest",),), ())
    assert first_pr_test_runner((("go", "test", "./..."),), ("/usr/bin/go-proof",))
    assert not first_pr_test_runner((("npm", "run", "lint"),), ())
    for malformed in ("run-tests", [""], [None]):
        with pytest.raises(ValueError, match="regression_runner"):
            first_pr_test_runner((("pytest",),), malformed)


def test_node_focused_command_preserves_runtime_flags_and_owns_report_and_selection():
    from github_harness_agent.test_updates import first_pr_test_runner, focused_first_pr_tests

    check = ("node", "--require", "./setup.cjs", "--test", "--test-reporter", "tap",
             "--import=tsx", "--experimental-strip-types", "--loader", "./loader.mjs", "other.spec.ts")
    assert first_pr_test_runner((check,), ())
    focused = focused_first_pr_tests((check,), ("value.spec.ts",), "report.xml", ())
    assert focused[:8] == ("node", "--require", "./setup.cjs", "--import=tsx",
                           "--experimental-strip-types", "--loader", "./loader.mjs", "--test")
    assert focused[-3:] == ("--test-reporter-destination=report.xml", "--", "value.spec.ts")
    assert "other.spec.ts" not in focused and "tap" not in focused
    assert not first_pr_test_runner((("node", "tool.js", "--test"),), ())


@pytest.mark.skipif(not shutil.which("node"), reason="requires node:test")
def test_node_preload_is_active_for_both_focused_runs(tmp_path):
    preload = tmp_path / "preload.cjs"
    preload.write_text("globalThis.readValue = obj => obj.value;\n")
    before = "exports.value = 1;\n"
    test = (
        "const test = require('node:test');\nconst assert = require('node:assert/strict');\n"
        "test('uses preload', () => assert.equal(readValue(require('./value.js')), 2));\n"
    )
    result = verify(tmp_path, "value.js", before, "exports.value = 2;\n", "value.spec.ts",
                    test, (("node", "--test", "--require", str(preload)),))
    assert "uses_preload" in result.checks[-1].output

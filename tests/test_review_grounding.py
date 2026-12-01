import pytest

from github_harness_agent.controller import git, ground_review_change
from github_harness_agent.executor import CheckEvidence
from github_harness_agent.review_grounding import named_regression_witness
from github_harness_agent.reviews import Feedback


SOURCE = """def parse_offset(offset):
    # Preserve the caller's original offset.
    if offset is None:
        return 0
    return round(offset, 2)
"""


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "-q")

    def commit(**files):
        for name, source in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
        git(tmp_path, "add", ".")
        git(tmp_path, "-c", "user.name=T", "-c", "user.email=t@example.test", "commit", "-qm", "change")
        return git(tmp_path, "rev-parse", "HEAD").decode().strip()

    return tmp_path, commit, commit(**{"parser.py": SOURCE})


@pytest.mark.parametrize(("before", "after", "line", "body", "expected"), [
    ("return round(offset, 2)", "return round(offset, 3)", 4, "Keep a missing offset as `None`.", False),
    ("return round(offset, 2)", "logger.info('missing offset and None')\n    return round(offset, 2)",
     4, "Keep a missing offset as `None`.", False),
    ("return 0", "return    0", 4, "Keep a missing offset as `None`.", False),
    ("return 0", "return 0  # Keep a missing offset as None", 4, "Keep a missing offset as `None`.", False),
    ("return 0\n    return round(offset, 2)", "return 0  # Existing fallback\n    return round(offset, 3)",
     4, "Use a nullable default for missing values.", False),
    ("return 0", "return None", 4, "Keep a missing offset as `None`.", True),
    ("return 0", "return 2", 4, "Keep a missing offset as `None`.", False),
    ("return round(offset, 2)", "return round(offset, 3)", None, "In parser.py, keep missing offsets as None.", False),
    ("return 0", "return None", None, "In parser.py, keep missing offsets as `None`.", True),
    ("return round(offset, 2)", "return round(offset, 3)", 4, "Correct the `round` call for timezone offsets.", True),
    ("# Preserve the caller's original offset.", "# Missing offsets are not timezone offsets.", 2,
     "Clarify the comment about missing offsets.", True),
    ("# Preserve the caller's original offset.", "# Missing offsets are not timezone offsets.", 2,
     "Clarify the comment and preserve missing offsets.", False),
])
def test_review_grounding_requires_a_relevant_behavior_change(repository, before, after, line, body, expected):
    path, commit, parent = repository
    candidate = commit(**{"parser.py": SOURCE.replace(before, after)})
    feedback = Feedback("review", "thread", 1 if line else None, body, "alice", "parser.py" if line else None, line)

    assert bool(ground_review_change(path, parent, candidate, feedback)) is expected


def test_green_unrelated_test_does_not_address_production_request(repository):
    path, commit, parent = repository
    candidate = commit(**{"tests/test_other.py": "def test_other_behavior():\n    assert 1\n"})
    feedback = Feedback("review", "thread", 1, "Update production code and add a new regression test.",
                        "alice", "parser.py", 4)

    assert ground_review_change(path, parent, candidate, feedback, verified_new_tests=True) is None


def test_comment_only_javascript_hunk_is_not_a_code_fix(repository):
    path, commit, _ = repository
    parent = commit(**{"parser.js": "export function parse(value) { return value; } // old comment\n"})
    candidate = commit(**{"parser.js": "export function parse(value) { return value; } // clarified comment\n"})
    feedback = Feedback("review", "thread", 1, "Preserve missing offsets.", "alice", "parser.js", 1)

    assert ground_review_change(path, parent, candidate, feedback) is None


@pytest.mark.parametrize("text", ["inline updated", "different wording"])
@pytest.mark.parametrize("name", ["readme.md", "note.txt"])
def test_named_file_literal_needs_the_requested_text(repository, text, name):
    path, commit, _ = repository
    parent = commit(**{name: "old inline\n"})
    candidate = commit(**{name: text + "\n"})
    feedback = Feedback("review", "thread", 1, f"Change {name} to contain 'inline updated'.", "alice", name, 1)

    assert bool(ground_review_change(path, parent, candidate, feedback)) is (text == "inline updated")


@pytest.mark.parametrize("value", ["three\n", "four\n", "three\nfour\n"])
def test_named_scalar_file_requires_the_requested_value(repository, value):
    path, commit, _ = repository
    parent = commit(value="two\n")
    candidate = commit(value=value)
    feedback = Feedback("comment", "thread", None, "Change the value to three instead.", "alice")
    assert bool(ground_review_change(path, parent, candidate, feedback)) is (value == "three\n")


def test_requested_test_only_change_needs_a_matching_named_regression(repository):
    path, commit, parent = repository
    candidate = commit(**{"tests/test_parser.py": "def test_missing_offset():\n    assert parse_offset(None) is None\n"})
    feedback = Feedback(
        "review", "thread", 1,
        "Add a regression test for a missing offset. A test-only change in a new test module is sufficient.",
        "alice", "parser.py", 4,
    )
    proof = "Observed baseline failure: test_missing_offset (assertion failure). Passing candidate: the same test passed."
    checks = (
        CheckEvidence(("pytest",), 0, proof.replace("test_missing_offset", "test_untrusted")),
        CheckEvidence(("verify-regression", "old"), 0, proof),
    )

    assert ground_review_change(path, parent, candidate, feedback, verified_new_tests=True) is None
    assert ground_review_change(path, parent, candidate, feedback, verified_new_tests=True, regression_test="test_other") is None
    assert named_regression_witness(checks) == "test_missing_offset"
    grounded = ground_review_change(path, parent, candidate, feedback, verified_new_tests=True,
                                    regression_test=named_regression_witness(checks))
    assert "tests/test_parser.py" in grounded["behavior"]
    assert "`test_missing_offset` failed by assertion" in grounded["behavior"]

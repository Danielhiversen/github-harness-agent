import json
import sys

import pytest

from github_harness_agent.qualify import ARMS, record_scores, replay, replay_usage, report
from github_harness_agent.replay_worker import usage_observer


def test_release_gate_requires_matched_issues_and_correction_time():
    ledger = [
        dict(case=i, arm=a, code=f"{a}-{i}", seconds=3, status="produced")
        for i in range(20)
        for a in ARMS
    ]
    scores = [
        dict(
            code=r["code"], accepted=True, correction_minutes=2 + (r["arm"] == "plain")
        )
        for r in ledger
    ]
    results = report(ledger, scores)
    assert results["harness2"]["passes_replay_gate"]
    assert not results["plain"]["passes_replay_gate"]
    with pytest.raises(ValueError):
        report(ledger, scores[:-1])


def test_measure_failed_runs_and_only_recommend_affordable_refinement():
    ledger = []
    scores = []
    for arm in ARMS:
        for case in range(20):
            accepted = case < (10 if arm == "harness2" else 9)
            code = f"{arm}-{case}"
            ledger.append(
                dict(
                    case=case,
                    arm=arm,
                    code=code,
                    seconds=1,
                    status="produced" if accepted else "failed",
                    token_usage=dict(
                        input_tokens=90, output_tokens=10, incomplete_calls=0
                    ),
                )
            )
            scores.append(dict(code=code, accepted=accepted, correction_minutes=1))
    result = report(ledger, scores, max_tokens_per_fix=200)
    assert result["harness2"]["tokens_per_accepted_fix"] == 200
    assert result["recommended_backend"] == "harness2"
    assert (
        report(ledger, scores, max_tokens_per_fix=199)["recommended_backend"] == "plain"
    )
    ledger[-1]["token_usage"] = None
    result = report(ledger, scores, max_tokens_per_fix=200)
    assert result["recommended_backend"] == "plain"
    assert result["harness2"]["tokens_per_accepted_fix"] is None


def test_replay_meter_recovers_reported_counts_after_interruption(tmp_path):
    path = tmp_path / "usage.jsonl"
    assert replay_usage(path) is None
    observe = usage_observer(path)
    observe("a", "start", "coding", None, None)
    observe("b", "start", "probe", None, None)
    observe(
        "a",
        "success",
        "coding",
        "route",
        "model",
        {"input_tokens": 8, "output_tokens": 5},
    )
    observe("a", "read_metrics", "coding", None, None, {"read_requests": 2, "repeat_reads": 1})
    assert replay_usage(path) == dict(
        input_tokens=8, output_tokens=5, incomplete_calls=1, read_requests=2, repeat_reads=1,
    )


def test_replay_meter_keeps_durable_attempt_counts_after_interruption_without_double_counting(tmp_path):
    path = tmp_path / "usage.jsonl"
    observe = usage_observer(path)
    observe("call", "start", "coding", None, None)
    begin = {"id": "attempt", "phase": "start", "provider": "route", "model": "model"}
    counts = {"input_tokens": 8, "output_tokens": 2, "cached_input_tokens": 4}
    end = {**begin, "phase": "finish", "outcome": "rejected", "usage": counts}
    for phase, event in (("upstream_start", begin), ("upstream_finish", end), ("upstream_finish", end)):
        observe("call", phase, "coding", "route", "model", event)
    interrupted = replay_usage(path)
    assert interrupted == {**counts, "incomplete_calls": 1, "attempt_trace": interrupted["attempt_trace"]}
    assert len(interrupted["attempt_trace"]) == 1
    observe("call", "end", "coding", None, None, counts)
    finished = replay_usage(path)
    assert finished == interrupted | {"incomplete_calls": 0}


def test_blind_score_import_preserves_identity_and_allows_partial_scoring(tmp_path):
    path = tmp_path / "blind-scorecard.json"
    path.write_text(json.dumps([{"code": "A", "case": 1, "lane": "answer", "accepted": None},
                                {"code": "B", "case": 1, "lane": "answer", "accepted": None}]))
    record_scores(tmp_path, [{"code": "A", "accepted": True}])
    assert json.loads(path.read_text())[0] == {"code": "A", "case": 1, "lane": "answer", "accepted": True}
    assert json.loads(path.read_text())[1]["accepted"] is None
    with pytest.raises(ValueError, match="blind identity"):
        record_scores(tmp_path, [{"code": "B", "lane": "patch"}])


def test_wrapper_usage_is_private_and_captured_even_on_failure(tmp_path):
    valid_patch = "--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-old\n+new\n"
    script = """import os, sys
from pathlib import Path
Path(os.environ["HARNESS_REPLAY_USAGE_FILE"]).write_text('["call", 8, 5, true]\\n')
print(sys.argv[2], end="")
sys.exit(int(sys.argv[1]))
"""
    commands = {
        arm: [sys.executable, "-c", script, str(int(arm == "plain")), valid_patch] for arm in ARMS
    }
    directory = tmp_path / "runs"
    replay(
        {
            "timeout_seconds": 30,
            "commands": commands,
            "issues": [{"id": 1, "input": {}}],
        },
        directory,
    )
    ledger = json.loads((directory / "private-ledger.json").read_text())
    for row in ledger:
        assert row["token_usage"] == dict(
            input_tokens=8, output_tokens=5, incomplete_calls=0
        )
        patch = (directory / "patches" / (row["code"] + ".patch")).read_bytes()
        assert patch == (b"" if row["arm"] == "plain" else valid_patch.encode())
    assert "token_usage" not in (directory / "blind-scorecard.json").read_text()


def test_explicit_replay_lanes_check_integrity_and_score_cost_separately(tmp_path):
    script = """import json, os, sys
from pathlib import Path
case = json.load(sys.stdin)
Path(os.environ['HARNESS_REPLAY_USAGE_FILE']).write_text('[\"call\", 8, 5, true]\\n')
if case['lane'] == 'patch':
    print('not a patch')
elif case['lane'] == 'answer':
    print(json.dumps(dict(text='The condition stops the retry.', head='a' * 40,
                         citations=[dict(path='app.py', start=2, end=2, quote='break')])))
else:
    print(json.dumps(dict(dispositions={'inline:1': 'fixed'}, replies=['inline:1'],
                         model_calls_after_restart=0)))
"""
    directory = tmp_path / "runs"
    replay({"timeout_seconds": 30, "commands": {
        arm: [sys.executable, "-c", script] for arm in ("baseline", "candidate")
    }, "cases": [
        {"id": "bad-patch", "lane": "patch", "input": {}},
        {"id": "answer", "lane": "answer", "input": {"base_sha": "a" * 40}},
        {"id": "discussion", "lane": "discussion", "input": {},
         "expected_dispositions": {"inline:1": "fixed", "review:2": "fixed"}},
    ]}, directory)
    ledger = json.loads((directory / "private-ledger.json").read_text())
    assert {row["status"] for row in ledger if row["lane"] == "patch"} == {"invalid"}
    scores = json.loads((directory / "blind-scorecard.json").read_text())
    for score in scores:
        score.update(accepted=score["lane"] == "answer", correction_minutes=1)
        if score["lane"] == "answer":
            score.update(correct=True, direct=True, supported=True)
        if score["lane"] == "discussion":
            score["unsupported_success_claims"] = 0
    result = report(ledger, scores)
    assert result["candidate"]["workloads"]["answer"]["tokens_per_correct_answer"] == 13
    assert not result["comparison"]["answer"]["passes_quality_gate"]
    assert result["candidate"]["workloads"]["discussion"]["actionable_findings"] == 2
    assert result["candidate"]["workloads"]["discussion"]["findings_with_expected_disposition"] == 1
    assert result["candidate"]["workloads"]["discussion"]["missing_replies"] == 1
    assert result["candidate"]["workloads"]["discussion"]["tokens_per_accepted_finding"] is None
    assert "expected_dispositions" not in (directory / "blind-scorecard.json").read_text()


def test_frozen_discussion_resumes_a_real_review_job_after_pushing(tmp_path):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from github_harness_agent.discussion_replay import replay_discussion
    from github_harness_agent.executor import PlainExecutor
    from github_harness_agent.rebase import git
    from test_executor import FixtureRunner
    from test_intake import pull
    from test_reviews import comment, connection, review, thread

    checkout = tmp_path / "frozen"
    checkout.mkdir()
    git(checkout, "init", "-q")
    (checkout / "readme.md").write_text("old inline\n")
    (checkout / "note.txt").write_text("old note\n")
    git(checkout, "add", ".")
    git(checkout, "-c", "user.name=Replay", "-c", "user.email=replay@example.test", "commit", "-qm", "base")
    sha = git(checkout, "rev-parse", "HEAD").decode().strip()
    git(checkout, "branch", "release/2", sha)
    git(checkout, "branch", "agent/feature", sha)
    discussion = review(7, body="Change note.txt to contain 'body updated'.")
    inline = thread("A", [comment(8, body="Change readme.md to contain 'inline updated'.")])
    inline.update(line=1, isOutdated=False)
    request = pull(3, "agent/feature", author="harness[bot]")
    request["base"]["sha"] = sha
    roles = []

    class Gateway:
        def complete(self, *, role, messages, **options):
            roles.append(role)
            calls = ()
            if messages[-1]["role"] == "user":
                selection = messages[-1]["content"].split("Review requests against this commit:\n")[1]
                body_selected = "body updated" in json.JSONDecoder().raw_decode(selection)[0][0]["body"]
                name, old, new = (
                    ("note.txt", "old note\n", "body updated\n") if body_selected
                    else ("readme.md", "old inline\n", "inline updated\n")
                )
                calls = ({"id": "edit", "function": {"name": "edit_file", "arguments": json.dumps({
                    "path": name, "old_text": old, "new_text": new,
                })}},)
            return SimpleNamespace(
                tool_calls=calls, content=None if calls else "Done", role=role,
                route="fixture", model="test", configured_model="test",
                usage={"input_tokens": 4, "output_tokens": 2},
            )

    def graph(field, value):
        return {"repository": {"pullRequest": {"state": "OPEN", "headRefOid": sha, field: value}}}

    frame = {
        "branch": "agent/feature",
        "rest": {"GET /repos/owner/repo/pulls/3": request,
                 "GET /repos/owner/repo/collaborators/maintainer/permission": {"permission": "maintain"}},
        "graphql": {"ReviewBodies": graph("reviews", connection([discussion])),
                    "ReviewThreads": graph("reviewThreads", connection([inline])),
                    "ReplyTarget": {"node": {"isResolved": False}}},
    }
    case = {"repository": "owner/repo", "checkout": str(checkout), "discussion": {
        "bot_login": "harness[bot]", "pull": 3,
        "start_time": datetime(2026, 1, 2, tzinfo=timezone.utc).timestamp(),
        "config": {"mode": "canary", "checks": [["true"]]},
        "initial": {"author": "harness[bot]", "branch": "agent/feature", "title": request["title"],
                    "body": "", "stage": "watch", "base": "release/2", "base_sha": sha,
                    "linked_issues": [], "threads": [], "seen": [], "adopted_at": None,
                    "allowed_ci_rounds": 0, "round": 0},
        "frames": [frame | {"interrupt_after_push": True},
                   frame | {"advance_seconds": 60, "restart": True},
                   frame | {"advance_seconds": 60},
                   frame | {"advance_seconds": 60, "restart": True}],
    }}
    result = replay_discussion(case, "plain", PlainExecutor(FixtureRunner(tmp_path), Gateway()))
    assert list(result["dispositions"].values()).count("addressed") == 2
    assert len(result["replies"]) == len(set(result["replies"])) == 2
    assert set(result["replied_revisions"]) == {
        key for key, disposition in result["dispositions"].items() if disposition == "addressed"
    }
    assert result["model_calls_after_restart"] == 2
    assert len(roles) == 4
    assert git(checkout, "rev-parse", "agent/feature").decode().strip() == sha


def test_frozen_artifacts_must_match_the_pinned_checkout(tmp_path):
    from github_harness_agent.controller import git
    from github_harness_agent.qualify import _artifact
    from test_mention_flow import commit

    git(tmp_path, "init", "-q")
    sha = commit(tmp_path, "value", "original\n")
    inputs = {"base_sha": sha, "checkout": str(tmp_path)}
    patch = b"diff --git a/value b/value\n--- a/value\n+++ b/value\n@@ -1 +1 @@\n-original\n+fixed\n"
    assert _artifact("patch", patch, inputs) == {}
    with pytest.raises(ValueError, match="frozen base"):
        _artifact("patch", patch.replace(b"-original", b"-wrong"), inputs)
    (tmp_path / "value").write_text("unverified\n")
    citation = {"path": "value", "start": 1, "end": 1, "quote": "unverified"}
    answer = {"head": sha, "text": "The value is unverified.", "citations": [citation]}
    with pytest.raises(ValueError, match="citations"):
        _artifact("answer", json.dumps(answer).encode(), inputs)
    assert git(tmp_path, "show", ":value") == b"original\n"

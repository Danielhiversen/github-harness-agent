"""Matched issue replay and blind adjudication. Run with python -m github_harness_agent.qualify."""

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ARMS = ("incumbent", "plain", "harness2")
ARTIFACTS = {
    "patch": ("patches", ".patch"),
    "answer": ("answers", ".json"),
    "discussion": ("discussions", ".json"),
}


def _merge_attempt_usage(calls, attempts):
    totals = {}
    for attempt in attempts:
        exchange = attempt.get("exchange")
        if not isinstance(exchange, str):
            continue
        usage = attempt.get("usage") or {}
        known = totals.setdefault(exchange, [None, None, None])
        if not isinstance(usage, dict):
            continue
        for index, key in enumerate(("input_tokens", "output_tokens", "cached_input_tokens")):
            count = usage.get(key)
            if type(count) is int and count >= 0:
                known[index] = (known[index] or 0) + count
    for exchange, (known_in, known_out, known_cached) in totals.items():
        inputs, outputs, complete, cached = calls.get(exchange, (None, None, False, None))

        def most_known(recorded, streamed):
            return max((value for value in (recorded, streamed) if value is not None), default=None)

        calls[exchange] = (most_known(inputs, known_in), most_known(outputs, known_out), complete,
                           most_known(cached, known_cached))


def replay_usage(path):
    if not path.exists():
        return None
    calls = {}
    attempts = {}
    reads = {}
    incomplete_record = False
    for line in path.read_bytes().splitlines():
        try:
            entry = json.loads(line)
            if isinstance(entry, dict) and "reads" in entry:
                call, total, repeats = entry["reads"]
                if not isinstance(call, str) or type(total) is not int or type(repeats) is not int or not 0 <= repeats <= total:
                    raise ValueError("invalid read counts")
                reads[call] = (total, repeats)
                continue
            if isinstance(entry, dict) and entry.get("upstream"):
                attempt = entry["upstream"]
                if isinstance(attempt.get("id"), str):
                    previous = attempts.get(attempt["id"], {})
                    if previous.get("phase") != "finish" or attempt.get("phase") == "finish":
                        attempts[attempt["id"]] = attempt
                    continue
                raise ValueError("invalid attempt ID")
            call, inputs, outputs, complete, *optional = entry
            cached = optional[0] if optional else None
            if not isinstance(call, str) or type(complete) is not bool or any(
                value is not None and (type(value) is not int or value < 0)
                for value in (inputs, outputs, cached)
            ) or (complete and None in (inputs, outputs)) or len(optional) > 1 or (
                cached is not None and (inputs is None or cached > inputs)
            ):
                raise ValueError("invalid counts")
            calls[call] = (inputs, outputs, complete, cached)
        except (AttributeError, TypeError, ValueError, UnicodeError):
            incomplete_record = True
    _merge_attempt_usage(calls, attempts.values())
    result = {
        "input_tokens": sum(inputs or 0 for inputs, _, _, _ in calls.values()),
        "output_tokens": sum(outputs or 0 for _, outputs, _, _ in calls.values()),
        "incomplete_calls": sum(not complete for _, _, complete, _ in calls.values()) + incomplete_record,
    }
    if any(cached is not None for _, _, _, cached in calls.values()):
        result["cached_input_tokens"] = sum(cached or 0 for _, _, _, cached in calls.values())
    if attempts:
        result["attempt_trace"] = list(attempts.values())
    if reads:
        result["read_requests"] = sum(total for total, _ in reads.values())
        result["repeat_reads"] = sum(repeats for _, repeats in reads.values())
    return result


def _safe_path(path):
    return isinstance(path, str) and bool(path) and not any(
        part in {"", ".", "..", ".git"} for part in path.split("/")
    ) and not any(ord(char) < 32 or char == "\\" for char in path)


def _valid_citation(item):
    return (
        isinstance(item, dict) and _safe_path(item.get("path"))
        and type(item.get("start")) is int and type(item.get("end")) is int
        and 0 < item["start"] <= item["end"]
        and isinstance(item.get("quote"), str) and bool(item["quote"].strip())
    )


def _artifact(lane, content, inputs):
    if lane == "patch":
        valid = subprocess.run(
            ("git", "apply", "--numstat"), input=content, capture_output=True, check=False,
        )
        if valid.returncode or not valid.stdout.strip():
            raise ValueError("invalid unified patch")
        if inputs.get("checkout") and inputs.get("base_sha"):
            sha = inputs["base_sha"]
            if not isinstance(sha, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha):
                raise ValueError("invalid frozen base")
            with tempfile.TemporaryDirectory() as temporary:
                env = {**os.environ, "GIT_INDEX_FILE": str(Path(temporary) / "index")}
                for argv, payload in ((("read-tree", sha), b""), (("apply", "--cached", "--check"), content)):
                    checked = subprocess.run(
                        ("git", "--no-replace-objects", *argv), cwd=inputs["checkout"],
                        input=payload, capture_output=True, env=env, timeout=15,
                    )
                    if checked.returncode:
                        raise ValueError("patch does not apply to the frozen base")
        return {}
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("invalid structured result")
    if lane == "answer":
        head, text, citations = (value.get(name) for name in ("head", "text", "citations"))
        if (
            not isinstance(head, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", head)
            or (inputs.get("base_sha") is not None and head != inputs["base_sha"])
            or not isinstance(text, str) or not text.strip()
            or not isinstance(citations, list) or not citations
            or not all(_valid_citation(citation) for citation in citations)
        ):
            raise ValueError("invalid answer structure")
        if checkout := inputs.get("checkout"):
            from functools import partial
            from .answers import pinned_git, pinned_lines, verified_citations

            git = partial(pinned_git, checkout, 10, lambda: False)
            if not verified_citations(citations, partial(pinned_lines, git, head)):
                raise ValueError("answer citations do not match the frozen checkout")
        return {}
    dispositions, replies, after_restart = (
        value.get(name) for name in ("dispositions", "replies", "model_calls_after_restart")
    )
    if (
        not isinstance(dispositions, dict)
        or any(not isinstance(outcome, str) or not outcome for outcome in dispositions.values())
        or not isinstance(replies, list) or any(not isinstance(revision, str) or not revision for revision in replies)
        or type(after_restart) is not int or after_restart < 0
    ):
        raise ValueError("invalid discussion outcome")
    reply_seconds = value.get("reply_seconds", [])
    pending_seconds = value.get("oldest_pending_seconds", 0)
    history = value.get("branch_history", [])
    duplicate_pushes = value.get("duplicate_pushes", 0)
    mention_jobs = value.get("mention_jobs", 0)
    replied = value.get("replied_revisions", replies)
    if not isinstance(replied, list) or any(not isinstance(key, str) or not key for key in replied):
        raise ValueError("invalid discussion reply revisions")
    if not isinstance(reply_seconds, list) or any(
        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
        for seconds in [*reply_seconds, pending_seconds]
    ):
        raise ValueError("invalid discussion timing")
    if not isinstance(history, list) or any(
        not isinstance(sha, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha) for sha in history
    ) or any(type(count) is not int or count < 0 for count in (duplicate_pushes, mention_jobs)):
        raise ValueError("invalid discussion branch evidence")
    return {
        "dispositions": dispositions,
        "replied_revisions": replied,
        "duplicate_replies": len(replies) - len(set(replies)),
        "model_calls_after_restart": after_restart,
        "oldest_pending_seconds": pending_seconds,
        "reply_seconds": reply_seconds,
        "branch_history": history,
        "duplicate_pushes": duplicate_pushes,
        "mention_jobs": mention_jobs,
    }


def replay(spec, output):
    cases = spec.get("cases", spec.get("issues"))
    arms = tuple(spec["commands"]) if "cases" in spec else ARMS
    if not cases or len({case["id"] for case in cases}) != len(cases) or len(arms) < 2:
        raise ValueError("Provide distinct cases and at least two comparison arms")
    if any(case.get("lane", "patch") not in ARTIFACTS for case in cases):
        raise ValueError("Unknown replay lane")
    output.mkdir(mode=0o700, exist_ok=False, parents=True)
    for lane in {case.get("lane", "patch") for case in cases}:
        (output / ARTIFACTS[lane][0]).mkdir()
    ledger = []
    for case in cases:
        lane = case.get("lane", "patch")
        strict = "cases" in spec or "lane" in case
        run_order = list(arms)
        secrets.SystemRandom().shuffle(run_order)
        for arm in run_order:
            code = secrets.token_hex(8)
            start = time.monotonic()
            details = {}
            # Trusted operator wrappers receive only the frozen task input, on stdin.
            # Each wrapper provisions a disposable worker without evaluation files.
            with tempfile.TemporaryDirectory() as tmp:
                usage_file = Path(tmp) / "usage.jsonl"
                try:
                    result = subprocess.run(
                        spec["commands"][arm],
                        cwd=tmp,
                        env={**os.environ, "HARNESS_REPLAY_USAGE_FILE": str(usage_file)},
                        input=json.dumps(case["input"] | ({"lane": lane} if strict else {})).encode(),
                        capture_output=True,
                        timeout=spec["timeout_seconds"],
                    )
                    artifact = result.stdout if result.returncode == 0 else b""
                    status = "produced" if artifact else "failed"
                    if artifact:
                        try:
                            details = _artifact(lane, artifact, case["input"])
                        except (TypeError, ValueError):
                            artifact, status = b"", "invalid"
                except subprocess.TimeoutExpired:
                    artifact, status = b"", "timeout"
                usage = replay_usage(usage_file)
            directory, suffix = ARTIFACTS[lane]
            (output / directory / f"{code}{suffix}").write_bytes(artifact)
            if lane == "discussion":
                expected = case.get("expected_dispositions", {})
                actual = details.pop("dispositions", {})
                replied = set(details.pop("replied_revisions", ()))
                requires_reply = {key for key, status in expected.items()
                                  if status in {"addressed", "fixed", "answered", "already_satisfied", "clarification"}}
                details["missing_replies"] = len(requires_reply - replied)
                details["completed_findings"] = sum(
                    expected[key] in {"addressed", "fixed", "answered", "already_satisfied"} and actual.get(key) == expected[key]
                    for key in requires_reply & replied
                )
                details["actionable_findings"] = len(expected)
                details["findings_with_expected_disposition"] = sum(
                    actual.get(revision) == disposition for revision, disposition in expected.items()
                )
                history = set(details.pop("branch_history", ()))
                details["lost_human_commits"] = len(set(case.get("expected_preserved_heads", ())) - history)
                if "expected_mention_jobs" in case:
                    details["mention_ownership_mismatches"] = abs(
                        case["expected_mention_jobs"] - details.get("mention_jobs", 0)
                    )
            ledger.append(
                dict(
                    case=case["id"],
                    arm=arm,
                    code=code,
                    lane=lane,
                    status=status,
                    token_usage=usage,
                    digest=hashlib.sha256(artifact).hexdigest(),
                    seconds=round(time.monotonic() - start, 2),
                    **details,
                )
            )
            (output / "private-ledger.json").write_text(json.dumps(ledger, indent=2))
    (output / "blind-scorecard.json").write_text(
        json.dumps(
            [
                dict(
                    code=row["code"],
                    case=row["case"],
                    lane=row["lane"],
                    accepted=None,
                    correction_minutes=None,
                    review_rounds=None,
                    quota_units=None,
                    fallback=None,
                    first_pass=None,
                    **({"correct": None, "direct": None, "supported": None} if row["lane"] == "answer" else {}),
                    **({"unsupported_success_claims": None} if row["lane"] == "discussion" else {}),
                )
                for row in ledger
            ],
            indent=2,
        )
    )


def _usage_summary(runs, accepted):
    metered = [run["token_usage"] for run in runs if run.get("token_usage") is not None]
    inputs = sum(row["input_tokens"] for row in metered)
    outputs = sum(row["output_tokens"] for row in metered)
    incomplete = len(runs) - sum(not row["incomplete_calls"] for row in metered)
    exchanges = {}
    for run_index, row in enumerate(metered):
        for attempt in row.get("attempt_trace", ()):
            if attempt.get("outcome") != "undispatched":
                key = run_index, attempt.get("exchange", attempt["id"])
                exchanges[key] = exchanges.get(key, 0) + 1
    return {
        "input_tokens": inputs,
        "output_tokens": outputs,
        "incomplete_usage_runs": incomplete,
        "upstream_attempts": sum(
            attempt.get("outcome") != "undispatched"
            for row in metered for attempt in row.get("attempt_trace", ())
        ),
        "fallback_attempts": sum(total - 1 for total in exchanges.values()),
        "read_requests": sum(row.get("read_requests", 0) for row in metered),
        "repeat_reads": sum(row.get("repeat_reads", 0) for row in metered),
        "cached_input_tokens": (
            sum(row.get("cached_input_tokens", 0) for row in metered)
            if any("cached_input_tokens" in row for row in metered) else None
        ),
    }, ((inputs + outputs) / accepted if accepted and not incomplete else None)


def _workload(lane, runs, scores):
    if lane == "answer" and any(
        any(type(score.get(field)) is not bool for field in ("correct", "direct", "supported"))
        for run, score in zip(runs, scores) if run["status"] == "produced"
    ):
        raise ValueError("Score correctness, directness and support for each produced answer")
    if lane == "answer" and any(
        score["accepted"] and not (score["correct"] and score["supported"])
        for score in scores
    ):
        raise ValueError("Accepted answers must be correct and supported")
    if lane == "discussion" and any(
        type(score.get("unsupported_success_claims")) is not int or score["unsupported_success_claims"] < 0
        for run, score in zip(runs, scores) if run["status"] == "produced"
    ):
        raise ValueError("Count unsupported success claims for each produced discussion")
    if lane == "discussion" and any(
        score["accepted"] and (
            run.get("findings_with_expected_disposition", 0) != run.get("actionable_findings", 0)
            or run.get("duplicate_replies") or run.get("duplicate_pushes") or run.get("lost_human_commits")
            or run.get("mention_ownership_mismatches") or run.get("missing_replies")
            or score.get("unsupported_success_claims")
        ) for run, score in zip(runs, scores)
    ):
        raise ValueError("Accepted discussions must cover every finding with supported, unique replies")
    accepted = sum(score["accepted"] for score in scores)
    completed = sorted(run["seconds"] for run in runs)
    denominator = accepted
    if lane == "answer":
        denominator = sum(
            run["status"] == "produced" and score.get("correct") is True and score.get("supported") is True
            for run, score in zip(runs, scores)
        )
    measured, ratio = _usage_summary(runs, denominator)
    summary = {
        "runs": len(runs), "accepted": accepted,
        "median_minutes": statistics.median(score["correction_minutes"] for score in scores),
        "median_seconds": statistics.median(completed),
        "p95_seconds": completed[math.ceil(len(completed) * .95) - 1],
        **measured,
        {"patch": "tokens_per_accepted_fix", "answer": "tokens_per_correct_answer",
         "discussion": "tokens_per_accepted_discussion"}[lane]: ratio,
    }
    for field in ("review_rounds", "quota_units", "fallback", "first_pass", "unsupported_success_claims"):
        values = [score[field] for score in scores if type(score.get(field)) in (int, float, bool)]
        if values:
            summary[field] = sum(values)
    if lane == "answer":
        summary.update({field: sum(score.get(field) is True for score in scores)
                        for field in ("correct", "direct", "supported")})
    if lane == "discussion":
        for field in ("actionable_findings", "findings_with_expected_disposition", "duplicate_replies",
                      "model_calls_after_restart", "duplicate_pushes", "lost_human_commits",
                      "mention_ownership_mismatches", "missing_replies"):
            summary[field] = sum(run.get(field, 0) for run in runs)
        count = sum(run.get("completed_findings", 0) for run, score in zip(runs, scores) if score["accepted"])
        summary["accepted_findings"] = count
        summary["tokens_per_accepted_finding"] = (
            (measured["input_tokens"] + measured["output_tokens"]) / count
            if count and not measured["incomplete_usage_runs"] else None
        )
        summary["oldest_pending_seconds"] = max(run.get("oldest_pending_seconds", 0) for run in runs)
        replies = sorted(seconds for run in runs for seconds in run.get("reply_seconds", ()))
        summary["p95_reply_seconds"] = replies[math.ceil(len(replies) * .95) - 1] if replies else None
    return summary


def _compare_revisions(reference, candidate):
    comparisons = {}
    matched_cases = sum(workload["runs"] for workload in candidate.values())
    ratios = {"patch": "tokens_per_accepted_fix", "answer": "tokens_per_correct_answer",
              "discussion": "tokens_per_accepted_discussion"}
    for lane, current in candidate.items():
        baseline = reference[lane]
        cost = current[ratios[lane]]
        base_cost = baseline[ratios[lane]]
        coverage = lane != "discussion" or (
            current["findings_with_expected_disposition"] == current["actionable_findings"]
            and not current["duplicate_replies"] and not current["duplicate_pushes"]
            and not current["lost_human_commits"] and not current.get("unsupported_success_claims")
            and not current["mention_ownership_mismatches"] and not current["missing_replies"]
        )
        quality = (
            matched_cases >= 20 and coverage and current["accepted"] >= baseline["accepted"]
            and current["median_minutes"] <= baseline["median_minutes"]
            and (lane != "answer" or current["correct"] >= baseline["correct"])
            and (lane != "patch" or current["runs"] >= 20)
        )
        lower_tokens = cost < base_cost if cost is not None and base_cost is not None else None
        comparisons[lane] = {
            "passes_quality_gate": quality, "lower_tokens_per_outcome": lower_tokens,
            "qualifies_as_token_optimization": quality and lower_tokens is True,
        }
    return comparisons


def report(ledger, scores, *, max_tokens_per_fix=None):
    if max_tokens_per_fix is not None and max_tokens_per_fix <= 0:
        raise ValueError("Maximum tokens per accepted fix must be positive")
    keyed = {r["code"]: r for r in scores}
    if len(keyed) != len(scores) or set(keyed) != {r["code"] for r in ledger}:
        raise ValueError("Score each run exactly once")
    cases = {r["case"] for r in ledger}
    arms = tuple(dict.fromkeys(r["arm"] for r in ledger))
    if (len(arms) < 2 or len(ledger) != len(cases) * len(arms)
        or {(r["case"], r["arm"]) for r in ledger} != {
        (c, a) for c in cases for a in arms
    } or len({(r["case"], r.get("lane", "patch")) for r in ledger}) != len(cases)
        or (all("lane" not in r for r in ledger) and set(arms) != set(ARMS))
    ):
        raise ValueError("Incomplete paired comparison")
    summary = {}
    for arm in arms:
        runs = [r for r in ledger if r["arm"] == arm]
        observations = [keyed[r["code"]] for r in runs]
        if any(
            type(s["accepted"]) is not bool
            or type(s["correction_minutes"]) not in (float, int)
            or not math.isfinite(s["correction_minutes"]) or s["correction_minutes"] < 0
            for s in observations
        ):
            raise ValueError("Complete the blind scorecard before unblinding")
        if any(
            s["accepted"] and r["status"] != "produced"
            for r, s in zip(runs, observations)
        ):
            raise ValueError("Failed executions cannot be accepted")
        workloads = {}
        for lane in dict.fromkeys(run.get("lane", "patch") for run in runs):
            selected = [run for run in runs if run.get("lane", "patch") == lane]
            workloads[lane] = _workload(lane, selected, [keyed[run["code"]] for run in selected])
        summary[arm] = {**workloads.get("patch", {}), "workloads": workloads}
    if {"baseline", "candidate"} <= set(arms):
        summary["comparison"] = _compare_revisions(
            summary["baseline"]["workloads"], summary["candidate"]["workloads"],
        )
    if not set(ARMS) <= set(arms) or "patch" not in summary["incumbent"]["workloads"]:
        return summary
    reference = summary["incumbent"]
    for arm in ARMS[1:]:
        result = summary[arm]
        result["passes_replay_gate"] = (
            result["runs"] >= 20
            and result["accepted"] >= reference["accepted"]
            and result["median_minutes"] <= reference["median_minutes"]
        )
    plain, refined = summary["plain"], summary["harness2"]
    cost = refined["tokens_per_accepted_fix"]
    summary["recommended_backend"] = (
        "harness2"
        if (
            refined["passes_replay_gate"]
            and refined["accepted"] >= plain["accepted"]
            and refined["median_minutes"] <= plain["median_minutes"]
            and (
                refined["accepted"] > plain["accepted"]
                or refined["median_minutes"] < plain["median_minutes"]
            )
            and max_tokens_per_fix is not None
            and cost is not None
            and cost <= max_tokens_per_fix
        )
        else "plain"
    )
    return summary


def record_scores(directory, incoming):
    path = directory / "blind-scorecard.json"
    rows = json.loads(path.read_text())
    indexed = {row["code"]: row for row in rows}
    seen = set()
    for patch in incoming:
        code = patch.get("code")
        if code not in indexed or code in seen:
            raise ValueError("Provide each known blind code at most once")
        seen.add(code)
        row = indexed[code]
        if patch.keys() - row.keys() or any(
            name in patch and patch[name] != row[name] for name in ("case", "lane") if name in row
        ):
            raise ValueError("A score update cannot change blind identity or add fields")
        row.update(patch)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix="scores-", delete=False) as temporary:
        update = Path(temporary.name)
        json.dump(rows, temporary, indent=2)
        temporary.write("\n")
    update.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay", "score", "report"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--max-tokens-per-fix", type=int)
    args = parser.parse_args()
    if args.action == "replay":
        if args.spec is None:
            parser.error("replay requires --spec")
        replay(json.loads(args.spec.read_text()), args.directory)
    elif args.action == "score":
        if args.scores is None:
            parser.error("score requires --scores")
        record_scores(args.directory, json.loads(args.scores.read_text()))
    else:
        def read(name):
            return json.loads((args.directory / name).read_text())
        print(
            json.dumps(
                report(read("private-ledger.json"), read("blind-scorecard.json"),
                       max_tokens_per_fix=args.max_tokens_per_fix),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

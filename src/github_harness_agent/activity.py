"""Model activity and operator controls for one leased pull request."""

from datetime import datetime, timezone
import json
from uuid import uuid4

from .providers import ModelGatewayClient

EMPTY_ATTEMPTS_BEFORE_FOCUSED_RETRY = 2

ACTIVITY_TABLE = """
CREATE TABLE IF NOT EXISTS model_activity(
 repo TEXT, kind TEXT, issue INTEGER, slot TEXT, token TEXT,
 role TEXT, provider TEXT, model TEXT, observed REAL,
 PRIMARY KEY(repo,kind,issue,slot))
"""

USAGE_TABLE = """
CREATE TABLE IF NOT EXISTS model_usage(
 call TEXT PRIMARY KEY, repo TEXT, kind TEXT, issue INTEGER, lease TEXT,
  input_tokens INTEGER, output_tokens INTEGER, complete INTEGER NOT NULL,
 cached_input_tokens INTEGER, revision TEXT)
"""

ATTEMPT_TABLE = """
CREATE TABLE IF NOT EXISTS model_attempts(
  id TEXT PRIMARY KEY, call TEXT NOT NULL, lease TEXT NOT NULL, revision TEXT,
  role TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
  request_bytes INTEGER NOT NULL, max_output_tokens INTEGER, outcome TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cached_input_tokens INTEGER,
  complete INTEGER NOT NULL DEFAULT 0)
"""

READ_METRICS_TABLE = """
CREATE TABLE IF NOT EXISTS model_read_metrics(
  call TEXT PRIMARY KEY, read_requests INTEGER NOT NULL, repeat_reads INTEGER NOT NULL)
"""


def token_counts(usage):
    """Keep reported counts, including partial reports. Unknown spend is never zero."""
    usage = usage or {}
    inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
    complete = (
        inputs is not None and outputs is not None and not usage.get("unmetered_attempts")
    )
    return inputs, outputs, bool(complete)


def observed_call(task, gateway, *, read_metrics=None, **request):
    observe = task.observe_model
    if observe is None:
        return gateway.complete(**request)
    call = uuid4().hex
    role = request["role"]
    observe(call, "start", role, None, None)
    try:
        if isinstance(gateway, ModelGatewayClient):
            request["on_attempt"] = lambda provider, model: observe(
                call, "attempt", role, provider, model
            )
            request["on_attempt_event"] = lambda event: observe(
                call, "upstream_" + event["phase"], role,
                event["provider"], event["model"], event,
            )
        result = gateway.complete(**request)
    except BaseException as error:
        observe(call, "end", role, None, None, getattr(error, "usage", None))
        raise
    observe(
        call, "success", role, result.route, result.model or result.configured_model, result.usage
    )
    if read_metrics is not None and (counts := read_metrics(result, role)):
        observe(call, "read_metrics", role, None, None, counts)
    return result


def _iso(value):
    return (
        datetime.fromtimestamp(value, timezone.utc).isoformat()
        if value is not None
        else None
    )


def _select(db, repo, pull, issue=None, delivery=None):
    query = "SELECT * FROM tasks WHERE 1=1"
    params = []
    if repo is not None:
        query += " AND repo=?"
        params.append(repo)
    if delivery is not None:
        query += " AND kind='mention' AND json_extract(data,'$.delivery')=?"
        params.append(delivery)
    if issue is not None:
        query += " AND kind='issue' AND issue=? AND state!='superseded'"
        params.append(issue)
    if pull is not None:
        query += """ AND ((kind='pull' AND issue=?) OR
          (kind='issue' AND json_extract(data,'$.pull')=? AND state!='superseded'))"""
        params.extend([pull, pull])
    rows = db.execute(query + " ORDER BY repo, kind, issue", params).fetchall()
    if pull is not None and any(row["kind"] == "pull" for row in rows):
        return [row for row in rows if row["kind"] == "pull"]
    return rows


def _active_finding(data, repo, pull):
    if data.get("stage") != "repair" or not pull:
        return None
    key = data.get("active_review_key")
    item = next((item for item in data.get("feedback", ()) if item.get("key") == key), None)
    if not item:
        return None
    url = f"https://github.com/{repo}/pull/{pull}"
    kind, _, identifier = (key or "").partition(":")
    identifier = identifier.split(":", 1)[0]
    if kind == "comment" and identifier.isdecimal():
        url += f"#discussion_r{identifier}"
    elif kind == "review" and identifier.isdecimal():
        url += f"#pullrequestreview-{identifier}"
    elif kind == "conversation" and identifier.isdecimal():
        url += f"#issuecomment-{identifier}"
    progress = data.get("finding_progress") or {}
    if progress.get("head") != data.get("review_head") or progress.get("key") != key:
        progress = {}
    return {
        "url": url, "key": key, "head": data.get("review_head"),
        "path": item.get("path"), "line": item.get("line"),
        "pending_count": len(data.get("deferred_review_keys", ())),
        **{name: progress.get(name) for name in (
            "attempts", "model_turns", "accepted_edits", "rejected_edits",
             "empty_attempts", "consecutive_empty", "strategy", "last_verification", "token_budget",
        )},
    }


def status(store, repo=None, pull=None, *, issue=None, delivery=None):
    with store.tx() as db:
        for row in _select(db, repo, pull, issue, delivery):
            data = json.loads(row["data"])
            key = (row["repo"], row["kind"], row["issue"])
            models = db.execute(
                """SELECT * FROM model_activity
                WHERE repo=? AND kind=? AND issue=? AND
                    (slot='last_success' OR (token=? AND ?>?)) ORDER BY observed""",
                (*key, row["token"], row["expires"], store.clock()),
            ).fetchall()
            active = []
            success = None
            for model in models:
                detail = {k: model[k] for k in ("provider", "model", "role")}
                detail["at"] = _iso(model["observed"])
                if model["slot"] == "last_success":
                    success = detail
                else:
                    active.append(detail)
            waiting = row["state"] == "paused" or (
                row["state"] == "queued" and row["due"] > store.clock()
            )
            last_error = data.get("last_error")
            pull_number = data.get("pull", row["issue"] if row["kind"] == "pull" else None)
            issue_number = row["issue"]
            if row["kind"] == "mention":
                mention = data["mention"]
                pull_number = mention["number"] if mention["kind"] == "pull" else data.get("pull")
                issue_number = mention["number"] if mention["kind"] == "issue" else None
            usage = db.execute(
                """SELECT count(*) AS calls, coalesce(sum(input_tokens),0) AS input_tokens,
                   coalesce(sum(output_tokens),0) AS output_tokens,
                   sum(cached_input_tokens) AS cached_input_tokens,
                   count(*) - coalesce(sum(complete),0) AS incomplete_calls
                   FROM model_usage WHERE repo=? AND kind=? AND issue=?""", key,
            ).fetchone()
            attempts = db.execute(
                """SELECT coalesce(sum(a.outcome IS NULL OR a.outcome!='undispatched'),0) AS attempts,
                   coalesce(sum(a.complete=0),0) AS incomplete_attempts,
                   coalesce(sum(a.outcome='undispatched'),0) AS undispatched
                   FROM model_attempts a JOIN model_usage u ON a.call=u.call
                   WHERE u.repo=? AND u.kind=? AND u.issue=?""", key,
            ).fetchone()
            reads = db.execute(
                """SELECT coalesce(sum(m.read_requests),0) AS requests,
                   coalesce(sum(m.repeat_reads),0) AS repeated
                   FROM model_read_metrics m JOIN model_usage u ON m.call=u.call
                   WHERE u.repo=? AND u.kind=? AND u.issue=?""", key,
            ).fetchone()
            yield {
                **{
                    k: row[k]
                    for k in (
                        "repo",
                        "kind",
                        "state",
                        "generation",
                        "attempts",
                    )
                },
                **({"delivery": data["delivery"]} if row["kind"] == "mention" else {}),
                "issue": issue_number,
                "pull": pull_number,
                "active_finding": _active_finding(data, row["repo"], pull_number),
                "blocked_findings": [
                    {"key": key, **{name: finding.get(name) for name in (
                        "head", "path", "line", "reason", "progress", "retry_at",
                    )}}
                    for key, finding in data.get("review_outcomes", {}).items()
                    if finding.get("status") == "blocked"
                ],
                "branch": data.get("branch"),
                "stage": data.get("stage"),
                "last_commit": data.get("last_commit"),
                "active_calls": active,
                "token_usage": {name: value for name, value in dict(usage).items() if value is not None},
                "upstream_attempts": dict(attempts),
                "repository_reads": dict(reads),
                "last_successful_call": success,
                "next_retry_at": _iso(row["due"]) if row["state"] == "queued" else None,
                "last_error": last_error,
                "blocker": data.get("pause_reason")
                or (data.get("issue_question") or {}).get("text")
                or (last_error if waiting else None)
                or data.get("ci_diagnostic"),
                "ci_failures": [
                    {k: failure.get(k) for k in ("source", "name", "result")}
                    for failure in data.get("ci_feedback", ())
                ],
                "provider_failures": data.get("provider_failures", {}),
                "drafts": sorted(
                    (data.get("draft_checkpoints") or {}).get("drafts", {})
                ),
            }


def control(store, repo, pull, command, *, issue=None, delivery=None):
    expected = {"retry": "queued", "resume": "paused", "pause": "queued"}[command]
    target = "issue" if issue is not None else "PR"
    if delivery is not None:
        target = "mention"
    with store.tx() as db:
        rows = _select(db, repo, pull, issue, delivery)
        if len(rows) != 1:
            raise ValueError(f"Expected a single tracked job for this {target}")
        (row,) = rows
        if row["state"] != expected:
            raise ValueError(
                f"{command} requires a {expected} job (current state {row['state']})"
            )
        data = json.loads(row["data"])
        next_state = "queued"
        if command == "pause":
            data["pause_reason"] = f"operator paused this {target}"
            next_state = "paused"
        if command == "retry":
            for finding in data.get("review_outcomes", {}).values():
                if finding.get("status") == "blocked":
                    finding.update(status="pending", reason=None, retry_at=None)
                    if progress := finding.get("progress"):
                        progress.update(consecutive_empty=0, rejected_attempts=0, strategy="standard")
        if command == "resume":
            if (data.get("issue_question") or {}).get("comment_id"):
                next_state = "waiting"
            progress = data.get("finding_progress") or {}
            if progress.get("consecutive_empty", 0) > EMPTY_ATTEMPTS_BEFORE_FOCUSED_RETRY:
                progress.update(consecutive_empty=0, strategy="standard")
                data.pop("model_attempt_failures", None)
                data.pop("prior_model_attempt_failures", None)
            if data.get(
                "pause_reason"
            ) == "review repair round limit reached" and data.get(
                "round", 0
            ) >= data.get("allowed_rounds", 3):
                data["allowed_rounds"] = data["round"] + 1
            data.pop("pause_reason", None)
            data.pop("consecutive_failures", None)
        db.execute(
            """UPDATE tasks SET data=?,state=?,due=?,generation=generation+1,token=NULL
            WHERE repo=? AND kind=? AND issue=?""",
            (
                json.dumps(data),
                next_state,
                store.clock(),
                repo,
                row["kind"],
                row["issue"],
            ),
        )

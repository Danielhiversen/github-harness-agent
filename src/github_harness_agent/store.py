"""Durable webhook inbox and single-host task queue."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from .activity import ACTIVITY_TABLE, ATTEMPT_TABLE, READ_METRICS_TABLE, USAGE_TABLE, token_counts
from .first_pr import has_bug_label
from .mentions import mention_revision_matches


class LeaseLost(RuntimeError):
    pass


PROVIDER_EXHAUSTED = "provider routes exhausted"
_LEGACY_PROVIDER_PAUSE = """
state='paused' AND json_extract(data,'$.last_error')=?
AND json_type(data,'$.retry_at')='null'
AND json_extract(data,'$.pause_reason') IS NULL
AND json_extract(data,'$.prepared') IS NULL
AND COALESCE(json_extract(data,'$.consecutive_failures'),0)=0
AND COALESCE(json_extract(data,'$.round'),0)<3
AND json_extract(data,'$.stage') IN ('implement','repair')
"""


_TASK_TABLE = """
CREATE TABLE IF NOT EXISTS tasks(
    repo TEXT, issue INTEGER, state TEXT, generation INTEGER,
    token TEXT, expires REAL, due REAL, data TEXT, attempts INTEGER,
    kind TEXT NOT NULL DEFAULT 'issue' CHECK(kind IN ('issue', 'pull', 'mention')),
    PRIMARY KEY(repo,kind,issue));
"""

_WATCHER_SUBJECT = """
    ((kind='pull' AND issue=?) OR (kind='issue' AND json_extract(data,'$.pull')=?))
"""


def _supersede_unstarted_assignment(db, repo, issue, title, body):
    db.execute(
        """UPDATE tasks SET state='superseded',generation=generation+1
           WHERE repo=? AND kind='issue' AND issue=? AND state='queued' AND attempts=0
           AND json_extract(data,'$.stage')='implement'
           AND json_extract(data,'$.title')=? AND json_extract(data,'$.body')=?
           AND json_extract(data,'$.pull') IS NULL
           AND json_extract(data,'$.prepared') IS NULL
           AND json_extract(data,'$.draft_checkpoints') IS NULL
           AND json_extract(data,'$.revision_prepared_draft') IS NULL
           AND json_extract(data,'$.github_operations') IS NULL""",
        (repo, issue, title, body),
    )


class Store:
    def __init__(self, path, clock=time.time):
        self.path = str(path)
        self.clock = clock
        with self.tx() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS deliveries(
                    id TEXT PRIMARY KEY, payload TEXT, event TEXT, received REAL);
            """)
            db.execute(ACTIVITY_TABLE)
            db.execute(USAGE_TABLE)
            usage_columns = {column["name"] for column in db.execute("PRAGMA table_info(model_usage)")}
            if "cached_input_tokens" not in usage_columns:
                db.execute("ALTER TABLE model_usage ADD COLUMN cached_input_tokens INTEGER")
            if "revision" not in usage_columns:
                db.execute("ALTER TABLE model_usage ADD COLUMN revision TEXT")
            db.execute(ATTEMPT_TABLE)
            db.execute(READ_METRICS_TABLE)
            db.execute("CREATE INDEX IF NOT EXISTS usage_job ON model_usage(repo,kind,issue)")
            db.execute("CREATE INDEX IF NOT EXISTS attempt_call ON model_attempts(call)")
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                columns = {c["name"] for c in db.execute("PRAGMA table_info(tasks)")}
                if columns:
                    db.execute("ALTER TABLE tasks RENAME TO old_tasks")
                db.execute(_TASK_TABLE)
                if columns:
                    kind = "kind" if "kind" in columns else "'issue'"
                    db.execute(f"""INSERT INTO tasks SELECT repo,issue,state,generation,token,
                        expires,due,data,attempts,{kind} FROM old_tasks""")
                    db.execute("DROP TABLE old_tasks")
                db.execute("PRAGMA user_version=1")
            db.execute("""CREATE INDEX IF NOT EXISTS leased_tasks ON tasks(repo,expires)
                          WHERE state='running'""")
            db.execute("""CREATE INDEX IF NOT EXISTS issue_body_mentions
                          ON tasks(repo,json_extract(data,'$.mention.number'))
                          WHERE kind='mention' AND json_extract(data,'$.mention.source')='issue'""")
            db.execute("""CREATE INDEX IF NOT EXISTS mention_source
                          ON tasks(repo,json_extract(data,'$.mention.source'),json_extract(data,'$.mention.id'))
                          WHERE kind='mention'""")
            db.execute("""CREATE TABLE IF NOT EXISTS pull_wakes(
                          repo TEXT, pull INTEGER, generation INTEGER, PRIMARY KEY(repo,pull))""")
            db.execute("""CREATE TABLE IF NOT EXISTS issue_publishers(
                          repo TEXT, issue INTEGER, owner_kind TEXT, owner_number INTEGER,
                          claimed_at REAL, pull INTEGER, PRIMARY KEY(repo,issue))""")

    @contextmanager
    def tx(self):
        db = sqlite3.connect(self.path, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def receive(self, delivery, event, payload, *, ci_failure=None, pull_wake=None):
        with self.tx() as db:
            now = self.clock()
            inbox = db.execute(
                "INSERT OR IGNORE INTO deliveries VALUES(?,?,?,?)",
                (delivery, json.dumps(payload), event, now),
            )
            if not inbox.rowcount:
                return False
            mention = payload.get("_agent_mention")
            if isinstance(mention, dict):
                repo = payload["repository"]["full_name"]
                if not self._find_mention(db, repo, mention, include_cancelled=True):
                    data = {"stage": "mention", "mention": mention, "delivery": delivery}
                    title = (payload.get("issue") or {}).get("title")
                    if mention.get("source") == "issue" and isinstance(title, str):
                        data["issue_title_at_mention"] = title
                        _supersede_unstarted_assignment(db, repo, mention["number"], title, mention["body"])
                    db.execute(
                        """INSERT INTO tasks VALUES(?,?,'queued',1,NULL,0,?,?,0,'mention')""",
                        (repo, inbox.lastrowid, now, json.dumps(data)),
                    )
            if pull_wake is not None:
                self._wake_pull(db, payload["repository"]["full_name"], pull_wake, now)
            if ci_failure is not None:
                sha, key = ci_failure
                db.execute(
                    """UPDATE tasks SET due=MIN(due,?) WHERE repo=? AND state='queued'
                       AND json_extract(data,'$.stage')='watch'
                       AND json_extract(data,'$.last_commit')=?
                       AND NOT EXISTS (SELECT 1 FROM json_each(tasks.data,'$.ci_seen') WHERE value=?)
                       AND NOT EXISTS (SELECT 1 FROM json_each(tasks.data,'$.ci_attempted') WHERE value=?)""",
                    (
                        now,
                        payload["repository"]["full_name"],
                        sha,
                        key,
                        key.removeprefix(f"{sha}:"),
                    ),
                )
            return True

    @staticmethod
    def _find_mention(db, repo, mention, *, include_cancelled=False):
        source, identifier = mention.get("source"), mention.get("id")
        if not source or not identifier:
            return False
        rows = db.execute(
            """SELECT state,json_extract(data,'$.mention') AS mention FROM tasks
               WHERE repo=? AND kind='mention' AND json_extract(data,'$.mention.source')=?
               AND json_extract(data,'$.mention.id')=?""",
            (repo, source, identifier),
        )
        return any(
            (include_cancelled or row["state"] != "cancelled")
            and mention_revision_matches(json.loads(row["mention"]), mention)
            for row in rows
        )

    def owns_mention_revision(self, repo, source, identifier, body, revision_at=None):
        with self.tx() as db:
            return self._find_mention(db, repo, {
                "source": source, "id": identifier, "body": body, "revision_at": revision_at,
            })

    @staticmethod
    def _wake_pull(db, repo, pull, now):
        db.execute(
            """INSERT INTO pull_wakes VALUES(?,?,1)
               ON CONFLICT(repo,pull) DO UPDATE SET generation=generation+1""",
            (repo, pull),
        )
        db.execute(
            f"""UPDATE tasks SET due=MIN(due,?) WHERE repo=? AND {_WATCHER_SUBJECT}
                AND state='queued' AND json_extract(data,'$.stage')='watch'
                AND COALESCE(json_extract(data,'$.retry_at'),0)<=?""",
            (now, repo, pull, pull, now),
        )

    @staticmethod
    def _pull_wake(db, repo, pull):
        row = db.execute("SELECT generation FROM pull_wakes WHERE repo=? AND pull=?", (repo, pull)).fetchone()
        return row[0] if row else 0

    def events(self):
        with self.tx() as db:
            return db.execute(
                "SELECT * FROM deliveries WHERE payload IS NOT NULL ORDER BY received LIMIT 100"
            ).fetchall()

    def ack(self, delivery):
        with self.tx() as db:
            db.execute("UPDATE deliveries SET payload=NULL WHERE id=?", (delivery,))

    def enqueue(self, repo, issue, data, *, mention_users=()):
        with self.tx() as db:
            if mention_users and any(
                row[0] in mention_users for row in db.execute(
                    """SELECT json_extract(data,'$.mention.actor') FROM tasks
                       WHERE repo=? AND kind='mention' AND json_extract(data,'$.mention.source')='issue'
                       AND json_extract(data,'$.mention.number')=? AND json_extract(data,'$.mention.body')=?
                       AND json_extract(data,'$.issue_title_at_mention')=? AND state!='cancelled'""",
                    (repo, issue, data["body"], data["title"]),
                )
            ):
                _supersede_unstarted_assignment(db, repo, issue, data["title"], data["body"])
                return
            if db.execute(
                """SELECT 1 FROM tasks WHERE repo=? AND kind='pull'
                   AND state NOT IN ('complete','cancelled')
                   AND (json_extract(data,'$.branch')=?
                     OR EXISTS (SELECT 1 FROM json_each(data,'$.linked_issues') WHERE value=?))""",
                (repo, data.get("branch"), issue),
            ).fetchone():
                return
            db.execute(
                """INSERT INTO tasks VALUES(?,?,'queued',1,NULL,0,?,?,0,'issue')
                ON CONFLICT(repo,kind,issue) DO UPDATE SET state='queued',generation=generation+1,
                data=CASE WHEN json_extract(tasks.data,'$.pull') IS NOT NULL
                     OR json_extract(tasks.data,'$.github_operations') IS NOT NULL
                     THEN tasks.data ELSE excluded.data END,
                due=excluded.due,attempts=0 WHERE state IN ('cancelled','superseded')""",
                (repo, issue, self.clock(), json.dumps(data)),
            )

    def issue_scan_snapshot(self, repo):
        with self.tx() as db:
            return {
                row["issue"]: row["generation"]
                for row in db.execute(
                    "SELECT issue,generation FROM tasks WHERE repo=? AND kind='issue' AND state NOT IN ('cancelled','superseded','complete')",
                    (repo,),
                )
            }

    def cancel_missing_issues(self, repo, eligible_issues, scan):
        # Only cancel versions observed before listing. A concurrent reassignment,
        # refresh, adoption or newly queued task must survive an older scan.
        with self.tx() as db:
            for issue, generation in scan.items():
                if issue not in eligible_issues:
                    db.execute(
                        """UPDATE tasks SET state='cancelled',token=NULL,generation=generation+1
                           WHERE repo=? AND kind='issue' AND issue=? AND generation=?
                           AND state NOT IN ('cancelled','superseded','complete')""",
                        (repo, issue, generation),
                    )

    def waiting_issue_question(self, repo, issue):
        with self.tx() as db:
            row = db.execute(
                """SELECT json_extract(data,'$.issue_question') FROM tasks
                   WHERE repo=? AND kind='issue' AND issue=? AND state='waiting'""",
                (repo, issue),
            ).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def has_waiting_question(self, repo, issue):
        with self.tx() as db:
            return bool(db.execute(
                """SELECT 1 FROM tasks WHERE repo=? AND state='waiting'
                   AND ((kind='issue' AND issue=?)
                    OR (kind='mention' AND json_extract(data,'$.mention.number')=?))
                   AND json_extract(data,'$.issue_question.comment_id') IS NOT NULL""",
                (repo, issue, issue),
            ).fetchone())

    def waiting_mentions(self, repo):
        with self.tx() as db:
            return [
                {**dict(row), "data": json.loads(row["data"])}
                for row in db.execute("SELECT * FROM tasks WHERE repo=? AND kind='mention' AND state='waiting'", (repo,))
            ]

    def resume_mention(self, row, answer):
        data = row["data"]
        question = data.pop("issue_question")
        data.setdefault("issue_clarifications", []).append({
            "question": question["text"], "answer": answer["body"],
            "author": answer["author"], "comment_id": answer["id"],
        })
        with self.tx() as db:
            db.execute(
                """UPDATE tasks SET data=?,state='queued',due=?,generation=generation+1
                   WHERE repo=? AND kind='mention' AND issue=? AND state='waiting' AND generation=?""",
                (json.dumps(data), self.clock(), row["repo"], row["issue"], row["generation"]),
            )

    def claim_issue_publication(self, job, issue, *, reserve=True):
        """Return this job's claim, or the owner preventing a second issue PR."""
        with self.tx() as db:
            if not db.execute("SELECT 1 FROM tasks WHERE token=? AND expires>?", (job["token"], self.clock())).fetchone():
                raise LeaseLost()
            repo, kind, number = job["repo"], job["kind"], job["issue"]
            claim = db.execute(
                """SELECT p.*, t.state, t.data FROM issue_publishers AS p
                   LEFT JOIN tasks AS t ON t.repo=p.repo AND t.kind=p.owner_kind AND t.issue=p.owner_number
                   WHERE p.repo=? AND p.issue=?""", (repo, issue),
            ).fetchone()
            if claim and (claim["owner_kind"], claim["owner_number"]) == (kind, number):
                return None
            if claim and claim["state"] in {"cancelled", "complete", "superseded"} and not claim["pull"]:
                operations = json.loads(claim["data"] or "{}").get("github_operations", {})
                # After the PR creation intent was saved, a GitHub POST could have
                # succeeded even if the worker never saved the response.
                if not any(key.startswith("pull:") for key in operations):
                    db.execute("DELETE FROM issue_publishers WHERE repo=? AND issue=?", (repo, issue))
                    claim = None
            if claim:
                return claim["pull"] or False
            previous = db.execute(
                """SELECT issue,kind,json_extract(data,'$.pull') AS pull FROM tasks
                   WHERE repo=? AND state NOT IN ('complete','cancelled','superseded')
                   AND ((kind='issue' AND issue=? AND json_extract(data,'$.pull') IS NOT NULL)
                    OR (kind='pull' AND ? IN (SELECT value FROM json_each(data,'$.linked_issues'))))
                   AND NOT (kind=? AND issue=?) LIMIT 1""",
                (repo, issue, issue, kind, number),
            ).fetchone()
            if previous:
                return previous["pull"]
            if reserve:
                db.execute("INSERT INTO issue_publishers VALUES(?,?,?,?,?,NULL)", (repo, issue, kind, number, self.clock()))
            return None

    def issue_pull_requests(self, repo, issue, pull):
        """Return local provenance and requests associated with this issue's exact pull."""
        with self.tx() as db:
            rows = db.execute(
                """SELECT kind,data FROM tasks WHERE repo=? AND (
                    (kind='pull' AND issue=? AND (
                        json_extract(data,'$.mention_issue')=? OR
                        ? IN (SELECT value FROM json_each(data,'$.linked_issues'))
                    )) OR
                    (kind='issue' AND issue=? AND json_extract(data,'$.pull')=?) OR
                    (kind='mention' AND json_extract(data,'$.mention.kind')='issue'
                     AND json_extract(data,'$.mention.number')=? AND json_extract(data,'$.pull')=?)
                )""",
                (repo, pull, issue, issue, issue, pull, issue, pull),
            )
            return [(row["kind"], json.loads(row["data"])) for row in rows]

    def bind_issue_followup(self, job, pull, branch):
        """Serialize a routed issue mention with work already leased on its pull."""
        with self.tx() as db:
            now = self.clock()
            if not db.execute("SELECT 1 FROM tasks WHERE token=? AND expires>?", (job["token"], now)).fetchone():
                raise LeaseLost()
            if db.execute(
                f"""SELECT 1 FROM tasks WHERE repo=? AND state='running' AND expires>? AND token!=?
                    AND ({_WATCHER_SUBJECT} OR (kind='mention' AND ? IN
                        (json_extract(data,'$.mention.number'),json_extract(data,'$.pull'))))""",
                (job["repo"], now, job["token"], pull, pull, pull),
            ).fetchone():
                return False
            data = job["data"]
            data.update(followup_pull={"number": pull, "branch": branch}, pull=pull, branch=branch)
            db.execute("UPDATE tasks SET data=? WHERE token=?", (json.dumps(data), job["token"]))
            return True

    def record_issue_followup(self, job, pull, previous_head, commit, checks):
        """Refresh the idle watcher's verified head without replacing an active repair."""
        with self.tx() as db:
            if not db.execute("SELECT 1 FROM tasks WHERE token=? AND expires>?", (job["token"], self.clock())).fetchone():
                raise LeaseLost()
            db.execute(
                f"""UPDATE tasks SET data=json_set(data,'$.last_commit',?,'$.last_checks',json(?))
                    WHERE repo=? AND {_WATCHER_SUBJECT} AND state='queued'
                    AND json_extract(data,'$.stage')='watch'
                    AND (json_extract(data,'$.last_commit') IS NULL
                         OR json_extract(data,'$.last_commit') IN (?,?))""",
                (commit, json.dumps(checks), job["repo"], pull, pull, previous_head, commit),
            )
    def record_issue_publication(self, job, issue, pull, *, watcher=None):
        """Associate the verified PR and seed its watcher in one fenced transaction."""
        with self.tx() as db:
            if not db.execute("SELECT 1 FROM tasks WHERE token=? AND expires>?", (job["token"], self.clock())).fetchone():
                raise LeaseLost()
            claim = db.execute(
                """SELECT claimed_at FROM issue_publishers
                   WHERE repo=? AND issue=? AND owner_kind=? AND owner_number=?""",
                (job["repo"], issue, job["kind"], job["issue"]),
            ).fetchone()
            if claim is None:
                raise LeaseLost("Issue publication claim was superseded")
            db.execute("UPDATE issue_publishers SET pull=? WHERE repo=? AND issue=?", (pull, job["repo"], issue))
            if watcher is None:
                return
            # A named-account scan can discover this exact PR after the remote
            # POST but before the publishing worker records the handoff.
            existing = db.execute(
                "SELECT data FROM tasks WHERE repo=? AND kind='pull' AND issue=?", (job["repo"], pull)
            ).fetchone()
            cutoff = datetime.fromtimestamp(claim["claimed_at"], timezone.utc).isoformat()
            if existing:
                live = json.loads(existing["data"])
                if live["branch"] != watcher["branch"] or live["author"] != watcher["author"]:
                    raise ValueError("Published pull does not match its watcher")
                if live.get("mention_issue") == issue:
                    return
                watcher = {**watcher, **live, "mention_issue": issue,
                           "adopted_at": min(cutoff, live.get("adopted_at") or cutoff)}
                watcher.pop("assignment_issues", None)
                db.execute(
                    """UPDATE tasks SET data=?,generation=generation+1,token=NULL,
                       state=CASE WHEN state='running' THEN 'queued' ELSE state END
                       WHERE repo=? AND kind='pull' AND issue=?""",
                    (json.dumps(watcher), job["repo"], pull),
                )
            else:
                watcher["adopted_at"] = cutoff
                db.execute("INSERT INTO tasks VALUES(?,?,'queued',1,NULL,0,?,?,0,'pull')",
                           (job["repo"], pull, self.clock(), json.dumps(watcher)))

    def retire_closed_issue_pull(self, job, issue, pull):
        """Release ownership after the published pull request is confirmed closed."""
        with self.tx() as db:
            if not db.execute("SELECT 1 FROM tasks WHERE token=? AND expires>?", (job["token"], self.clock())).fetchone():
                raise LeaseLost()
            db.execute("DELETE FROM issue_publishers WHERE repo=? AND issue=? AND pull=?",
                       (job["repo"], issue, pull))
            db.execute(
                f"""UPDATE tasks SET state='complete',token=NULL,generation=generation+1
                    WHERE repo=? AND {_WATCHER_SUBJECT} AND state NOT IN ('complete','superseded')""",
                (job["repo"], pull, pull),
            )

    def refresh_issue(self, repo, issue, current, *, answer=None, bug_label="bug"):
        """Fence stale leases and keep only reusable, unverified draft work after edits."""
        with self.tx() as db:
            row = db.execute(
                "SELECT * FROM tasks WHERE repo=? AND kind='issue' AND issue=?",
                (repo, issue),
            ).fetchone()
            if not row or row["state"] in {"cancelled", "superseded", "complete"}:
                return False
            data = json.loads(row["data"])
            title, body = current["title"], current.get("body") or ""
            edited = (data.get("title"), data.get("body", "")) != (title, body)
            bug_labeled = has_bug_label(current.get("labels", ()), bug_label)
            label_changed = bug_labeled != data.get("bug_labeled", False)
            question = data.get("issue_question")
            if question and row["state"] == "paused" and data.get("pause_reason") == "manual fence":
                return False
            if answer and (
                row["state"] != "waiting" or not question or answer["key"] != question["key"]
            ):
                return False
            if not edited and not answer and (not label_changed or question):
                return False
            # Published pull flows retain their journal and continue normal review handling.
            if data.get("pull") or data.get("stage") != "implement":
                return False
            if edited:
                data.pop("pending_answer", None)
                data["issue_revision_previous"] = {
                    "title": data.get("title", ""),
                    "body": data.get("body", ""),
                }
            if question:
                exchange = {
                    "question": question["text"],
                    "answer": "See the updated issue requirements.",
                }
                if answer:
                    exchange.update(
                        answer=answer["body"], author=answer["author"], comment_id=answer["id"]
                    )
                data.setdefault("issue_clarifications", []).append(exchange)
                del data["issue_question"]
            prepared = data.pop("prepared", None)
            if prepared and prepared.get("sync"):
                sync = prepared["sync"]
                data["revision_prepared_draft"] = {
                    **sync,
                    "head": sync["origin"],
                    "patch": prepared["patch"],
                }
            envelope = data.get("draft_checkpoints")
            if envelope:
                envelope.pop("solver_recovery", None)
                envelope["requirements_changed"] = True
                for draft in envelope.get("drafts", {}).values():
                    draft.update(
                        progress=[],
                        guidance=None,
                        last_editor=None,
                        seed_patch_digest=None,
                    )
            for key in (
                "model_attempt_failures",
                "prior_model_attempt_failures",
                "pause_reason",
                "last_error",
                "retry_at",
                "provider_retry_count",
                "provider_failures",
                "consecutive_failures",
            ):
                data.pop(key, None)
            data.update(title=title, body=body, bug_labeled=bug_labeled)
            db.execute(
                """UPDATE tasks SET data=?,state='queued',token=NULL,expires=0,
                   generation=generation+1,due=?,attempts=0
                   WHERE repo=? AND kind='issue' AND issue=?""",
                (json.dumps(data), self.clock(), repo, issue),
            )
            return True

    def cancel(self, repo, issue, *, kind="issue"):
        with self.tx() as db:
            db.execute(
                """UPDATE tasks SET state='cancelled',token=NULL,generation=generation+1
                WHERE repo=? AND issue=? AND kind=? AND state!='cancelled'""",
                (repo, issue, kind),
            )

    def adopt_pull(self, repo, pull, data, branch_prefix, *, head_sha=None):
        """Assign at most one active job to this PR's exact source branch."""
        with self.tx() as db:
            now = self.clock()
            existing = db.execute(
                "SELECT * FROM tasks WHERE repo=? AND kind='pull' AND issue=?",
                (repo, pull),
            ).fetchone()
            known = json.loads(existing["data"]) if existing else None
            if existing and (
                existing["state"] == "running"
                or known["branch"] != data["branch"]
                or known["author"] != data["author"]
            ):
                return False
            active_issue_jobs = db.execute(
                """SELECT issue,state,expires,due,data FROM tasks WHERE repo=? AND kind='issue'
                   AND state NOT IN ('complete','superseded')""",
                (repo,),
            )
            replacements = []
            state = "queued"
            due = now
            for job in active_issue_jobs:
                original = json.loads(job["data"])
                owned_pull = original.get("pull")
                same_branch = data["branch"] == original.get(
                    "branch", f"{branch_prefix}issue-{job['issue']}"
                )
                if owned_pull is not None and owned_pull != pull:
                    continue
                if (
                    owned_pull != pull
                    and not same_branch
                    and job["issue"] not in data["linked_issues"]
                ):
                    continue
                if job["state"] == "running" and job["expires"] > now:
                    return False
                replacements.append(job["issue"])
                if (owned_pull == pull or same_branch) and not (known or {}).get("mention_issue"):
                    data["assignment_issues"] = sorted(
                        {*data.get("assignment_issues", ()), job["issue"]}
                    )
                if owned_pull == pull and existing is None:
                    db.execute(
                        """INSERT OR REPLACE INTO model_activity
                        SELECT repo,'pull',?,slot,token,role,provider,model,observed FROM model_activity
                        WHERE repo=? AND kind='issue' AND issue=? AND slot='last_success'""",
                        (pull, repo, job["issue"]),
                    )
                    for key in (
                        "allowed_rounds",
                        "allowed_ci_rounds",
                        "ci_round",
                        "seen",
                        "threads",
                        "round",
                        "last_commit",
                        "last_checks",
                        "last_target",
                        "last_evidence",
                        "last_review_paths",
                        "github_operations",
                        "review_outcomes",
                        "review_questions",
                        "active_review_key",
                        "deferred_review_keys",
                        "last_error",
                        "retry_at",
                        "provider_retry_count",
                        "provider_failures",
                        "prior_model_attempt_failures",
                        "ci_seen",
                        "ci_attempted",
                    ):
                        if key in original:
                            data[key] = original[key]
                    if original["stage"] in {"reply", "question"}:
                        for key in ("stage", "feedback", "review_head"):
                            data[key] = original[key]
                        if "question" in original:
                            data["question"] = original["question"]
                    if (
                        original["stage"] == "repair"
                        and head_sha
                        and original.get("review_head") == head_sha
                        and "feedback" in original
                    ):
                        for key in (
                            "stage",
                            "feedback",
                            "review_head",
                            "model_attempt_failures",
                            "finding_progress",
                            "ci_feedback",
                            "draft_checkpoints",
                        ):
                            if key in original:
                                data[key] = original[key]
                    if original.get("last_error") == PROVIDER_EXHAUSTED:
                        due = job["due"]
                    if job["state"] == "paused":
                        state = "paused"
                        if "pause_reason" in original:
                            data["pause_reason"] = original["pause_reason"]
            for issue in replacements:
                db.execute(
                    "UPDATE model_usage SET kind='pull', issue=? WHERE repo=? AND kind='issue' AND issue=?",
                    (pull, repo, issue),
                )
                db.execute(
                    """UPDATE tasks SET state='superseded', token=NULL, generation=generation+1,
                       data=json_remove(data,'$.draft_checkpoints')
                       WHERE repo=? AND kind='issue' AND issue=?""",
                    (repo, issue),
                )
            if existing is not None:
                previous = known
                previous["linked_issues"] = data["linked_issues"]
                if data.get("assignment_issues"):
                    previous["assignment_issues"] = sorted({
                        *previous.get("assignment_issues", ()), *data["assignment_issues"]
                    })
                reopened = existing["state"] in {"complete", "cancelled"}
                if reopened:
                    previous["stage"] = "watch"
                    for key in (
                        "prepared",
                        "draft_checkpoints",
                        "model_attempt_failures",
                        "feedback",
                        "question",
                    ):
                        previous.pop(key, None)
                db.execute(
                    """UPDATE tasks SET data=?,state=?,due=?,generation=generation+?
                       WHERE repo=? AND kind='pull' AND issue=?""",
                    (
                        json.dumps(previous),
                        "queued" if reopened else existing["state"],
                        now if reopened else existing["due"],
                        int(reopened),
                        repo,
                        pull,
                    ),
                )
                return False
            db.execute(
                """INSERT INTO tasks VALUES(?,?,?,1,NULL,0,?,?,0,'pull')""",
                (repo, pull, state, due, json.dumps(data)),
            )
            return True

    def complete_missing_pulls(self, repo, open_pulls):
        with self.tx() as db:
            for row in db.execute(
                "SELECT issue FROM tasks WHERE repo=? AND kind='pull' AND state!='complete'",
                (repo,),
            ).fetchall():
                if row["issue"] not in open_pulls:
                    db.execute(
                        """UPDATE tasks SET state='complete',token=NULL,generation=generation+1
                           WHERE repo=? AND kind='pull' AND issue=?""",
                        (repo, row["issue"]),
                    )

    def recover_review_limit_pauses(self, repositories, *, pull=None):
        """Old round-limit pauses must watch for fresh review feedback again."""
        repositories = tuple(repositories)
        if not repositories:
            return 0
        selection = " AND repo IN (" + ", ".join("?" for _ in repositories) + ")"
        parameters = repositories
        if pull is not None:
            selection += " AND repo=? AND kind='pull' AND issue=?"
            parameters += pull
        with self.tx() as db:
            return db.execute(
                """UPDATE tasks SET state='queued',token=NULL,generation=generation+1,due=?,
                   data=json_remove(data,'$.pause_reason')
                   WHERE state='paused' AND json_extract(data,'$.stage')='watch'
                   AND json_extract(data,'$.pause_reason')='review repair round limit reached'"""
                + selection,
                (self.clock(), *parameters),
            ).rowcount

    def recover_provider_pauses(self, repositories, *, pull=None):
        """Recover only records paused by the old provider-exhaustion handler."""
        repositories = tuple(repositories)
        if not repositories:
            return 0
        selection = " AND repo IN (" + ", ".join("?" for _ in repositories) + ")"
        parameters = repositories
        if pull is not None:
            selection += " AND repo=? AND kind='pull' AND issue=?"
            parameters += pull
        with self.tx() as db:
            now = self.clock()
            return db.execute(
                """UPDATE tasks SET state='queued',token=NULL,generation=generation+1,due=?,
                   data=json_set(data,'$.provider_retry_count',1,'$.retry_at',?) WHERE """
                + _LEGACY_PROVIDER_PAUSE
                + selection,
                (now, now, PROVIDER_EXHAUSTED, *parameters),
            ).rowcount

    def fence(self):
        with self.tx() as db:
            db.execute(
                """UPDATE tasks SET generation=generation+1,token=NULL,state='paused',
                   data=json_set(data,'$.pause_reason','manual fence')
                   WHERE state IN ('running','queued','waiting') OR ("""
                + _LEGACY_PROVIDER_PAUSE
                + ")",
                (PROVIDER_EXHAUSTED,),
            )

    def clear_failures(self, job, *, progressed=False):
        with self.tx() as db:
            db.execute(
                """UPDATE tasks SET data=CASE WHEN ? OR state IN ('complete','shadow_complete')
                     THEN json_remove(data,'$.consecutive_failures','$.last_error','$.retry_at',
                         '$.provider_retry_count','$.provider_failures')
                     ELSE json_remove(data,'$.consecutive_failures') END
                   WHERE repo=? AND issue=? AND kind=? AND generation=?
                     AND attempts=? AND token IS NULL""",
                (
                    progressed,
                    job["repo"],
                    job["issue"],
                    job["kind"],
                    job["generation"],
                    job["attempts"] + 1,
                ),
            )

    def claim(self, ttl=900, *, pull: tuple[str, int] | None = None, repo_ttls=None):
        now = self.clock()
        selection = ""
        parameters = (now, now, now)
        if pull is not None:
            selection = " AND repo=? AND kind='pull' AND issue=?"
            parameters += pull
        with self.tx() as db:
            # GitHub issues and PRs share a number space. A mention stores its
            # subject in data, and an issue job can also own a PR in data.pull.
            row = db.execute(
                """SELECT * FROM tasks WHERE ((state='queued' AND due<=?)
                OR (state='running' AND expires<=?))
                AND NOT EXISTS (
                    SELECT 1 FROM tasks AS busy WHERE busy.repo=tasks.repo
                    AND busy.state='running' AND busy.expires>?
                    AND (
                      (busy.kind='mention' AND json_extract(busy.data,'$.mention.number') IN
                        (COALESCE(json_extract(tasks.data,'$.mention.number'),tasks.issue),
                         json_extract(tasks.data,'$.pull')))
                      OR (tasks.kind='mention' AND json_extract(tasks.data,'$.mention.number') IN
                        (busy.issue,json_extract(busy.data,'$.pull')))
                      OR json_extract(busy.data,'$.pull') IN
                        (COALESCE(json_extract(tasks.data,'$.mention.number'),tasks.issue),
                         json_extract(tasks.data,'$.pull'))
                      OR (busy.kind='pull' AND busy.issue=json_extract(tasks.data,'$.pull'))
                    )
                )"""
                + selection
                + " ORDER BY due,repo,kind,issue LIMIT 1",
                parameters,
            ).fetchone()
            if row is None:
                return None
            db.execute(
                """DELETE FROM model_activity WHERE repo=? AND kind=? AND issue=?
                AND slot!='last_success'""",
                (row["repo"], row["kind"], row["issue"]),
            )
            token = uuid.uuid4().hex
            if repo_ttls is not None:
                ttl = repo_ttls.get(row["repo"], ttl)
            db.execute(
                """UPDATE tasks SET token=?,state='running',expires=?,attempts=attempts+1
                WHERE repo=? AND issue=? AND kind=?""",
                (token, now + ttl, row["repo"], row["issue"], row["kind"]),
            )
            data = json.loads(row["data"])
            pull_number = row["issue"] if row["kind"] == "pull" else data.get("pull")
            return {**dict(row), "data": data, "token": token,
                    "pull_wake": self._pull_wake(db, row["repo"], pull_number)}

    def review_usage(self, job, revision):
        """Read observed cost across the leases that handled this exact review revision."""
        with self.tx() as db:
            rows = db.execute(
                """SELECT SUM(COALESCE(input_tokens,0)+COALESCE(output_tokens,0)) AS tokens,
                          COUNT(*)-SUM(complete) AS incomplete
                   FROM model_usage WHERE repo=? AND kind=? AND issue=? AND (
                       revision=? OR EXISTS (
                           SELECT 1 FROM json_each(CASE WHEN json_valid(revision) THEN revision ELSE '[]' END)
                           WHERE value=?
                       )
                   )
                   GROUP BY lease ORDER BY MAX(rowid)""",
                (job["repo"], job["kind"], job["issue"], revision, revision),
            ).fetchall()
        return {
            "reported_tokens": sum(row["tokens"] for row in rows),
            "incomplete_calls": sum(row["incomplete"] for row in rows),
            "last_lease_tokens": rows[-1]["tokens"] if rows and rows[-1]["incomplete"] == 0 else None,
        }

    def lease_model_calls(self, job):
        with self.tx() as db:
            return db.execute(
                """SELECT COUNT(*) FROM model_usage WHERE repo=? AND kind=? AND issue=? AND lease=?""",
                (job["repo"], job["kind"], job["issue"], job["token"]),
            ).fetchone()[0]

    @staticmethod
    def _merge_model_usage(db, call, lease, inputs, outputs, cached, complete=None):
        db.execute(
            """UPDATE model_usage SET
               input_tokens=coalesce(max(input_tokens,:inputs),input_tokens,:inputs),
               output_tokens=coalesce(max(output_tokens,:outputs),output_tokens,:outputs),
               cached_input_tokens=coalesce(max(cached_input_tokens,:cached),cached_input_tokens,:cached),
               complete=coalesce(:complete,complete) WHERE call=:call AND lease=:lease""",
            {"inputs": inputs, "outputs": outputs, "cached": cached, "complete": complete,
             "call": call, "lease": lease},
        )

    def observe_model(self, job, call, phase, role, provider, model, usage=None):
        key = (job["repo"], job["kind"], job["issue"])
        data = job["data"]
        members = data.get("active_group", {}).get("selectors")
        revision = data.get("active_review_key")
        if members:
            revision = json.dumps(list(members))
        elif revision:
            original = next((item.get("clarifies") for item in data.get("feedback", ()) if item["key"] == revision), None)
            if original:
                revision = json.dumps([revision, original])
        with self.tx() as db:
            now = self.clock()
            owns_job = db.execute(
                "SELECT 1 FROM tasks WHERE token=? AND expires>?", (job["token"], now)
            ).fetchone() is not None
            if phase == "read_metrics":
                db.execute(
                    """INSERT OR IGNORE INTO model_read_metrics SELECT call,?,? FROM model_usage
                       WHERE call=? AND lease=?""",
                    (usage["read_requests"], usage["repeat_reads"], call, job["token"]),
                )
                return
            if phase == "upstream_start":
                if not owns_job:
                    raise LeaseLost()
                db.execute(
                    """INSERT OR IGNORE INTO model_attempts
                       (id,call,lease,revision,role,provider,model,request_bytes,max_output_tokens)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        usage["id"], call, job["token"], revision or data.get("delivery"), role, provider, model,
                        usage["request_bytes"], usage.get("max_output_tokens"),
                    ),
                )
                return
            if phase == "upstream_finish":
                measured = usage.get("usage") or {}
                inputs, outputs, complete = token_counts(measured)
                db.execute(
                    """UPDATE model_attempts SET outcome=?,input_tokens=?,output_tokens=?,
                       cached_input_tokens=?,complete=? WHERE id=? AND call=? AND lease=?""",
                    (
                        usage["outcome"], inputs, outputs, measured.get("cached_input_tokens"),
                        complete, usage["id"], call, job["token"],
                    ),
                )
                # Persist the known portion immediately. The gateway may never deliver a
                # terminal exchange after a crash, but the finished attempts are durable.
                totals = db.execute(
                    """SELECT sum(input_tokens),sum(output_tokens),sum(cached_input_tokens)
                       FROM model_attempts WHERE call=? AND lease=?""",
                    (call, job["token"]),
                ).fetchone()
                self._merge_model_usage(db, call, job["token"], *totals)
                return
            if owns_job and phase in {"start", "end", "success"}:
                db.execute(
                    """INSERT OR IGNORE INTO model_usage (call,repo,kind,issue,lease,complete,revision)
                       VALUES (?,?,?,?,?,0,?)""",
                    (call, *key, job["token"], revision),
                )
            finished = phase in {"end", "success"}
            if finished:
                inputs, outputs, complete = token_counts(usage)
                # A fenced call can still report tokens spent under its original
                # lease, including after the PR job has adopted the usage row.
                self._merge_model_usage(
                    db, call, job["token"], inputs, outputs, (usage or {}).get("cached_input_tokens"), complete,
                )
            if finished and owns_job:
                db.execute(
                    "DELETE FROM model_activity WHERE repo=? AND kind=? AND issue=? AND slot=?",
                    (*key, call),
                )
            if owns_job and phase != "end":
                slot = "last_success" if phase == "success" else call
                db.execute(
                    "INSERT OR REPLACE INTO model_activity VALUES(?,?,?,?,?,?,?,?,?)",
                    (*key, slot, job["token"], role, provider, model, now),
                )
        if not owns_job:
            raise LeaseLost()

    def check(self, job):
        with self.tx() as db:
            if not db.execute(
                "SELECT 1 FROM tasks WHERE token=? AND expires>?",
                (job["token"], self.clock()),
            ).fetchone():
                raise LeaseLost()

    def save(self, job, state="running", delay=0):
        with self.tx() as db:
            now = self.clock()
            data = job["data"]
            if state == "queued" and data.get("stage") == "watch" and not data.get("retry_at"):
                number = job["issue"] if job["kind"] == "pull" else data.get("pull")
                if self._pull_wake(db, job["repo"], number) > job.get("pull_wake", 0):
                    delay = 0
            changed = db.execute(
                """UPDATE tasks SET data=?,state=?,due=?, token=?
                WHERE token=? AND expires>?""",
                (
                    json.dumps(data),
                    state,
                    now + delay,
                    job["token"] if state == "running" else None,
                    job["token"],
                    now,
                ),
            ).rowcount
            if not changed:
                raise LeaseLost()

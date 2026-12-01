import argparse
import json
import logging
import os
import re
import time
import tomllib
from math import isfinite
from pathlib import Path

import uvicorn

from .activity import control, status
from .intake import adopt_open_pulls, reconcile
from .mentions import mention_users
from .store import PROVIDER_EXHAUSTED, LeaseLost, Store
from .webhooks import create_app


_EXCLUDED_MODELS = "all eligible models excluded"
_PROVIDER_REASONS = {
    _EXCLUDED_MODELS,
    "Codex CLI unavailable",
    "Codex CLI exited unsuccessfully",
    "account or model ineligible",
    "authenticated gateway request failed",
    "deadline exceeded",
    "free eligibility unverified",
    "initial coding response did not use a tool",
    "invalid or missing credentials",
    "malformed request or upstream response",
    "missing endpoint or credentials",
    "model unavailable",
    "output token limit exceeded",
    "rate limited",
    "request in progress",
    "temporarily unavailable",
    "tool capability unverified",
    "upstream connection failed",
    "upstream timeout",
}


def _provider_failure_map(failures, aliases):
    if not isinstance(failures, dict):
        return {}
    safe = {}
    for alias in sorted(aliases):
        if alias not in failures:
            continue
        reason = failures[alias]
        recognized = isinstance(reason, str) and (
            reason in _PROVIDER_REASONS
            or re.fullmatch(r"upstream HTTP [1-5][0-9]{2}", reason)
        )
        safe[alias] = reason if recognized else "unclassified failure"
        if len(safe) == 32:
            break
    return safe


def _archive_candidate_failures(data):
    failures = data.pop("model_attempt_failures", [])
    if not failures:
        return
    from .executor import is_review_round_record

    recent = [*data.get("prior_model_attempt_failures", ()), *failures][-16:]
    data["prior_model_attempt_failures"] = [
        attempt
        if is_review_round_record(attempt)
        else {
            "candidate": {
                field: value[:160]
                for field, value in attempt.get("candidate", {}).items()
                if field in {"role", "route", "model", "configured_model"}
                and isinstance(value, str)
            },
            "reason": str(attempt.get("reason", "")).split(":", 1)[0][:160],
        }
        for attempt in recent
    ]


def _defer_provider(store, job, error, aliases):
    data = job["data"]
    previous = data.get("provider_retry_count", 0)
    count = 1 + previous if type(previous) is int and previous > 0 else 1
    now = store.clock()
    delay = 3 * 60 * 60
    try:
        cooldown = float(error.retry_at) if type(error.retry_at) in {int, float} else 0
    except OverflowError:
        cooldown = 0
    if isfinite(cooldown):
        delay = max(delay, cooldown - now)
    data.update(
        last_error=PROVIDER_EXHAUSTED,
        provider_retry_count=count,
        provider_failures=_provider_failure_map(error.failures, aliases),
        retry_at=now + delay,
    )
    _archive_candidate_failures(data)
    store.save(job, "queued", delay=delay)
    logging.getLogger(__name__).info(
        "provider_exhausted repo=%s kind=%s job=%s pull=%s generation=%s attempt=%s "
        "cycle=%s retry_in_seconds=%d provider_failures=%s",
        job["repo"], job["kind"], job["issue"], data.get("pull"), job["generation"],
        job["attempts"] + 1, count, delay, json.dumps(data["provider_failures"]),
    )


def _configured_limit(repo, config, key, default, maximum):
    value = config.get(key, default)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{repo} {key} must be an integer between 1 and {maximum}")
    return value


def run_worker(store, config, once=False, *, pull: tuple[str, int] | None = None):
    from .controller import Controller
    from .executor import (
        DockerRunner,
        Harness2Executor,
        Limits,
        PlainExecutor,
        ReviewRoundExhausted,
    )
    from .github import GitHubApp, GitHubNamedAccount
    from .mention_task import refresh_waiting_mentions
    from .providers import CODEX_ROUTE, ModelGatewayClient, ProviderExhausted, load_manifest

    repositories = config["repositories"]
    if pull is not None:
        repo, number = pull
        if not once or type(number) is not int or not 0 < number <= 2**63 - 1:
            raise ValueError(
                "targeted execution requires once and a positive pull number"
            )
        if repo not in repositories:
            raise ValueError(f"pull repository is not configured: {repo}")
        repositories = {repo: repositories[repo]}
    defaults = Limits()
    limits = {}
    for repo, cfg in repositories.items():
        mention_users(cfg)
        for flag in ("verify_before_refinement", "review_solver_fallback"):
            if flag in cfg and type(cfg[flag]) is not bool:
                raise ValueError(f"{repo} {flag} must be a boolean")
        for key, minimum in (("max_review_attempts", 1), ("max_review_tokens", 1), ("allowed_ci_rounds", 0)):
            if key in cfg and (type(cfg[key]) is not int or cfg[key] < minimum):
                raise ValueError(f"{repo} {key} must be an integer of at least {minimum}")
        if "review_groups" in cfg:
            from .review_groups import configured_groups

            if not isinstance(cfg["review_groups"], dict):
                raise ValueError(f"{repo} review_groups must map pull numbers to groups")
            for number, groups in cfg["review_groups"].items():
                configured_groups(groups, cfg.get("pull_checks", {}).get(number, []))
        model_requests = _configured_limit(
            repo, cfg, "model_requests", defaults.model_requests, 256
        )
        rollout_requests = None
        if "rollout_requests" in cfg:
            image = cfg.get("verification_image")
            if not isinstance(image, str) or not image.strip() or image.startswith("-"):
                raise ValueError(
                    f"{repo} rollout_requests requires an explicit verification_image"
                )
            rollout_requests = _configured_limit(
                repo, cfg, "rollout_requests", None, model_requests
            )
        limits[repo] = Limits(
            wall_time=_configured_limit(repo, cfg, "wall_time", defaults.wall_time, 3600),
            model_requests=model_requests,
            concurrent_probes=_configured_limit(repo, cfg, "concurrent_probes", defaults.concurrent_probes, 6),
            commands=_configured_limit(repo, cfg, "commands", defaults.commands, 512),
            rollout_requests=rollout_requests,
        )
    # Allow the editor its full time budget plus time to revalidate and publish.
    repo_ttls = {repo: max(1800, limit.wall_time + 300) for repo, limit in limits.items()}
    auth_mode = config.get("github_auth", "app")
    app = account = None
    if auth_mode == "app":
        app = GitHubApp(
            os.environ["GITHUB_APP_ID"],
            Path(os.environ["GITHUB_APP_PRIVATE_KEY_FILE"]).read_text(),
        )
    elif auth_mode == "named-account":
        account = GitHubNamedAccount(
            config["bot_login"],
            os.environ.get("GH_CONFIG_DIR", ""),
            gh=config.get("github_cli", "gh"),
        )
    else:
        raise ValueError("github_auth must be app or named-account")
    gateway = ModelGatewayClient.from_env()
    manifest = load_manifest()
    aliases = {
        "gateway",
        CODEX_ROUTE,
        *manifest["web"],
        *manifest["catalog"],
        *manifest.get("superagent", {}).get("providers", {}),
    }
    controllers = {}
    for repo, cfg in repositories.items():
        if cfg.get("mode", "shadow") not in {"shadow", "canary"}:
            raise ValueError("mode must be shadow or canary")
        if cfg.get("backend", "plain") not in {"plain", "harness2"}:
            raise ValueError("backend must be plain or harness2")
        api = app.installation(cfg["installation_id"]) if app is not None else account
        backend = (
            Harness2Executor if cfg.get("backend") == "harness2" else PlainExecutor
        )
        runtime = cfg.get("worker_runtime", "runsc")
        executor = backend(
            DockerRunner(cfg["worker_image"], runtime=runtime),
            gateway,
            limits[repo],
            verification_runner=(
                DockerRunner(cfg["verification_image"], runtime=runtime)
                if "verification_image" in cfg
                else None
            ),
        )
        controllers[repo] = Controller(store, api, executor, cfg, config["bot_login"])
    store.recover_provider_pauses(repositories, pull=pull)
    store.recover_review_limit_pauses(repositories, pull=pull)
    next_sync = 0
    online = set()
    while True:
        events = store.events() if pull is None else ()
        if pull is None and (events or time.monotonic() >= next_sync):
            event_repos = {event["id"]: json.loads(event["payload"])["repository"]["full_name"] for event in events}
            full_scan = time.monotonic() >= next_sync
            affected = set(event_repos.values())
            failed = set()
            for repo, controller in controllers.items():
                if not full_scan and repo not in affected:
                    continue
                try:
                    if account is not None:
                        count = adopt_open_pulls(
                            controller.api,
                            store,
                            repo,
                            controller.config,
                            config["bot_login"],
                        )
                        if count:
                            logging.getLogger(__name__).info(
                                "Adopted %s open PR(s) in %s", count, repo
                            )
                    reconcile(
                        controller.api,
                        store,
                        repo,
                        {**controller.config, "bot_login": config["bot_login"]},
                    )
                    refresh_waiting_mentions(
                        controller.api, store, repo, controller.config, config["bot_login"],
                    )
                    if repo not in online:
                        logging.getLogger(__name__).info(
                            "Listening to %s for assignments to %s (optional label: %s)",
                            repo,
                            controller.config.get("assignee") or config["bot_login"],
                            controller.config.get("label"),
                        )
                        online.add(repo)
                except Exception as err:
                    logging.error(
                        "Reconciliation failed for %s (%s)", repo, type(err).__name__
                    )
                    failed.add(repo)
                    online.discard(repo)
            for delivery, repo in event_repos.items():
                if repo not in failed:
                    store.ack(delivery)
            if full_scan:
                next_sync = time.monotonic() + 60
        job = store.claim(ttl=1800, pull=pull, repo_ttls=repo_ttls)
        if job:
            before = (job["data"]["stage"], job["data"].get("last_commit"))
            try:
                data = job["data"]
                if data.get("last_error") == PROVIDER_EXHAUSTED and "retry_at" in data:
                    # Also recover exclusions saved before exhaustion archived them.
                    _archive_candidate_failures(data)
                    data.pop("retry_at")
                controllers[job["repo"]].run(job)
            except LeaseLost:
                pass
            except ProviderExhausted as err:
                try:
                    _defer_provider(store, job, err, aliases)
                except LeaseLost:
                    pass
            except Exception as err:
                job["data"]["last_error"] = (
                    str(err)
                    if isinstance(err, ReviewRoundExhausted)
                    else type(err).__name__
                )
                progress = job["data"].get("finding_progress") or {}
                tracked = (isinstance(err, ReviewRoundExhausted) and progress.get("key")
                           and progress["key"] == job["data"].get("active_review_key"))
                if tracked:
                    count = progress.get("rejected_attempts", 1)
                else:
                    count = job["data"].get("consecutive_failures", 0) + 1
                    job["data"]["consecutive_failures"] = count
                delay = max(30, min(3600, 2 ** min(count, 10)))
                state = "paused" if not tracked and count >= 5 else "queued"
                if tracked:
                    progress["next_retry_at"] = store.clock() + delay
                logging.getLogger(__name__).error(
                    "Task %s#%s failed (%s) kind=%s stage=%s generation=%s attempt=%s "
                    "consecutive_failures=%s next_state=%s retry_in_seconds=%d",
                    job["repo"], job["issue"], type(err).__name__, job["kind"],
                    job["data"]["stage"], job["generation"], job["attempts"] + 1,
                    count, state, delay if state == "queued" else 0,
                )
                try:
                    store.save(job, state, delay)
                except LeaseLost:
                    pass
            else:
                after = (job["data"]["stage"], job["data"].get("last_commit"))
                store.clear_failures(
                    job,
                    progressed=(
                        after[0] in {"watch", "reply"}
                        or after[1] != before[1]
                        or "prepared" in job["data"]
                    ),
                )
                if after != before:
                    logging.getLogger(__name__).info(
                        "%s %s #%s entered %s (commit %s)",
                        job["repo"],
                        job["kind"],
                        job["issue"],
                        after[0],
                        after[1] or "pending",
                    )
        if once:
            if pull is not None and not job:
                logging.getLogger(__name__).info("No due pull job for %s #%s", *pull)
            return
        if not job:
            time.sleep(3)


def main():
    logging.basicConfig()
    logging.getLogger("github_harness_agent").setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo", help="Configured repository for the selected job")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--pull", type=int, help="Pull request number")
    target.add_argument("--issue", type=int, help="Assigned issue number for status and operator controls")
    target.add_argument("--delivery", help="GitHub delivery ID for a mention job")
    parser.add_argument(
        "command",
        choices=[
            "serve",
            "work",
            "once",
            "status",
            "retry",
            "resume",
            "pause",
            "fence",
        ],
    )
    args = parser.parse_args()
    pull = None
    number = args.issue if args.issue is not None else args.pull
    targeted = args.repo is not None or number is not None or args.delivery is not None
    if args.command in {"pause", "retry", "resume"} or targeted:
        if (
            not args.repo
            or (number is None and not args.delivery and args.command != "status")
            or (number is not None and not 0 < number <= 2**63 - 1)
            or (args.command == "once" and args.pull is None)
            or args.command not in {"once", "status", "pause", "resume", "retry"}
        ):
            parser.error(
                "Use --repo and --issue, --pull or --delivery for job controls. "
                "Targeted once requires --repo and --pull."
            )
        if args.pull is not None:
            pull = (args.repo, args.pull)
    with args.config.open("rb") as f:
        config = tomllib.load(f)
    if args.repo is not None and args.repo not in config["repositories"]:
        parser.error(f"pull repository is not configured: {args.repo}")
    store = Store(config["database"])
    if args.command == "serve":
        app = create_app(
            store,
            os.environ["GITHUB_WEBHOOK_SECRET"].encode(),
            config["repositories"],
            bot_login=config["bot_login"],
        )
        uvicorn.run(
            app, host=config.get("host", "127.0.0.1"), port=config.get("port", 8080)
        )
    elif args.command in {"status", "pause", "retry", "resume"}:
        if args.command != "status":
            try:
                control(store, args.repo, args.pull, args.command, issue=args.issue, delivery=args.delivery)
            except ValueError as error:
                parser.error(str(error))
        rows = list(status(store, args.repo, args.pull, issue=args.issue, delivery=args.delivery))
        if (number is not None or args.delivery is not None) and not rows:
            parser.error("No tracked job for the selected issue, pull request or delivery")
        for row in rows:
            print(json.dumps(row))
    elif args.command == "fence":
        store.fence()
    else:
        run_worker(store, config, once=args.command == "once", pull=pull)

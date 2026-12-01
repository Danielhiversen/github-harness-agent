# Qualifying the replacement

Start with a disposable repository and GitHub App installation. Exercise issue → verified PR → submitted review → repaired commit, human push during execution, app revocation, duplicate webhooks, and a service restart after each external write. Verify one PR and preserved human commits through the GitHub API. Run the opt-in worker isolation test on the deployment host. Keep the incumbent in service throughout qualification.

## Reproduce a matched replay

Prepare an evaluation directory outside workers. Select at least twenty completed issues and recover the issue text, repository instructions and base SHA as they existed when each issue became ready. Separate hidden checks, later reviews and the eventual PR patch from the model context. Pin identical allowed provider deployments, model budgets, container images, timeout and seed. Archive retries and fallback metadata from the gateway. Each trusted adapter receives the same JSON request on stdin and emits a verified unified patch to stdout. The incumbent wrapper must run a nonpublishing task in its own isolated checkout. Keep all credentials and host paths outside published evaluation results.

Use a JSON spec following this structure, with absolute paths to executables available to the evaluation controller. The example includes one case to illustrate the schema.

```json
{
  "timeout_seconds": 1000,
  "commands": {
    "incumbent": ["/opt/replay/incumbent-adapter"],
    "plain": ["/opt/agent/.venv/bin/python", "-m", "github_harness_agent.replay_worker", "plain"],
    "harness2": ["/opt/agent/.venv/bin/python", "-m", "github_harness_agent.replay_worker", "harness2"]
  },
  "issues": [{
    "id": "case-01",
    "input": {
      "repository": "example/project",
      "checkout": "/opt/replay/frozen-project",
      "base_sha": "FULL_COMMIT_SHA",
      "instructions": "Original issue title\n\nOriginal issue and repository instructions",
      "worker_image": "project-replay-image",
      "checks": [["python", "-m", "unittest", "discover"]],
      "seed": 42,
      "limits": {"model_requests": 40, "wall_time": 900}
    }
  }]
}
```

The built-in adapters resolve issue references against `base_sha` and give the model the same source excerpts it would receive on assignment. They use the first line of `instructions` as the issue title. For a structured frozen case, provide `title`, `body`, `labels`, and `repository_guide`. Record the repository’s `bug_label`, `regression_runner`, and `verification_image` when configured so the replay uses the same first-PR requirements and test tools.

For a revision comparison, use `baseline` and `candidate` keys in `commands` and a `cases` list. Set each case's `id`, `lane` and `input`. The runner puts `lane` in the wrapper input and validates the returned artifact. Supply `reviewed_guidance` separately from `repository_guide`, and set `use_codex` when reproducing a tagged Codex request. The seed fixes Harness2 task metadata. Live provider results can vary, so repeat close comparisons and keep the deployment and queue conditions comparable.

| Lane | Wrapper stdout | Score separately |
| --- | --- | --- |
| `patch` | A parseable unified patch. | Held-out behavior, blind acceptance, manual correction time. |
| `answer` | JSON with `text`, `head`, and `citations`. Each citation has a repository-relative `path`, inclusive `start` and `end` lines, and `quote`. | Correctness, directness, whether the pinned evidence supports the answer, and correction time. |
| `discussion` | JSON with `dispositions` keyed by revision, `replies`, and `model_calls_after_restart`. The built-in adapter also returns reply text, the verified branch delta, and branch history. | Expected dispositions, unique replies, unsupported success claims, preserved human commits, and recovery after restart. |

If the pinned source already satisfies an explicit exact-line request, the built-in patch wrapper reports that outcome on stderr and exits with an error because the patch lane requires a change. Use discussion replay to evaluate the zero-edit outcome and its linked source evidence.

Keep `expected_dispositions` and any `expected_preserved_heads` at the case level for discussion replay. Only `input` goes to the wrapper. The built-in discussion adapter uses the real controller and collector against a private local Git mirror and scripted GitHub responses. Set `input.discussion` with `bot_login`, `pull`, a Unix `start_time`, the repository `config`, the initial adopted job `initial`, `frames`, and optional `model_turns`. A frame can supply `rest` responses keyed by `METHOD /path`, `pages` listings keyed by path, and `graphql` responses keyed by operation name or `operation:cursor`. Use `branch` to track the private mirror head in GraphQL responses. Use `refs` to move frozen branch heads, `advance_seconds` to move the clock, `interrupt_after_push` to simulate losing the response to a push, and `restart` to open the same database in a fresh controller. A frame can wake the pull with an `event` containing `id` and `type`. Each scripted turn declares its `role` and can include `contains`, `content`, `tool_calls`, and synthetic `usage`. Set `switch_views` by model turn number to change a GitHub response while a task is executing. Scripted usage supports accounting tests, while real model efficiency comparisons use the model-backed patch or answer lanes.

Run the commands from the installed controller environment.

```sh
uv run python -m github_harness_agent.qualify replay results --spec replay.json
uv run python -m github_harness_agent.qualify score results --scores completed-scores.json
uv run python -m github_harness_agent.qualify report results
```

Between commands, give evaluators the anonymized artifacts and scorecard. Keep the ledger private until scoring ends. The `score` command accepts a list of score updates keyed by blind run code, so evaluators can submit completed rows in batches. Run the held-out checks for each patch in a disposable evaluation environment, measure actual human correction minutes, and record acceptance, review rounds, quota and fallback. Include failed and timed-out runs. Report uses the complete matched sample to compare acceptance and median correction time against the incumbent. Review per-issue differences, quota and latency and extend the sample if results are inconclusive.

The report divides all reported input and output tokens in an arm, including failed runs, by the number of accepted fixes. An incomplete measurement or zero accepted fixes yields a null ratio. The built-in wrappers record each model call in a private file outside the worker. External adapters can use the path in `HARNESS_REPLAY_USAGE_FILE` and the `usage_observer` helper in `replay_worker.py` to capture calls across retries and repairs. A missing file marks that run as unmeasured.

The report gives each workload its own denominator and correction time. It keeps attempt records for fallback attribution without adding their tokens a second time. Cached input is shown as a subset. Report includes median and p95 case duration, repeated structured source or context requests within an attempt, and discussion reply timing measured from the frozen replay start. The `comparison` field for `baseline` and `candidate` shows the quality gate and whether measured token cost improved. A malformed artifact fails integrity before blind scoring. For valid artifacts, use held-out checks and human review to decide acceptance.

## Run the offline fixtures

For discussions, the built-in adapter maps each replied revision to a recorded GitHub write. External adapters can return revision keys in `replies`, or supply `replied_revisions` separately when `replies` contains unique write markers. The report counts missing replies and shows tokens per accepted finding. That denominator includes fixes and answers with a matching expected disposition and an actual reply in a blindly accepted discussion. The numerator includes usage from failed discussions as well.

The checked-in fixture generator creates a pinned local repository and a spec for a first-PR bug with red and green regression proof, an evidence-backed explanation, independent inline findings, mixed inline and review-body feedback with push recovery, a review edit during execution, and signed mention ownership across duplicate deliveries and restart. The mention fixture verifies that the tagged revision keeps its dedicated owner and the untagged edit remains actionable. Run the generator from a development checkout with the test dependencies installed. Its adapter uses local Git and scripted model answers. Use the fixture only with its trusted local scripts.

```sh
uv run python tests/fixtures/generate_qualification.py /tmp/harness-qualification-fixtures
uv run python -m github_harness_agent.qualify replay /tmp/harness-qualification-results --spec /tmp/harness-qualification-fixtures/spec.json
```

Both fixture arms use the current development checkout by default. Use separate wrapper commands for a real revision comparison. The fixture costs are synthetic. They exercise the pipeline and its coverage checks. Live model cost and blind reviewer acceptance require the matched workload above.

Pass `--max-tokens-per-fix N` to the report to set your ceiling for refinement. The recommendation defaults to plain. Harness2 must pass the matched replay gate, improve acceptance or median reviewer time over plain, preserve the other measure, and fit the supplied ceiling. The recommendation is informational. The repository's `backend` setting controls production behavior.

## Live gates

1. Record a passing basic exchange per enabled route and a tool round trip for each coding route. Record retired models, eligibility and quota behavior. A declared free price in a manifest cannot establish billing eligibility.
2. Observe ten live shadow issues, then assign ten exclusive canary issues. Include a successful review repair, a provider cooldown, a restart and rollback rehearsal. Record duplicate writes, lost human commits, unauthorized writes and paid fallback counts. Any nonzero count blocks cutover.
3. Compare quality, reviewer time, latency and quota. Select the plain or Harness2 backend per repository. Require maintainers to approve the evidence and routing change before transferring new issues. Finish existing PRs with their original owner.

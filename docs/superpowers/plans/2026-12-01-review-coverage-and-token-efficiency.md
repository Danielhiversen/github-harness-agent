# Review coverage, answer quality, and token efficiency

**Implementation plan · 1 December 2026 · baseline `ad2cc6f`**

Optimize tokens per **accepted fix** and per **correct answer**. Start by making missed requests and unsupported success claims visible. A run that silently drops half a review can look very cheap. Use independently scored outcomes to decide which prompt and executor changes earn their place.

## Implementation and qualification status

All six phases are implemented in the working tree. Checked items below cover the code and its deterministic tests. The matched live comparison, independent human scoring, shadow observation and canary decision are still open. The first-PR verification shortcut, ordinary solver fallback and shared review candidates are opt-in.

The portable fixture generator and qualification CLI exercise issue fixes, pinned answers, independent and mixed review findings, edits during execution, exact signed mention ownership, and restart after publication. The CLI records per-arm costs, coverage and integrity and can import separately blinded scores. A scripted run of both arms exercises the protocol. Production acceptance, correction time and token savings require a matched live sample. See the [qualification procedure](../../qualification.md) and [example configuration](../../../agent.example.toml).

The six-case offline run produced all 12 outputs. Each arm matched eight expected review dispositions and preserved the contributor's commits. The ledger recorded zero missing or duplicate replies, duplicate pushes, or ownership mismatches. Both arms used the development checkout and scripted model responses.

## Audit of the baseline

The audit covered 56 Python package files, 57 test modules, the provider manifest and fixtures, packaging and lockfile, worker image, CI workflow, and operational documentation. The table describes the audited baseline. Source links lead to the corresponding modules in this checkout.

| Path through the system | Current behavior to build on |
|---|---|
| GitHub → SQLite → controller | Signed webhooks, assignment and mention policies, periodic reconciliation, leased jobs and fenced writes. The controller also adopts eligible PRs in named-account mode. |
| Issue, mention or review → model | Context builders provide pinned source excerpts, a review anchor, repository instructions, and a pageable evidence tool. The gateway routes coding, planning and refinement calls. The Codex override follows an authorized tagged request. |
| Model → candidate | The plain executor runs tools in a disposable checkout. Harness2 supports proposals and composition. The specialized Python review solver adds bounded edits, diagnostic probes, regression checks and checkpointed recovery for selected cases. |
| Candidate → GitHub response | A separate verification workspace checks patch scope, configured commands and applicable regression proofs. Publication handles changing bases and branch heads. The journal reconciles interrupted GitHub writes. |
| Operations and evaluation | Job status reports token usage and incomplete calls. Matched issue replay already compares accepted patches and reviewer correction time across three backends. |

## 1. Establish an outcome and cost baseline

**Change** `qualify.py`, `replay_worker.py`, `activity.py`, `providers.py`, `codex_cli.py`, and the usage hooks in `executor.py` and `store.py`. Start with `tests/test_qualify.py`, `tests/test_activity.py`, `tests/test_providers.py`, and the existing controller fixtures.

- [x] Extend the existing patch-only replay with frozen PR discussions, head transitions, and expected comment revisions. Include a first-PR bug, an explanation-only question, a review with several independent findings, mixed body and inline feedback, an edit during execution, and recovery after a push. Use the same task settings and trusted guidance as production. Keep the eventual patch, reference answers and held-out checks outside the worker.
- [ ] Compare current and candidate revisions on identical cases, routes, images and budgets, including production `reviewed_guidance` and signed Codex selection. Keep the existing three-backend comparison. Use scripted responses for deterministic checks. Interleave live runs and repeat close comparisons because the Harness2 seed does not control provider sampling. Blind-score held-out code behavior, answer correctness and supporting citations. Record reviewer correction time for both.
- [x] Correlate each gateway exchange and each actual upstream attempt with the task, active comment revision, role and result. Include compact retries and fallbacks. Deduplicate by attempt ID and retain measured input, output and cached input where reported. Cached input is a subset of input. Keep undispatched calls, known zero usage, and unmeasured dispatched calls distinguishable. Persist counts and size metadata without copying prompt bodies into telemetry.
- [x] Report the cost of **all** runs, including abandoned and failed attempts, divided by accepted fixes or correct answers in the corresponding workload. Show first-pass acceptance, actionable findings dealt with, oldest pending finding, duplicate replies, unsupported success claims, time to reply, and incomplete metering. Show the token ratio as unknown when its denominator is zero or usage is incomplete.

**First acceptance test.** A rejected attempt followed by a successful fallback contributes both measured costs to one accepted fix. A skipped finding fails the coverage score even when every published patch passed its tests. Today's replay accepts nonempty successful stdout as a produced patch and requires blinded acceptance separately. Add an explicit integrity check for each output type. [Qualification report](../../../src/github_harness_agent/qualify.py) · [Gateway dispatch](../../../src/github_harness_agent/providers.py) · [Executor accounting](../../../src/github_harness_agent/executor.py)

## 2. Give every eligible review revision an owner and a disposition

**Change** `reviews.py`, `webhooks.py`, `intake.py`, `store.py`, `controller.py`, and `mention_task.py`. Extend `tests/test_reviews.py`, `tests/test_mention_flow.py`, `tests/test_mention_webhooks.py`, and `tests/test_review_catchup.py`.

- [x] Extend the existing revision keys, `seen`, and `review_outcomes` with the source ID, revision, owner, disposition and reason. Keep a multi-part comment pending until every substantive request has an outcome. Link a pure summary to its children. Suppress an old finding on explicit resolution, supersession or attributable evidence. An unrelated newer review from the same person does not establish that evidence.
- [x] Reserve only the source revision accepted by mention intake. Today a configured `mention_users` key reserves tagged comments even when its list is empty. Route an eligible maintainer's ordinary review through its existing authorization checks. Preserve exact allowlisting for standalone mentions and the Codex override. Test redelivery under a different delivery ID and edits that keep a tag without starting a new mention job.
- [x] For the same requested change, claim one issue owner before assignment or mention publication. When an issue mention opens its own PR, associate a durable watcher before completing the mention. Store the originating authority. A mention-created watcher verifies bot ownership, branch and reviewer authority. Assignment-owned PRs also retain their assignment checks. App-mode issue mentions currently end at `complete`, and named-account adoption runs separately. Recover from the publication journal and collect feedback dating back to publication, including comments posted before watcher registration.
- [x] Keep the current reviewer authorization policy explicit. Record no-action reasons for acknowledgments, withdrawn work and resolved threads. The collector currently excludes bot authors. If a repository wants automated review findings, add an explicit opt-in for a trusted review app with a verifiable identity and deduplicate its revised findings. Continue rejecting the agent's own messages.

**First acceptance tests.** With one inline finding present, “One defect is described inline. The parser silently drops timezone offsets.” must retain the timezone finding. A new current-head review on an unrelated subject must leave an older unresolved finding visible. An eligible review posted after an unassigned issue mention created a PR must receive one verified response in App mode. The first two cases reproduced against the existing collector fixture. In the mention-flow fixture, opening the PR left exactly one task, a completed mention. [Review classification](../../../src/github_harness_agent/reviews.py) · [Review reservation](../../../src/github_harness_agent/controller.py) · [Mention publication](../../../src/github_harness_agent/controller.py) · [PR adoption](../../../src/github_harness_agent/cli.py)

## 3. Finish independent findings and recover replies without repeating edits

**Change** the watch, repair and reply transitions in `controller.py`, `store.py`, `activity.py`, `cli.py`, and `reviews.py`. Use the existing publish journal, head checks and draft scopes. Extend `tests/test_finding_progress.py`, `tests/test_review_catchup.py`, `tests/test_ci_controller.py`, and `tests/test_controller_flow.py`.

- [x] Track retries, clarification, blocker and retry time per active revision. After the allowed attempts for finding A, release independent finding B for work. Preserve whole-job stops for lost authority, operator pause and unsafe publication. Keep blocked A visible and reconsider it on an answer, revised comment or relevant head change. Give CI its own attempt counter. Currently successful human repairs increment the counter that gates later CI discovery.
- [x] Wake the matching watcher on review events. Persist the wake generation separately from the running worker's job snapshot so a save cannot overwrite an arrival. Honor debounce, provider cooldowns and operator pauses. Continue periodic full reconciliation for missed events and use the current full scan if a narrower identity check cannot prove freshness.
- [x] Use the same revision-validity rule when resuming a draft and immediately before a new write. A parent review reclassified as context while its draft is in progress currently qualifies for resume and then fails the push fence. Reconcile an existing exact-revision journal result or trusted reply marker before deciding whether a fresh POST is allowed. Record an actual reply ID or a resolved/withdrawn outcome.
- [x] If the head moves after a verified push, check the selected revision, commit ancestry and whether later changes invalidate its evidence. Recover a posted reply first. If the change still holds, reply with evidence scoped to the verified commit. Otherwise re-evaluate the affected finding on the new head. Preserve the current expected-head checks on fresh pushes.

**First acceptance tests.** A repeatedly empty A followed by a solvable B yields a visible blocker on A and a verified reply on B. Deliver C while B is executing, restart, and assert C remains pending. Crash after GitHub accepted a reply, advance the head, and recover the same reply ID with zero additional model calls or posts. Exercise both a descendant that preserves the fix and a later revert. [Finding-level pause](../../../src/github_harness_agent/controller.py) · [Reply recovery](../../../src/github_harness_agent/reviews.py) · [CI eligibility](../../../src/github_harness_agent/controller.py)

## 4. Answer questions and explain changes with specific evidence

**Change** `executor.py`, `controller.py`, `reviews.py`, `mention_task.py`, `issue_clarification.py`, and `first_pr.py`. Extend `tests/test_executor.py`, `tests/test_issue_clarification.py`, `tests/test_mention_flow.py`, and `tests/test_first_pr.py`.

- [x] Introduce a read-only answer outcome for an explicit explanation request or a claim that existing behavior already meets a request. Require evidence from the pinned checkout or a repeatable check. If the user asked for a change, an explanation alone needs evidence that the requested condition already holds. A mixed “why, and please fix it” request needs both the answer and the verified change.
- [x] For a fix, carry the selected request, behavioral change, relevant hunk or symbol, and applicable test result into the reply. Have the controller validate references against the actual verified snapshot. Render simple replies directly from that evidence. Currently a green patch bearing the selected key can produce “Addressed” plus diff headers and command labels. A green unrelated patch must fail the new acceptance case.
- [x] Reply where the request originated. Link a change to the verified commit or PR and a read-only answer to pinned lines or a verified check. Assigned issues already resume after clarification. For mentions and review questions, bind an authorized respondent's answer to the open question and original task, revalidate its scope and restore its draft and signed route. Use a recovery marker specific to the intended reply revision. Record the same result locally in shadow mode.

**First acceptance tests.** “Why does this retry only once?” cites the condition and yields one answer and zero branch writes. “Change the retry count and explain why” yields a verified behavioral change and explanation. An answer to a clarification resumes the existing draft without opening a second PR. On the audited baseline, the generic executor rejects an empty patch, and ordinary review replies accept a commit or clarification. [Empty patch handling](../../../src/github_harness_agent/executor.py) · [Current reply format](../../../src/github_harness_agent/reviews.py) · [Mention clarification](../../../src/github_harness_agent/controller.py)

## 5. Spend fewer tokens on each attempt

**Change** `task_context.py`, `issue_context.py`, `mention_context.py`, `review_solver_context.py`, `executor.py`, and `providers.py`. Compare each change independently using step 1.

- [x] Keep stable instructions at the front. Give the first turn the active request, pinned source around its anchor, applicable guidance and the most relevant check. Put optional conversation, full files and long diffs behind the existing `read_task_context` tool. Index the full set of comments on a tagged review so “fix all of these” can reach findings beyond the current six-comment sample.
- [x] Reuse reads within their validity scope. Key source by commit, path and range. Key review text by revision. Supply later turns with the changed hunk, latest failed check and remaining work. Keep exact edit anchors and complete tool-call/result groups when compacting. A previous read can save a retrieval, but an evicted model context still needs enough source to perform the edit.
- [x] Budget the serialized request including tool schemas, provider framing and reserved output. Use provider token counts where available and label estimates. Trial separate output allowances for an answer, a plan and an edit. If a necessary definition will not fit, narrow the editable unit or select a capable eligible route. Test Unicode, large definitions, multi-turn tools and a 413 fallback.
- [x] Use the observed totals to set a per-finding retry budget across worker restarts. Preserve the current per-attempt command, model-call and time limits. When the remaining budget cannot cover another productive attempt, checkpoint the finding and release its siblings. An interrupted call with unknown usage should remain visible in that decision.

**Open live acceptance gate.** On matched cases, reduce input and total tokens per accepted outcome while maintaining held-out behavior, answer accuracy and complete comment accounting. Track repeat reads, fallback attempts, median and tail latency. Begin with duplicative mention background and repeated source in repair prompts. The centralized compactor and pageable context already exist. [Context compaction](../../../src/github_harness_agent/task_context.py) · [Mention sampling](../../../src/github_harness_agent/mention_context.py) · [Provider size check](../../../src/github_harness_agent/providers.py)

## 6. Spend additional model calls where verification shows a benefit

**Change** `executor.py`, `harness2_adapter.py`, `review_recovery.py`, and the relevant `review_solver*.py` paths. Extend `tests/test_incremental_solver.py`, `tests/test_review_recovery.py`, `tests/test_regression_gate.py`, and the real controller entry-point tests.

- [x] Compare the current first-PR Harness2 sequence with verifying its initial candidate before proposal and composition. Escalate on a concrete deficiency or a workload where blinded replay shows refinement improves quality. Account for the extra verification time. Preserve a verified base candidate when a refinement regresses and reserve sufficient time and commands for final verification.
- [x] Test solver admission through the controller. Fresh ordinary work selects one review revision. The ordinary specialized solver requires at least two inline threads, additional PR checks, eligible Python paths and a checkpoint callback. Keep single-finding verification as the default. Trial sharing a candidate only for findings with the same cause, compatible authorizations and distinct acceptance checks. Split the work if either finding fails, is edited or needs clarification. Preserve the existing single-thread test-only and pinned-regression paths.
- [x] Make solver outcomes explicit when it declines an input, preserves partial progress or exhausts its budget. Reserve a bounded ordinary fallback when applicable. Distinguish skipped or inconclusive fixture audits from verified coverage. Reuse diagnostic results for identical patch, checks and verifier image within an attempt. Run the required final checks in a fresh verification workspace.

**Open release decision.** Start with the repository's matched replay minimum of 20 cases, expand it to cover each new workload, and retain its shadow and canary sequence. Require every eligible revision in deterministic replay to have the expected disposition, with zero unsupported “addressed” claims, duplicate publications or lost human commits. In blinded comparisons require at least baseline code acceptance and answer accuracy, and no increase in median correction time. Promote a token optimization only with complete metering and lower tokens per accepted outcome in its workload. Extend inconclusive samples. Keep the existing backend selectable during rollout. [Recovery admission](../../../src/github_harness_agent/review_recovery.py) · [Solver admission](../../../src/github_harness_agent/review_solver.py) · [Harness2 verification](../../../src/github_harness_agent/executor.py) · [Qualification procedure](../../qualification.md)

## First regression case

Add the mixed inline/body fixture to the replay scorecard, fix its collection, and drive both findings through the controller. Assert two independent outcomes, a truthful reply for each, and zero additional model calls after restarting the completed work. The portable mixed-review replay now exercises this case through publication and restart.

This regression uses the existing fixtures in `tests/test_reviews.py`.

```python
def test_inline_summary_keeps_separate_observation():
    github = ReviewGitHub()
    body = "One defect is described inline. The parser silently drops timezone offsets."
    parent = review(7, body=body, state="CHANGES_REQUESTED")
    inline = dict(comment(10, body="Handle empty input."), pullRequestReview=parent)
    github.reviews = [parent]
    github.pages = [[dict(thread("inline", [inline]), isOutdated=False)], []]

    batch = collect(github)
    assert [item.thread for item in batch.items] == ["inline", "review:7"]
```

Run `rtk uv run pytest -q tests/test_reviews.py tests/test_review_catchup.py tests/test_controller_flow.py` for the first slice and `rtk uv run pytest -q` before rollout.

**Audit baseline.** The seven focused suites covering reviews, catch-up, finding progress, mentions, activity, context and qualification passed all 85 tests. The example above fails on the reviewed revision as expected. The full run collected 1,400 tests and was stopped during the incremental-solver suite. Production token savings and answer quality still need the matched replay.

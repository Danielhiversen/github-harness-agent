# github-harness-agent
Python GitHub App for taking an assigned issue through a verified change, pull request and review repairs. Start in shadow mode. A single-host SQLite controller tracks task ownership and recovers pending GitHub writes. It can run a plain coding agent or one step of sequential Harness2 refinement.

## Run locally

1. Install Python 3.12 and uv. Run `uv sync --locked` and `uv run pytest -q`. The locked environment includes the exact upstream Harness2 revision.
2. Prepare a Linux worker with Docker, the runsc runtime and a trusted image containing the target project's test dependencies. Follow the [worker guide](docs/workers.md).
3. Set up the [model gateway](docs/model-gateway.md). Run a live smoke test on every route enabled for the pilot. Use only account/model combinations with confirmed free access.
4. Create a GitHub App and install it on one test repository. Grant repository metadata, checks and commit statuses read access, plus issues, contents and pull requests read/write access. Subscribe to Issues, Issue comment, Pull request, Pull request review, Pull request review comment, Check run and Status events. Configure its webhook URL to reach the controller's HTTPS reverse proxy at `/webhook`.
5. Copy `agent.example.toml` to `agent.toml`. Supply your repository name, installation ID, App bot login, branch convention, trusted worker image and exact check argv lists. Set `GITHUB_APP_ID`, `GITHUB_APP_PRIVATE_KEY_FILE`, `GITHUB_WEBHOOK_SECRET`, `MODEL_GATEWAY_URL` and `MODEL_GATEWAY_TOKEN` in the appropriate services. Restrict access to the database and its directory because it contains issue text, patches and review history.
6. Run the two commands below as separate processes from the same directory. Assign a test issue to the account named by the repository’s `assignee`, which defaults to `bot_login`. If you configure a `label`, a maintainer must also apply it. Existing deployments that use a label must assign their issues when upgrading. Set issue dependencies using GitHub's native blocked-by relationship. The worker rechecks ownership and the issue title and body before publishing. A requirements edit returns the job to the queue and makes any saved patch a draft for the revised request. The polling fallback also picks up missed webhook events.

```sh
uv run github-harness-agent --config agent.toml serve
uv run github-harness-agent --config agent.toml work
```

Use `status` to inspect jobs and `once` to process a single iteration. Shadow mode saves the patch and evidence in the database without a GitHub write. For a canary, set the mode to `canary`, select a separate pilot label and database, and restart both processes. The incumbent and replacement must have exclusive ownership of their respective issues. A verified patch becomes a draft PR and passes to review after local required checks succeed. Branch protection and merge approval remain with the repository.

Set `model_requests` and `commands` in a repository's configuration to cap model calls and agent tool commands per coding attempt. They default to 40 and 64 and accept integers from 1 to 256 and 1 to 512, respectively. Set `wall_time` to cap an attempt in seconds. It defaults to 900 and accepts integers from 1 to 3600.

Set `verification_image` to run required checks in a separate trusted image with the same worker runtime. The verification image needs Git, tar, and the tools and fixtures used by the required checks. The model's tool workspace uses `worker_image`. The controller pins the local verification image ID. After a restart it rechecks a saved patch if the image, required commands or verification settings changed. PR recovery refreshes the bot-authored description and checks before marking the PR ready.

The first PR for a reproducible bug requires a named test that fails by assertion on the pinned base and passes with the fix. A `bug` label (configurable with `bug_label`) or an issue form headed `### Issue type` with the answer `Bug` or `Bug report` explicitly selects this check. The worker also recognizes concrete bug descriptions. It supports configured pytest, unittest and `node --test` commands. Repositories using Go or another Python, JavaScript or TypeScript test framework can set `regression_runner` to a trusted command in the verification image. Supported new test filenames include `test_*.py`, `*_test.py`, `*_test.go`, and `*.test` or `*.spec` followed by `.js` or `.ts`. Repositories with an unrecognized launcher and no adapter run their configured checks.

A `regression_runner` command receives the report path followed by the new test paths as separate arguments. It must run those tests, write JUnit XML with unique testcase class and name pairs, and return exit code 0 for a pass or 1 for a test failure. Record test-body assertion failures with a failure message starting with `AssertionError`. Record setup, import, or compilation errors as errors. The worker compares the same named test on both revisions. For TypeScript, provision a verification image with the loader or runtime required by the project.

When an issue names a tracked file or traceback line, the first implementation turn includes a short excerpt from the pinned commit and a nearby test when available. The agent can request surrounding lines through `read_task_context`.

With an explicit `verification_image`, set `rollout_requests` to cap model turns in each rollout. It accepts integers from 1 through `model_requests`. The executor stages the current patch at the cap and qualifies it through the usual required checks. Harness2 proposals, composition, and all rollouts still share `model_requests`.

To process only an existing adopted PR job, run `uv run github-harness-agent --config agent.toml once --repo example/project --pull 20`. The job must be due or have an expired lease.

The controller checks the reviewer and PR head, records acknowledgments such as “Thanks!”, and verifies actionable findings individually by default. It records the commit, relevant source evidence, checks and reply ID, or asks for clarification on the item. A finding that exhausts its retries remains visible in `blocked_findings` while the worker continues with other feedback. Set `max_review_attempts` to cap rejected attempts per finding. It defaults to five. Set `max_review_tokens` for an optional token budget across worker runs. Incomplete usage can block another attempt when this budget is enabled. Provider failures advance to the next eligible free provider and respect provider cooldowns. To roll back, stop the worker, run `uv run github-harness-agent --config agent.toml fence`, reconcile each open branch and PR, then assign outstanding issues to one owner before restoring incumbent intake.

Set `trusted_review_apps` to opt in to automated findings. Map each GitHub bot login to its authenticated GraphQL bot node ID. An opted-in app can report findings. Human maintainer authorization is required for changes to protected tests and pinned regression directives.

Explicit questions receive a reply with links to the pinned source lines. Mixed requests get a verified change and an explanation of the resulting behavior. Reply to an inline clarification on its thread. For a PR conversation question, include the reference from the bot's question. An authorized reply can resume the original request and its saved work.

A single request such as “Change `config/settings.txt` to contain the exact line `enabled = true`” can receive an already-satisfied reply. The worker checks the complete line in the named tracked file at the public commit and links to it. This path uses zero model calls and leaves repository branches untouched. Requests that need edits or further verification go through the coding flow.

Two Harness2 options default to false. `verify_before_refinement` checks the initial first-PR candidate and returns it immediately when it passes. `review_solver_fallback` allows one ordinary coding pass when an eligible specialized repair stalls and enough verification budget remains.

For findings with a known common cause, an operator can declare a group of two or three exact inline revisions on the same Python file. Give each member a distinct named pytest case in the verification image and register its full argument vector in the PR's `pull_checks`. Each member needs an assertion failure on the original checkout and a pass on the shared candidate. A missing proof, edit or clarification returns the work to individual handling. The example configuration shows the group format. [Example configuration](agent.example.toml)

### Monitor or resume a pull request

```sh
uv run github-harness-agent --config agent.toml status --repo example/project --pull 20
uv run github-harness-agent --config agent.toml retry --repo example/project --pull 20
uv run github-harness-agent --config agent.toml pause --repo example/project --pull 20
uv run github-harness-agent --config agent.toml resume --repo example/project --pull 20
```

The `token_usage` field accumulates reported input and output tokens across implementation, retries, and review repairs, starting at upgrade. It counts unfinished calls and missing provider measurements in `incomplete_calls`. Status also includes the active model calls, last successful model and timestamp, next scheduled poll or retry, blocker, and saved draft names. A call can briefly show an empty provider while the gateway selects a route. Retry advances a queued job to the next worker cycle. Pause applies to a queued job. Resume releases an individual paused job, allowing one more repair round when its limit was reached. These controls preserve the saved draft, branch checks and active worker lease.

The worker saves bounded patches after editing commands. A replacement worker restores the matching draft, including its last command results, and checks it in a fresh workspace before publication. Harness2 keeps each candidate's draft separately. If the selected refinement of a recovered draft fails verification, the worker can verify the completed base candidate against the same checks before publishing. Reviewers can supply long threads and CI diagnostics. The initial prompt contains a bounded excerpt and the worker can request individual pages when it needs more detail.

After a push the controller checks both GitHub Check Runs and individual commit statuses, including CircleCI reports. A new failure on the agent's recorded PR head can schedule a CI repair. The controller verifies that the failure and branch head are still current before pushing. `allowed_ci_rounds` controls the separate CI repair allowance and defaults to three.

Before creating an issue branch, the controller fetches the current target branch. It rebases existing task commits against the PR's current target before editing and refreshes the target again before pushing. If replaying the commits conflicts, the controller compares the final PR tree and the target with their common ancestor. It can replay the combined result as a single commit on the target when Git can merge the final changes or the target already covers the conflicting ignore rules or pytest discovery paths. Ambiguous conflicts pause the job for a maintainer. If the target advances during execution, the controller rebases the patch and reruns the required checks. Pushing with an expected branch head protects concurrent contributors' commits.

### Answer an agent question before the first PR

When the agent needs a decision, it saves its draft and posts one question on the assigned issue. The job enters `waiting` and makes no model calls while it waits. A new comment from a maintainer with write access or a change to the issue title or description returns the job to the queue. The next attempt receives the question, the answer or revised requirements, and the saved draft. Enable GitHub's **Issue comment** webhook event for immediate reconciliation. Polling also picks up answers. Shadow mode records the question and draft locally.

To see the blocker for an unpublished issue, run `uv run github-harness-agent --config agent.toml status --repo example/project --issue 17`. If an implementation paused after an execution failure, correct the cause and run `uv run github-harness-agent --config agent.toml resume --repo example/project --issue 17`. The issue selector also supports `pause` and `retry`.

The global `fence` command also pauses issues waiting for an answer. After an operator resumes the issue, the next reconciliation checks for replies and issue edits that arrived during the pause.

### Start a coding task with an @mention

Set `mention_users` in each repository's section of `agent.toml`, then restart both `serve` and `work`. Use exact GitHub logins without the `@` prefix. Matching is case-insensitive. An omitted or empty list disables mention intake for that repository.

```toml
[repositories."example/project"]
mention_users = ["octocat", "another-maintainer"]
```

An allowed user can write, for example, “@your-github-app please fix the empty response described above.” Use the account configured as `bot_login`. For an App named `your-github-app[bot]`, either `@your-github-app` or `@your-github-app[bot]` works. Tag the agent in an open issue or PR description, a conversation comment, a submitted PR review or an inline review comment. Editing your own message to add the tag also starts a task. The worker checks the original message again before publishing. To replace a pending request, withdraw it and tag the agent in a new message. The listener uses signed webhooks and requires the event subscriptions in step 4.

The worker passes the tagged message to the configured coding backend with the title, description and recent conversation. For a PR it also includes review and diff excerpts and works from the PR head. Issue mentions can start work without assignment and respect configured label and dependency gates. Shadow mode saves the verified patch locally. In canary mode an issue mention opens a PR, and a PR mention updates its same-repository feature branch. For a fork or a default branch the agent posts a link to a verified commit for cherry-picking.

Run `status --repo example/project` to find a mention's delivery ID. Select that job with `--repo example/project --delivery ID` for `status`, `pause`, `retry` or `resume`.

When an issue mention opens a PR, the worker registers a watcher for subsequent authorized review feedback in both App and named-account mode. It can recover the watcher after publication. Tagged reviews include a pageable index of their inline findings.

A second issue mention with the same request links to the existing verified PR. A distinct follow-up uses the current head of that bot-owned PR, reruns its checks, and replies on the original issue. If the branch or ownership cannot be verified, the worker asks for clarification. A new authorized request can proceed after an earlier PR closed without merging.

To use the Codex CLI as the model for one task, start your message with the configured bot handle followed by `--codex`.

```text
@your-github-app --codex fix the empty response described above.
```

The same mention allowlist applies. The prefix selects Codex for every model call in that task, including Harness2 proposal and refinement calls. Ordinary mentions and assignments use the configured model routes. See the [Codex CLI gateway setup](docs/model-gateway.md#codex-cli-for-a-tagged-task).

## Use a dedicated GitHub account

The worker can use an existing GitHub CLI login for a dedicated account with access to the configured repositories. Set the top-level `github_auth` to `"named-account"` and `bot_login` to the account's GitHub login. `installation_id` is required only in App mode. Set `GH_CONFIG_DIR` in the controller service to the dedicated, existing GitHub CLI configuration directory. Place `gh` on the service's `PATH` or set `github_cli` to its absolute executable path. The worker selects the configured account on `github.com` and checks `/user` before polling or leasing work. Set the repository's `worker_runtime` to the Docker runtime installed on the worker host if it differs from `runsc`. [GitHub CLI account selection](https://cli.github.com/manual/gh_auth_token)

Run `work` for polling. For signed webhooks, separately configure an authorized repository webhook and run `serve` with `GITHUB_WEBHOOK_SECRET`. The named-account credential stays in controller process memory after startup. Restart the controller after replacing the GitHub CLI credential.

In named-account mode, each scan also discovers open pull requests authored by that account with a head branch in the configured repository. The controller adopts each PR for review handling on its existing branch, including PRs created before deployment and PRs without a linked issue. Adoption runs before assigned issue intake. A review repair uses the PR's current target, rechecks branch ownership and head, and replies on the original PR after verification.

### Repair an outdated test in a review

The review worker reads the reported code from the current checkout. A free model can replace a unique text fragment or create a file using `edit_file`. For actionable review feedback, the worker verifies the first coding draft in a fresh sandbox. A failed check can trigger one more coding pass with the draft and failing test names. Successful drafts proceed through the branch and target checks before the agent pushes to the existing PR.

If an existing Python test enforces behavior that the review changes, a maintainer can authorize a change to that test's body. Include the selector on its own line in the submitted GitHub review body, for example:

```text
Allow test update: tests/test_training_rows.py::TestBuildDataset::test_saved_run
```

The selector can also name a module-level test. The permission applies to the named test on the reviewed commit of an adopted PR. The verifier checks the scope of the amendment and runs the configured checks.

When new coverage is part of the requested fix, say so explicitly in the review, for example `Add regression tests for both boundaries.` The worker asks the model for a new test module and checks for it before publishing. For a configured pytest launcher, it runs the requested tests separately and checks the pytest report. A rejected draft goes back to the model with the reason for rejection.

During review repair, the worker snapshots the draft before running a recognized check. If the check creates, overwrites, or recreates a deleted file, the worker preserves the pre-check draft for that path. A subsequent edit by the model can still be committed. This tracking covers configured commands and common test runners invoked directly or through supported wrappers.

## Qualify a replacement

Use the [qualification guide](docs/qualification.md) and [implementation plan](docs/superpowers/plans/2026-11-17-github-agent.md) for matched replay, shadow and canary gates. Offline tests exercise recovery, provider contracts and both executors. Live GitHub, provider, isolation and reviewer-time evidence are additional cutover requirements.

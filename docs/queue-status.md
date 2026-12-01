# Agent queue status

Run the following command to inspect the live agent queue:

```sh
uv run github-harness-agent --config agent.toml status
```

The status command is read-only and can run while the worker is active. The operator sees the current state of queued and in-progress agent runs for the configured repository.

To inspect one pull request, supply `--repo OWNER/REPO --pull NUMBER` before `status`. During review repair, `active_finding` links to the selected GitHub request and includes its file and line when available. It also reports how many other requests are pending.

Counters start when the worker first tracks a finding on a particular commit. `model_turns` counts model requests and the edit counters record accepted and rejected edit-tool operations. A successful edit can still fail verification. Older jobs show null counters until their next tracked attempt. Two consecutive empty attempts trigger a focused edit on the next attempt. A third empty attempt pauses the job. The top-level `blocker`, `provider_failures`, and `next_retry_at` describe provider availability and operator intervention separately from the finding counters.

`token_usage` totals gateway exchanges over the life of the job. It includes reports from failed exchanges, counts unknown usage in `incomplete_calls`, and shows cached input when a provider reports it. `upstream_attempts` counts observed dispatches, incomplete attempts, and attempts that stopped before generation. `repository_reads` counts structured source and context requests and how often a request repeated within the same attempt. The qualification report includes these counts and median and p95 replay latency.

`last_verification` reports `not_run` until a candidate reaches verification, then `passed` or `failed` for the finding.

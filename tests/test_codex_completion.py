import json
import sys
from textwrap import dedent

import pytest
from fastapi.testclient import TestClient

from github_harness_agent import codex_cli
from github_harness_agent.executor import RUN_TOOL, Limits, TaskSnapshot, _Budget
from github_harness_agent.providers import (
    ModelGatewayClient,
    ProviderExhausted,
    ProviderRouter,
    create_model_gateway,
    load_manifest,
)


def test_codex_budget_round_trips_a_harness_tool_result(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(
        f"#!{sys.executable}\n"
        + dedent("""\
        import json
        import sys

        request = json.load(sys.stdin)
        assert request["tools"][0]["function"]["name"] == "run"
        messages = request["messages"]
        assert messages[0]["content"] == "Read the status file"
        if messages[-1]["role"] == "tool":
            assert messages[-1]["content"] == "status-is-ready"
            assert messages[-1]["tool_call_id"] == messages[-2]["tool_calls"][0]["id"]
            reply = {"content": "The status is ready.", "tool_calls": []}
        else:
            reply = {"content": None, "tool_calls": [
                {"name": "run", "arguments": '{"argv":["cat","status.txt"]}'},
            ]}
        print(json.dumps({"type": "item.completed", "item": {
            "id": "answer", "type": "agent_message", "text": json.dumps(reply),
        }}))
        print(json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 6, "cached_input_tokens": 2, "output_tokens": 3,
        }}))
    """)
    )
    binary.chmod(0o755)
    monkeypatch.delenv("MODEL_GATEWAY_CODEX_CLI", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))

    events = []
    task = TaskSnapshot(
        "org/repo",
        "a" * 40,
        "Read the status file",
        (),
        use_codex=True,
        observe_model=lambda *event: events.append(event),
    )
    budget = _Budget(Limits(wall_time=20, model_requests=2), lambda: False, task)
    messages = [{"role": "user", "content": task.instructions}]
    gateway = create_model_gateway(ProviderRouter(load_manifest(), []), "token")
    with TestClient(gateway) as http:
        client = ModelGatewayClient("http://testserver", "token", client=http)
        first = budget.complete(client, "coding", messages, [RUN_TOOL])
        [call] = first.tool_calls
        assert call["function"]["name"] == "run"
        assert json.loads(call["function"]["arguments"]) == {
            "argv": ["cat", "status.txt"]
        }
        messages.extend(
            [
                {"role": "assistant", "content": first.content, "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": "status-is-ready",
                },
            ]
        )
        second = budget.complete(client, "coding", messages, [RUN_TOOL])

    assert second.content == "The status is ready."
    assert second.tool_calls == ()
    routes, usage = budget.route_usage()
    assert [route.route for route in routes] == ["codex-cli", "codex-cli"]
    assert usage == {"input_tokens": 12, "output_tokens": 6, "cached_input_tokens": 4}
    assert [event[1] for event in events] == [
        "start", "attempt", "upstream_start", "upstream_finish", "success"
    ] * 2


def test_missing_and_excluded_codex_executable(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_GATEWAY_CODEX_CLI", str(tmp_path / "missing"))
    with pytest.raises(ProviderExhausted) as missing:
        codex_cli.complete_codex(role="proposal", messages=[])
    assert missing.value.failures == {"codex-cli": "Codex CLI unavailable"}

    with pytest.raises(ProviderExhausted) as excluded:
        codex_cli.complete_codex(
            role="proposal", messages=[], exclude=[("codex-cli", "codex-default")]
        )
    assert excluded.value.failures == {"gateway": "all eligible models excluded"}
    assert excluded.value.usage == {"input_tokens": 0, "output_tokens": 0}


def test_running_codex_executable_times_out(tmp_path, monkeypatch):
    binary = tmp_path / "slow-codex"
    binary.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(10)\n")
    binary.chmod(0o755)
    monkeypatch.setenv("MODEL_GATEWAY_CODEX_CLI", str(binary))
    with pytest.raises(ProviderExhausted) as error:
        codex_cli.complete_codex(role="proposal", messages=[], timeout=0.05)
    assert error.value.failures == {"codex-cli": "upstream timeout"}


@pytest.mark.parametrize("case", ["malformed", "undeclared", "native", "over_limit"])
def test_rejected_codex_output_reports_only_reason_and_known_usage(monkeypatch, case):
    private_text = "private fixture text"
    calls = [{"name": private_text, "arguments": "{}"}] if case == "undeclared" else []
    answer = (
        private_text
        if case == "malformed"
        else json.dumps({"content": private_text, "tool_calls": calls})
    )
    events = []
    if case == "native":
        events.append(
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": private_text,
                },
            }
        )
    events.extend(
        [
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": answer},
            },
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 5, "output_tokens": 8},
            },
        ]
    )
    output = "\n".join(json.dumps(event) for event in events).encode()
    monkeypatch.setattr(codex_cli, "_invoke", lambda prompt, timeout: output)
    with pytest.raises(ProviderExhausted) as error:
        codex_cli.complete_codex(
            role="proposal",
            messages=[],
            tools=[RUN_TOOL],
            max_output_tokens=7 if case == "over_limit" else 8,
        )
    expected = (
        "output token limit exceeded"
        if case == "over_limit"
        else "malformed request or upstream response"
    )
    assert error.value.failures == {"codex-cli": expected}
    assert error.value.usage == {"input_tokens": 5, "output_tokens": 8}
    assert private_text not in str(error.value)

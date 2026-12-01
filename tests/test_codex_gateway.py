import json

import httpx
import pytest
from fastapi.testclient import TestClient

from github_harness_agent.providers import (
    Completion,
    ModelGatewayClient,
    ProviderExhausted,
    ProviderRouter,
    create_model_gateway,
    load_manifest,
)


@pytest.fixture
def gateway(monkeypatch):
    def complete_codex(
        *,
        role,
        messages,
        tools,
        timeout,
        exclude,
        provider_offset,
        after_provider,
        max_output_tokens,
    ):
        if ("codex-cli", "codex-default") in exclude:
            raise ProviderExhausted(
                None,
                {"gateway": "all eligible models excluded"},
                usage={"input_tokens": 0, "output_tokens": 0},
            )
        return Completion(
            f"{messages[-1]['content']} ({max_output_tokens})",
            (),
            "codex-cli",
            "actual-codex-model",
            role,
            {"input_tokens": 5, "output_tokens": 2},
            configured_model="codex-default",
        )

    monkeypatch.setattr("github_harness_agent.codex_cli.complete_codex", complete_codex)
    router = ProviderRouter(load_manifest(), ())
    with TestClient(create_model_gateway(router, "token")) as http:
        yield http, ModelGatewayClient("http://testserver", "token", client=http)


@pytest.mark.parametrize("observed", [False, True])
def test_codex_route_requires_auth_and_keeps_free_route_separate(gateway, observed):
    http, client = gateway
    messages = [{"role": "user", "content": "hello"}]
    request = {"role": "proposal", "messages": messages, "max_output_tokens": 128}
    attempts = []
    monitor = (
        {"on_attempt": lambda *attempt: attempts.append(attempt)} if observed else {}
    )
    suffix = "/observed" if observed else ""
    assert http.post("/codex/complete" + suffix, json=request).status_code == 401
    with pytest.raises(ProviderExhausted):
        client.complete(**request, **monitor)
    assert attempts == []
    result = client.complete(**request, **monitor, use_codex=True)
    assert (result.role, result.route, result.model, result.configured_model) == (
        "proposal",
        "codex-cli",
        "actual-codex-model",
        "codex-default",
    )
    assert result.content == "hello (128)"
    assert result.usage == {"input_tokens": 5, "output_tokens": 2}
    assert attempts == ([("codex-cli", "codex-default")] if observed else [])


@pytest.mark.parametrize("observed", [False, True])
def test_excluded_codex_route_reports_exhaustion_and_spend(gateway, observed):
    _, client = gateway
    attempts = []
    monitor = (
        {"on_attempt": lambda *attempt: attempts.append(attempt)} if observed else {}
    )
    with pytest.raises(ProviderExhausted) as failure:
        client.complete(
            role="coding",
            messages=[],
            use_codex=True,
            exclude=[("codex-cli", "codex-default")],
            **monitor,
        )
    assert failure.value.failures == {"gateway": "all eligible models excluded"}
    assert failure.value.usage == {"input_tokens": 0, "output_tokens": 0}
    assert attempts == []


@pytest.mark.parametrize("status", [404, 405])
def test_older_gateway_cannot_redirect_codex_to_free_providers(status):
    requests = []

    def dispatch(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(status if request.url.path.endswith("/observed") else 404)

    with httpx.Client(transport=httpx.MockTransport(dispatch)) as http:
        client = ModelGatewayClient(
            "https://gateway.invalid/prefix/", "token", client=http
        )
        with pytest.raises(ProviderExhausted):
            client.complete(
                role="coding",
                messages=[],
                max_output_tokens=88,
                use_codex=True,
                on_attempt=lambda *_: None,
            )
    assert [path for path, _ in requests] == [
        "/prefix/codex/complete/observed",
        "/prefix/codex/complete",
    ]
    assert requests[0][1] == requests[1][1]
    assert requests[0][1]["max_output_tokens"] == 88

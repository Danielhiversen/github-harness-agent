import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from github_harness_agent.executor import Harness2Executor, Limits, NeedsClarification, PlainExecutor
import test_executor
import test_mention_flow


fixture = test_executor.fixture
start = test_mention_flow.start


class AnswerGateway:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def complete(self, **request):
        self.calls.append(request)
        return SimpleNamespace(role=request["role"], route="fixture", model="script", configured_model="script",
                               usage={"input_tokens": 10, "output_tokens": 4}, tool_calls=(),
                               content=json.dumps(next(self.outputs)))


def test_answer_searches_pinned_source_and_validates_citation_without_edits(fixture):
    task, checkout, runner = fixture
    (checkout / "number.txt").write_text("uncommitted\n")
    gateway = AnswerGateway([
        {"read": "number.txt", "start": 1},
        {"answer": "The configured value is three.", "citations": [
            {"path": "number.txt", "start": 1, "end": 1, "quote": "3"},
        ]},
    ])
    result = PlainExecutor(runner, gateway).answer(task, checkout)
    assert "three" in result.text and result.citations[0].quote == "3"
    assert f"/blob/{task.base_sha}/number.txt#L1" in result.render(task.repository)
    assert len(gateway.calls) == 2 and runner.workspaces == []
    assert [(call["role"], call["max_output_tokens"]) for call in gateway.calls] == [("answer", 1200)] * 2
    assert (checkout / "number.txt").read_text() == "uncommitted\n"


def test_answer_cannot_cite_uncommitted_text(fixture):
    task, checkout, runner = fixture
    (checkout / "number.txt").write_text("99")
    gateway = AnswerGateway([{"answer": "It's 99.", "citations": [
        {"path": "number.txt", "start": 1, "end": 1, "quote": "99"}
    ]}])
    with pytest.raises(NeedsClarification):
        PlainExecutor(runner, gateway, Limits(model_requests=1)).answer(task, checkout)


@pytest.mark.parametrize("kind", ["issue", "pull"])
def test_signed_question_receives_one_answer_on_the_original_subject(start, kind):
    from github_harness_agent.controller import Controller
    from github_harness_agent.store import Store

    store, api, _, controller = start(kind=kind, message="@widget-helper --codex Why is the value one?")
    gateway = AnswerGateway([
        {"read": "value", "start": 1},
        {"answer": "The pinned configuration sets the value to one.",
         "citations": [{"path": "value", "start": 1, "end": 1, "quote": "one"}]},
    ])
    reopened = Store(store.path, store.clock)
    worker = Controller(reopened, api, PlainExecutor(None, gateway), controller.config, test_mention_flow.BOT)
    worker.run(reopened.claim())
    head = api.main if kind == "issue" else api.refs["topic"]
    assert all(call["role"] == "answer" and call["use_codex"] for call in gateway.calls)
    assert len(api.comments) == 2 and f"/blob/{head}/value#L1" in api.comments[-1]["body"]
    assert not api.updates and not api.pulls and reopened.claim() is None


@pytest.mark.parametrize(("message", "expected"), [
    ("@helper --codex Why does this retry only once?", True),
    ("Could you explain the timeout in retry.py?", True),
    ("Does this already retry cancelled requests?", True),
    ("Why does this retry only once? Please fix it.", False),
    ("Change the retry count and explain why.", False),
    ("Could you fix the failing test?", False),
    ("Why does the parser skip a row? Would you also repair that?", False),
    ("Can we delete the retry loop?", False),
    ("Can this parser already handle null values?", True),
    ("@helper-extra Why does this retry?", False),
])
def test_read_only_intent_preserves_mixed_change_requests(message, expected):
    from github_harness_agent.answers import requests_answer
    assert requests_answer(message, "helper") is expected


def test_verify_first_stops_after_passing_initial_candidate(fixture):
    task, source, runner = fixture
    gateway = test_executor.ScriptedGateway("open('number.txt','w').write('4\\n')")
    result = Harness2Executor(runner, gateway).execute(replace(task, verify_before_refinement=True), source)
    assert result.refinement.selected_candidate == "base"
    assert set(gateway.roles) == {"coding"} and len(runner.workspaces) == 2
    assert result.checks[0].returncode == 0

"""Exercise grouping through the leased controller, Git publication, and thread replies."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from github_harness_agent import controller as controller_module
from github_harness_agent.controller import Controller, git
from github_harness_agent.executor import CheckEvidence, NeedsClarification
from github_harness_agent.reviews import Feedback, ReviewBatch
from github_harness_agent.store import Store

from test_mention_flow import LocalGitHub, commit
from test_mention_webhooks import BOT, REPO


class ReviewGitHub(LocalGitHub):
    def __init__(self, checkout):
        super().__init__(checkout, "pull")
        head = commit(checkout, "surface.py", "alpha = False\nbeta = False\ngamma = False\n")
        self.subject["head"]["sha"] = self.refs["topic"] = head
        self.subject["user"] = {"login": BOT}
        self.replies = []
        self.after_push = None
        self.findings = [
            Feedback(
                f"comment:{number}:initial", f"thread-{number}", number,
                f"Set {name} to true.", "maintainer", "surface.py", line,
            )
            for line, (number, name) in enumerate(zip((71, 72, 73), ("alpha", "beta", "gamma")), 1)
        ]

    def rest(self, method, path, *, json=None, params=None):
        if method == "POST" and path.endswith("/replies"):
            root = int(path.split("/")[-2])
            reply = {"id": 200 + len(self.replies), "user": {"login": BOT},
                     "in_reply_to_id": root, **json}
            self.replies.append(reply)
            return reply
        return super().rest(method, path, json=json, params=params)

    def paginate(self, path, params=None):
        if path.endswith("/pulls/3/comments"):
            return self.replies
        return super().paginate(path, params)

    def graphql(self, query, variables):
        assert variables["thread"].startswith("thread-")
        return {"node": {"isResolved": False}}

    def push(self, *args, **kwargs):
        super().push(*args, **kwargs)
        if self.after_push:
            callback, self.after_push = self.after_push, None
            callback()


@pytest.fixture
def review_group(tmp_path, monkeypatch):
    now = [100]
    store = Store(tmp_path / "jobs.sqlite", lambda: now[0])
    api = ReviewGitHub(tmp_path / "repo")
    alpha, beta, _ = api.findings
    commands = [
        ["pytest", "/review_checks/test_surface.py::test_alpha"],
        ["pytest", "/review_checks/test_surface.py::test_beta"],
    ]
    config = {
        "mode": "canary", "checks": [["check"]],
        "pull_checks": {"3": commands},
        "review_groups": {"3": {"surface": dict(zip((alpha.key, beta.key), commands))}},
    }
    store.adopt_pull(REPO, 3, {
        "stage": "watch", "pull": 3, "branch": "topic", "author": BOT,
        "base": "main", "base_sha": api.main, "title": "Feature", "body": "",
        "linked_issues": [], "adopted_at": "1970-01-01T00:00:01+00:00",
        "round": 0, "seen": [], "threads": [],
    }, "agent/")
    monkeypatch.setattr(controller_module, "collect_reviews", lambda *args, **kwargs: ReviewBatch(
        api.subject["head"]["sha"],
        tuple(item for item in api.findings if item.key not in kwargs["seen"]),
    ))

    authored = []
    behavior = SimpleNamespace(after_edit=None, clarify=False, missing_proof=False, meter_alpha=False, config=config)

    def execute(task, checkout, cancelled):
        names = tuple(name for name in ("alpha", "beta", "gamma") if f"Set {name} to true." in task.instructions)
        authored.append((names, task.group_selectors))
        if task.group_selectors:
            assert task.review_recovery
            assert len(task.review_recovery.feedback) == len(task.group_selectors)
        if behavior.clarify and "alpha" in names:
            raise NeedsClarification("Which default should alpha use?")
        if behavior.meter_alpha and "alpha" in names:
            task.observe_model("alpha-edit", "start", "coding", None, None)
            task.observe_model("alpha-edit", "success", "coding", "gateway", "fixture",
                               {"input_tokens": 6, "output_tokens": 4})
        path = checkout / "surface.py"
        source = path.read_text()
        for name in names:
            source = source.replace(f"{name} = False", f"{name} = True")
        path.write_text(source)
        if behavior.after_edit:
            callback, behavior.after_edit = behavior.after_edit, None
            callback()
        return SimpleNamespace(
            patch=git(checkout, "diff"), checks=(CheckEvidence(("check",), 0, "ok"),),
            usage={}, route_trace=(), refinement=None,
            group_proofs={
                key: f"Independent proof for {selector.split('::')[-1]}."
                for key, selector in task.group_selectors
                if not behavior.missing_proof or not selector.endswith("test_beta")
            },
        )

    runner = Controller(store, api, SimpleNamespace(execute=execute), config, BOT)

    def tick():
        now[0] += 60
        runner.run(store.claim())

    return api, authored, behavior, tick


def test_grouped_repairs_attribute_proof_to_each_thread_and_run_remaining_sibling(review_group):
    api, authored, _, tick = review_group
    tick()
    assert [names for names, _ in authored] == [("alpha", "beta")]
    assert len(authored[0][1]) == 2
    assert len(api.updates) == 1
    assert [reply["in_reply_to_id"] for reply in api.replies] == [71, 72]
    first, second = [reply["body"] for reply in api.replies]
    assert "Independent proof for test_alpha." in first
    assert "Independent proof for test_beta." not in first
    assert "Independent proof for test_beta." in second
    assert "Independent proof for test_alpha." not in second
    assert "alpha = True" in first and "alpha = True" not in second
    assert "beta = True" in second and "beta = True" not in first
    assert "diff --git" not in first and "diff --git" not in second
    tick()
    assert authored[-1] == (("gamma",), ())
    assert len(api.updates) == 2 and api.replies[-1]["in_reply_to_id"] == 73


def test_edit_during_grouped_execution_fences_push_and_releases_both_live_revisions(review_group):
    api, authored, behavior, tick = review_group
    behavior.after_edit = lambda: api.findings.__setitem__(
        0, replace(api.findings[0], key="comment:71:edited", body="Set alpha to true. Use the default.")
    )
    tick()
    assert len(authored[0][1]) == 2
    assert not api.updates and not api.replies
    tick()
    tick()
    assert authored[1:] == [(("alpha",), ()), (("beta",), ())]
    assert len(api.updates) == 2
    assert [reply["in_reply_to_id"] for reply in api.replies] == [71, 72]
    assert "Use the default." in api.replies[0]["body"]


def test_group_clarification_splits_then_runs_unblocked_sibling(review_group):
    api, authored, behavior, tick = review_group
    behavior.clarify = True
    tick()
    assert len(authored[0][1]) == 2
    assert not api.updates and not api.replies
    tick()
    assert authored[-1] == (("alpha",), ())
    tick()
    assert len(api.replies) == 1 and "Which default" in api.replies[0]["body"]
    tick()
    assert authored[-1] == (("beta",), ())
    assert len(api.updates) == 1 and api.replies[-1]["in_reply_to_id"] == 72


def test_group_patch_with_only_one_independent_proof_never_pushes(review_group):
    api, authored, behavior, tick = review_group
    behavior.missing_proof = True
    tick()
    assert [names for names, _ in authored] == [("alpha", "beta")]
    assert not api.updates and not api.replies
    tick()
    tick()
    assert authored[1:] == [(("alpha",), ()), (("beta",), ())]
    assert len(api.updates) == 2


def test_edit_after_group_push_keeps_the_other_members_verified_reply(review_group):
    api, _, _, tick = review_group
    api.after_push = lambda: api.findings.__setitem__(
        0, replace(api.findings[0], key="comment:71:edited", body="Reconsider the alpha default.")
    )
    tick()
    assert len(api.updates) == 1
    assert [reply["in_reply_to_id"] for reply in api.replies] == [72]
    assert "Independent proof for test_beta." in api.replies[0]["body"]


@pytest.mark.parametrize("beta_request", [
    "Explain why beta defaults to false.",
    "Set beta to true. Explain why the default should change.",
])
def test_explanation_member_is_not_admitted_to_a_configured_group(review_group, beta_request):
    api, authored, _, tick = review_group
    api.findings[1] = replace(api.findings[1], body=beta_request)
    tick()
    assert authored == [(("alpha",), ())]
    assert [reply["in_reply_to_id"] for reply in api.replies] == [71]


def test_mixed_finding_token_limit_keeps_the_draft_and_releases_its_sibling(review_group):
    api, authored, behavior, tick = review_group
    api.findings[0] = replace(api.findings[0], body="Set alpha to true. Explain why the default should change.")
    behavior.config["max_review_tokens"] = 10
    behavior.meter_alpha = True
    tick()
    assert authored == [(("alpha",), ())]
    assert not api.updates and not api.replies
    tick()
    assert authored[-1] == (("beta",), ())
    assert [reply["in_reply_to_id"] for reply in api.replies] == [72]

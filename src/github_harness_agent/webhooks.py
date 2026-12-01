import hashlib
import hmac
import json
from collections.abc import Mapping

from fastapi import FastAPI, HTTPException, Request

from .ci import webhook_ci_failure
from .mentions import extract_mention, mention_users
from .store import Store


def _pull_to_wake(event, payload):
    if event == "issue_comment":
        parent = payload.get("issue")
        if not isinstance(parent, dict) or not isinstance(parent.get("pull_request"), dict):
            return None
    elif event in {"pull_request", "pull_request_review", "pull_request_review_comment"}:
        parent = payload.get("pull_request")
    else:
        return None
    number = parent.get("number") if isinstance(parent, dict) else None
    return number if type(number) is int and 0 < number <= 2**63 - 1 else None


def create_app(store: Store, secret: bytes, repositories, bot_login=None):
    if not secret:
        raise ValueError("A webhook secret is required")
    configs = repositories if isinstance(repositories, Mapping) else dict.fromkeys(repositories, {})
    allowlists = {repo: mention_users(cfg) for repo, cfg in configs.items()}
    app = FastAPI()

    @app.post("/webhook", status_code=202)
    async def webhook(request: Request):
        body = await request.body()
        expected = "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(
            expected, request.headers.get("x-hub-signature-256", "")
        ):
            raise HTTPException(401)
        event = request.headers.get("x-github-event")
        delivery = request.headers.get("x-github-delivery")
        if not delivery or not event:
            raise HTTPException(400)
        try:
            payload = json.loads(body)
            repo = payload.get("repository", {}).get("full_name")
        except (ValueError, AttributeError):
            raise HTTPException(400)
        if not isinstance(repo, str) or repo not in configs:
            return {"received": True}
        payload.pop("_agent_mention", None)
        installation_id = configs[repo].get("installation_id")
        installation = payload.get("installation")
        correct_installation = "installation" not in payload or installation_id is None or (
            isinstance(installation, dict) and type(installation.get("id")) is int
            and installation["id"] == installation_id
        )
        if correct_installation:
            mention = extract_mention(event, payload, bot_login, allowlists[repo])
            if mention:
                payload["_agent_mention"] = mention
        failure = webhook_ci_failure(event, payload)
        if failure:
            store.receive(
                delivery, event, {"repository": {"full_name": repo}}, ci_failure=failure
            )
        elif (
            "_agent_mention" in payload
            or event in {"issues", "pull_request", "pull_request_review", "pull_request_review_comment"}
            or event == "issue_comment" and (
                _pull_to_wake(event, payload) is not None
                or payload.get("action") == "created"
                and store.has_waiting_question(repo, (payload.get("issue") or {}).get("number"))
            )
        ):
            store.receive(delivery, event, payload,
                          pull_wake=_pull_to_wake(event, payload) if correct_installation else None)
        return {"received": True}

    return app

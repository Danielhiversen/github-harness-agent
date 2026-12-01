"""Bind authorized clarification replies to the exact review revision that requested them."""

import re
from dataclasses import replace
from hashlib import sha256

from .reviews import Feedback


def question_reference(key):
    return "Answer to " + sha256(key.encode()).hexdigest()[:12]


def question_root(key, entry):
    return entry.get("source", {}).get("clarifies") or key


_SOURCE_LOCATION = re.compile(
    r"(?<![\w/.-])((?:[\w-][\w.-]*/)*[\w-][\w.-]*):([1-9]\d{0,7})(?!\d)"
)
_QUESTION_REFERENCE = re.compile(r"Answer to [a-f0-9]{12}", re.IGNORECASE)


def clarification_location(body):
    locations = {(path, int(line)) for path, line in _SOURCE_LOCATION.findall(body or "")}
    return next(iter(locations)) if len(locations) == 1 else None


def _reply_reference(body):
    prefix, separator, _ = body.partition(":")
    reference = prefix.strip().casefold()
    return reference if separator and _QUESTION_REFERENCE.fullmatch(reference) else None


def _answers_question(item, key, question, requested, body, *, require_reference):
    _, _, number = str(item.source_id or "").rpartition(":")
    if not number.isascii() or not number.isdecimal() or int(number) <= question["comment_id"]:
        return False
    authored, initiated = item.published_at, question.get("initiated_at", question.get("posted_at"))
    if authored is not None and initiated is not None and int(authored) < int(initiated):
        return False
    reference = _reply_reference(body)
    exact = reference == question_reference(key).casefold() and bool(body.partition(":")[2].strip())
    if requested.reply_to:
        return (
            item.reply_to == requested.reply_to and item.thread == requested.thread
            and (exact or (not require_reference and reference is None))
        )
    return (
        not item.reply_to
        and (item.source_key or item.key).startswith("conversation:")
        and exact
    )


def bind_answers(batch, questions):
    opened = {key: entry for key, entry in questions.items() if entry.get("comment_id")}
    if not opened:
        return batch
    sources = {item.key: item for item in batch.items}
    sources.update((item.key, item) for item in batch.handled if item.disposition == "context")
    active = {}
    retired = []
    retired_keys = {item.key for item in batch.handled}
    for key, entry in opened.items():
        root = question_root(key, entry)
        if root not in sources or key not in sources:
            if batch.retry_at is None:
                snapshots = [entry.get("source")]
                if root not in sources:
                    snapshots.append(entry.get("root_source"))
                for snapshot in filter(None, snapshots):
                    if snapshot["key"] not in retired_keys:
                        retired_keys.add(snapshot["key"])
                        retired.append(replace(Feedback(**snapshot), disposition="withdrawn",
                                               reason="clarification source is no longer eligible"))
            continue
        active[key] = (root, sources[root], sources[key], entry)
    waiting = set(active) | {root for root, _, _, _ in active.values()}
    if batch.retry_at is not None:
        waiting.update(opened)
        waiting.update(question_root(key, entry) for key, entry in opened.items())
    source_parts = {}
    for item in batch.items:
        if item.source_key:
            source_parts.setdefault(item.source_key, []).append(item)
    items = []
    consumed = set()
    for item in batch.items:
        if item.key in waiting or item.key in consumed or item.key in retired_keys:
            continue
        shared_reference = _reply_reference(item.source_preamble or "")
        if shared_reference and _reply_reference(item.body) in {None, shared_reference}:
            parts = [
                part for part in source_parts.get(item.source_key, [item])
                if _reply_reference(part.body) in {None, shared_reference}
            ]
            body = "\n".join([item.source_preamble, *(part.body for part in parts)])
        else:
            parts, body = [item], item.body
        split_response = bool(item.source_key and item.source_key != item.key)
        candidates = []
        if item.owner == "review" and not item.author_is_app and not item.author.casefold().endswith("[bot]"):
            for key, (root, original, requested, question) in active.items():
                if _answers_question(item, key, question, requested, body, require_reference=split_response):
                    candidates.append((key, root, original, question))
        if len(candidates) == 1:
            key, root, original, question = candidates[0]
            previous = question.get("source", {}) if key != root else {}
            anchor = Feedback(**previous) if previous else original
            related = tuple(part.key for part in parts if part.key != item.key)
            consumed.update(related)
            item = replace(
                item, clarifies=root, clarification_key=key, clarification=body, body=original.body,
                path=anchor.path, line=anchor.line, original_line=anchor.original_line,
                outdated=anchor.outdated, diff_side=anchor.diff_side, diff_hunk=anchor.diff_hunk,
                test_update_head=original.test_update_head,
                authority_path=original.path, author_is_app=original.author_is_app,
                related_keys=related,
                review_context="\n\n".join(filter(None, (anchor.review_context,
                    "Clarification on the selected request: " + question["question"],
                    "Maintainer's answer: " + body))),
            )
        items.append(item)
    return replace(batch, items=tuple(items), handled=(*batch.handled, *retired))

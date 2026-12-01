"""Operator-declared findings with one common cause and independently runnable checks."""

from pathlib import PurePosixPath
from xml.etree import ElementTree

from .answers import requests_answer, requests_change_and_answer
from .test_updates import focused_pytest, regression_proof, requests_test_only_module


def configured_groups(config, trusted_checks):
    if not isinstance(config, dict):
        raise ValueError("review_groups for a pull must map group names to review revisions")
    groups = {}
    registered = set()
    for name, members in config.items():
        if not isinstance(members, dict) or not 2 <= len(members) <= 3:
            raise ValueError("A review group needs two or three exact review revisions")
        selected = {}
        for key, argv in members.items():
            if not (isinstance(key, str) and key and isinstance(argv, list) and argv
                    and all(isinstance(arg, str) and arg for arg in argv) and argv in trusted_checks):
                raise ValueError("Each group member needs a configured pull check")
            command = tuple(argv)
            selector = command[-1]
            path, separator, node = selector.partition("::")
            if not (separator and node and PurePosixPath(path).is_absolute()
                    and focused_pytest((command,), (selector,))):
                raise ValueError("A group check must select one named pytest test in the verification image")
            if key in registered or selector in selected.values():
                raise ValueError("Review groups require distinct revisions and distinct test selectors")
            selected[key] = selector
            registered.add(key)
        groups[name] = selected
    return groups


def _ordinary_inline(item):
    if not ((item.get("path") or "").endswith(".py") and item.get("reply_to") and item.get("line")):
        return False
    if item.get("outdated") or item.get("clarifies") or item.get("test_update_head"):
        return False
    body = item["body"]
    return (
        item.get("owner", "review") == "review"
        and "verify regression against:" not in body.lower()
        and not requests_test_only_module(body)
        and not requests_answer(body)
        and not requests_change_and_answer(body)
    )


def select_group(mapped, groups, disabled):
    """Use the first pending finding's group only when every member is eligible."""
    if len(mapped) < 2:
        return None
    by_key = {item["key"]: item for item in mapped}
    for name, selectors in groups.items():
        if name in disabled or mapped[0]["key"] not in selectors or not selectors.keys() <= by_key.keys():
            continue
        items = [by_key[key] for key in selectors]
        compatible = len({(item.get("path"), bool(item.get("author_is_app"))) for item in items}) == 1
        separate_threads = len({item.get("thread") for item in items}) == len(items)
        if not (compatible and separate_threads and all(_ordinary_inline(item) for item in items)):
            continue
        return name, [item for item in mapped if item["key"] in selectors]
    return None


def group_proof(red, green):
    """A check with zero, multiple, skipped or unrelated test cases proves no member."""
    try:
        reports = [ElementTree.fromstring(xml).findall(".//testcase") for xml in (red, green)]
    except ElementTree.ParseError:
        return None
    if any(len(cases) != 1 for cases in reports):
        return None
    case = reports[0][0]
    identity = (case.get("classname"), case.get("name"))
    evidence = regression_proof(green, red)
    return (identity, evidence) if evidence else None

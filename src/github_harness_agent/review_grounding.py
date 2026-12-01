"""Tie reviewed requests to the behavioral changes in a verified Git patch."""

import ast
import re
import subprocess
import tokenize
from collections import defaultdict
from io import StringIO
from pathlib import PurePosixPath

from .rebase import git
from .test_updates import requests_regression_production, requests_test_only_module


_CHANGE_RANGE = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)", re.MULTILINE)
_TEST_WITNESS = re.compile(r"^Observed baseline failure: ([A-Za-z_][A-Za-z0-9_.-]*) \(assertion failure\)\. Passing candidate: the same test passed\.$", re.MULTILINE)
_DOCUMENTATION = re.compile(
    r"^\s*(?:please\s+)?(?:document|(?:add|clarify|correct|edit|fix|improve|remove|reword|update|write)\s+"
    r"(?:(?:the|a|an|inline|outdated|misleading)\s+){0,3}"
    r"(?:documentation|docs?|readme|docstrings?|comments?|typos?))\b", re.IGNORECASE,
)
_LOG_REQUEST = re.compile(r"\b(?:logging|logger|log (?:messages?|levels?|errors?|warnings?)|emit (?:a )?(?:warning|diagnostics?))\b", re.IGNORECASE)
_LOG_METHODS = {"debug", "info", "warn", "warning", "error", "exception", "critical", "log", "trace"}
_TERMS = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_EXPLICIT = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")
_LITERAL_TARGET = re.compile(r"\b(?:as|to|return|use) `(None|True|False|-?\d+)`", re.ASCII)
_TEXT_TARGET = re.compile(r"\b(?:contain|include|say)\s+(['\"`])([^\r\n]{1,180}?)\1", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:do not|don't|never|avoid|must not)\b", re.IGNORECASE)
_CODE_FOLLOWUP = re.compile(r"(?:[.!?]\s+|\band\s+)(?:please\s+)?(?:fix|change|preserve|keep|ensure|return|handle|reject)\b", re.IGNORECASE)
_COMMON = frozenset("also and this that should please make some other must return when with from keep add fix change code function use please handle value need update before after current".split())
_C_STYLE = frozenset(".c .cc .cpp .cs .go .h .hpp .java .js .jsx .kt .rs .swift .ts .tsx".split())
_STRINGS_OR_COMMENTS = re.compile(r'''(?P<literal>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(?P<comment>//.*|/\*.*?\*/)''')


def review_source(path, commit, name):
    if "\0" in name:
        return None
    object_name = f"{commit}:{name}"
    try:
        if int(git(path, "cat-file", "-s", object_name)) > 1_048_576:
            return None
        blob = git(path, "cat-file", "blob", object_name)
        return None if b"\0" in blob else blob.decode()
    except (subprocess.CalledProcessError, UnicodeDecodeError):
        return None


def changed_review_paths(path, parent, commit):
    raw = git(path, "diff", "--name-only", "--no-renames", "-z", parent, commit, "--")
    return tuple(name.decode("utf-8", errors="surrogateescape") for name in raw.split(b"\0") if name)


def named_regression_witness(checks):
    for check in checks:
        if (check.command and check.command[0] in {"verify-regression", "verify-regression-counterexample"}
                and check.returncode == 0 and (match := _TEST_WITNESS.search(check.output))):
            return match[1].rsplit(".", 1)[-1]
    return None


def _logging_call(node):
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    call = node.value.func
    if not isinstance(call, ast.Attribute) or call.attr not in _LOG_METHODS:
        return False
    receiver = call.value
    name = receiver.id if isinstance(receiver, ast.Name) else receiver.attr if isinstance(receiver, ast.Attribute) else ""
    return name.casefold().strip("_") in {"log", "logger", "logging", "structlog"}


def _python_rows(source, *, logging_requested):
    """Keep semantic source tokens by line, excluding comments, docs and incidental logs."""
    tree = ast.parse(source)
    docs, ignored = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node, clean=False) is not None:
                text = node.body.pop(0)
                docs.update(range(text.lineno, text.end_lineno + 1))
        if not logging_requested and _logging_call(node):
            ignored.update(range(node.lineno, node.end_lineno + 1))
    rows = defaultdict(list)
    doc_rows = {number: line.strip() for number, line in enumerate(source.splitlines(), 1) if number in docs}
    for token in tokenize.generate_tokens(StringIO(source).readline):
        row = token.start[0]
        if token.type == tokenize.COMMENT:
            doc_rows[row] = token.string
        if row not in docs and row not in ignored:
            if token.type in {tokenize.NAME, tokenize.STRING, tokenize.NUMBER, tokenize.OP, tokenize.ERRORTOKEN}:
                rows[row].append(token.string)
            elif token.type in {tokenize.INDENT, tokenize.DEDENT}:
                rows[row].append(tokenize.tok_name[token.type])
    return ast.dump(tree), rows, doc_rows


def _is_test_path(name):
    path = PurePosixPath(name)
    return (bool({"test", "tests", "__tests__"}.intersection(path.parts[:-1]))
            or path.stem.startswith("test_") or path.stem.endswith(("_test", ".test", ".spec")))


def _is_doc_path(name):
    path = PurePosixPath(name)
    return (path.suffix.casefold() in {".md", ".rst", ".adoc"}
            or path.stem.casefold() in {"readme", "changelog"} or "docs" in path.parts[:-1])


def _terms(text):
    words = {word.casefold() for identifier in _TERMS.findall(text)
             for word in (identifier, *identifier.split("_"))}
    return {word.removesuffix("s") if len(word) > 4 else word for word in words - _COMMON if len(word) >= 4}


def _related_hunk(body, name, changed_source):
    words = {word.casefold() for word in _TERMS.findall(changed_source)}
    if any(symbol.rsplit(".", 1)[-1].casefold() in words for symbol in _EXPLICIT.findall(body)):
        return True
    requested = _terms(body) - _terms(name)
    return len(requested & _terms(changed_source)) >= 2


def _hunk_rows(diff, match, stop):
    body = diff[match.end():stop].decode("utf-8", errors="replace").splitlines()[1:]
    return tuple(line[1:] for line in body if line.startswith("-")), tuple(line[1:] for line in body if line.startswith("+"))


def _python_hunk(before, after, old, new, removed, added):
    old_rows, new_rows = range(old, old + len(removed)), range(new, new + len(added))
    old_tokens = tuple(token for row in old_rows for token in before[1].get(row, ()))
    new_tokens = tuple(token for row in new_rows for token in after[1].get(row, ()))
    old_docs = tuple(before[2][row] for row in old_rows if row in before[2])
    new_docs = tuple(after[2][row] for row in new_rows if row in after[2])
    return before[0] != after[0] and old_tokens != new_tokens, old_tokens, new_tokens, old_docs != new_docs


def _generic_hunk(name, removed, added):
    c_style = PurePosixPath(name).suffix in _C_STYLE

    def lines(values):
        code, docs, source = [], [], []
        for line in values:
            if line.lstrip().startswith(("#", "//", "/*", "*")):
                docs.append(line.strip())
                continue
            before, fragments, normalized = 0, [], []
            if c_style:
                for match in _STRINGS_OR_COMMENTS.finditer(line):
                    text = line[before:match.start()]
                    fragments.append(text)
                    normalized.append("".join(text.split()))
                    if match["literal"] is not None:
                        fragments.append(match["literal"])
                        normalized.append(match["literal"])
                    else:
                        docs.append(match["comment"])
                    before = match.end()
            fragments.append(line[before:])
            normalized.append("".join(line[before:].split()))
            if text := " ".join(fragments).strip():
                code.append("".join(normalized))
                source.append(text)
        return code, docs, source

    before, old_docs, old_source = lines(removed)
    after, new_docs, new_source = lines(added)
    return before != after, "\n".join((*old_source, *new_source)), old_docs != new_docs


def _description(name, line, removed, added):
    if len(removed) == len(added) == 1:
        previous, replacement = removed[0].strip(), added[0].strip()
        if all(0 < len(row.encode()) <= 120 and "`" not in row for row in (previous, replacement)):
            return f"Replaced `{previous}` with `{replacement}` in `{name}` at line {line}."
    return f"The verified change edits `{name}` at line {line}."


def _names_file(body, name):
    stem = PurePosixPath(name).stem
    return re.search(rf"(?<![\w/])(?:{re.escape(name)}|{re.escape(stem)})(?![\w/])", body, re.IGNORECASE)


def _requested_file_value(body, name):
    """Recognize a direct request to set a named text file to one scalar value."""
    match = re.fullmatch(
        rf"(?:please\s+)?(?:set|change)\s+(?:the\s+)?`?{re.escape(name)}`?\s+to\s+"
        r"""(?P<quote>[`'"]?)(?P<value>[\w.-]+?)(?P=quote)(?:\s+instead)?[.!]?"""
        r"(?:\s+(?:explain|describe)\s+[^.!?]+[.!?]?)?",
        body.strip(), re.IGNORECASE,
    )
    return match["value"] if match else None


def ground_review_change(path, parent, commit, item, *, verified_new_tests=False, regression_test=None, independent_proof=False):
    """Return source evidence only when the verified patch bears on this request."""
    changed = changed_review_paths(path, parent, commit)
    mixed_regression = requests_regression_production(item.body)
    test_only = not mixed_regression and requests_test_only_module(item.body)
    documentation = bool(not mixed_regression and _DOCUMENTATION.match(item.body) and not _CODE_FOLLOWUP.search(item.body))
    logging_requested = bool(_LOG_REQUEST.search(item.body))
    target = None if _NEGATED.search(item.body) else _LITERAL_TARGET.search(item.body)
    text_target = None if _NEGATED.search(item.body) else _TEXT_TARGET.search(item.body)
    for name in sorted(changed, key=lambda name: name != item.path):
        test_path = _is_test_path(name)
        doc_path = _is_doc_path(name)
        plain_text = doc_path or PurePosixPath(name).suffix.casefold() in {"", ".txt", ".csv", ".tsv"}
        named_test = verified_new_tests and bool(regression_test) and test_only and test_path
        if mixed_regression and (test_path or doc_path):
            continue
        if (test_only and not named_test) or (test_path and not named_test and name != item.path):
            continue
        named_file = name == item.path or (not item.path and _names_file(item.body, name))
        proven_production = independent_proof and not test_path and not doc_path
        if not (named_test or named_file or proven_production):
            continue
        requested_value = _requested_file_value(item.body, name) if plain_text and not doc_path else None
        scalar_matches = (
            requested_value is not None
            and (review_source(path, commit, name) or "").splitlines() == [requested_value]
        )
        diff = git(path, "--literal-pathspecs", "diff", "--unified=0", "--no-renames",
                   "--no-ext-diff", parent, commit, "--", name)
        python = None
        if name.endswith((".py", ".pyi")):
            try:
                before, after = review_source(path, parent, name), review_source(path, commit, name)
                if before is None and b"\nnew file mode " in diff:
                    before = ""
                if after is None and b"\ndeleted file mode " in diff:
                    after = ""
                if before is not None and after is not None:
                    python = tuple(_python_rows(source, logging_requested=logging_requested) for source in (before, after))
            except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
                pass
        ranges = list(_CHANGE_RANGE.finditer(diff))
        ordered = list(enumerate(ranges))
        if item.line is not None and item.path == name:
            def contains_anchor(index_and_match):
                match = index_and_match[1]
                first = int(match[1])
                return first <= item.line < first + int(match[2] or b"1")

            ordered.sort(key=contains_anchor, reverse=True)
        for index, match in ordered:
            old, size, new = match.groups()
            old, count, new = int(old), int(size or b"1"), max(1, int(new))
            stop = ranges[index + 1].start() if index + 1 < len(ranges) else len(diff)
            removed, added = _hunk_rows(diff, match, stop)
            direct = name == item.path and item.line is not None and old <= item.line < old + count
            if python:
                behavioral, old_tokens, new_tokens, docs = _python_hunk(*python, old, new, removed, added)
                content = " ".join((*old_tokens, *new_tokens))
                if direct and not documentation:
                    anchor_tokens = python[0][1].get(item.line, ())
                    direct = bool(anchor_tokens) and all(
                        anchor_tokens != python[1][1].get(row, ()) for row in range(new, new + len(added))
                    )
                if target and not (independent_proof or named_test):
                    expected = target[1]
                    if expected.startswith("-"):
                        behavioral &= ("-", expected[1:]) in zip(new_tokens, new_tokens[1:])
                    else:
                        behavioral &= expected in new_tokens
            elif name.endswith((".py", ".pyi")):
                behavioral, content, docs = False, "", False
            else:
                behavioral, content, docs = _generic_hunk(name, removed, added)
            if doc_path:
                behavioral = False
            exact_text = bool(text_target and any(text_target[2] in line for line in added))
            docs_requested = documentation or bool(doc_path and text_target and not mixed_regression and not _CODE_FOLLOWUP.search(item.body))
            docs_changed = docs_requested and (docs or doc_path) and tuple(map(str.strip, removed)) != tuple(map(str.strip, added))
            if docs_requested and text_target:
                docs_changed &= exact_text
            if docs_changed:
                content = "\n".join((*removed, *added))
            proof = named_test and behavioral and re.search(rf"\bdef\s+{re.escape(regression_test)}\s*\(", "\n".join(added))
            if test_only:
                grounded = bool(proof)
            else:
                relevant_change = docs_changed if docs_requested else behavioral
                if requested_value is not None:
                    relevant_change &= scalar_matches
                if text_target and plain_text:
                    relevant_change &= exact_text
                grounded = relevant_change and (
                    direct or independent_proof or scalar_matches or (exact_text and not python)
                    or _related_hunk(item.body, name, content)
                )
            if grounded:
                if direct and len(removed) == len(added):
                    offset = item.line - old
                    new += offset
                    removed, added = (removed[offset],), (added[offset],)
                behavior = _description(name, new, removed, added)
                if proof:
                    behavior += f" `{regression_test}` failed by assertion on the verified comparison revision and passed on the candidate."
                return {"behavior": behavior, "paths": list(changed)}
    return None

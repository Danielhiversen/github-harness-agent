"""Resolve issue references to small source windows at the task's pinned commit."""

import re
from functools import cache
from pathlib import PurePosixPath

from .rebase import git
from .task_context import excerpt


_REFERENCE = re.compile(
    r"(?<![\w./:\\-])(?:/work/|/github/workspace/|\./|"
    r"(?:/(?:home|Users)/runner/work|/__w)/(?P<repo>[\w.-]+)/(?P=repo)/)?"
    r"(?P<path>(?:\.github/)?(?:[\w-][\w.-]*/)*(?:Dockerfile|Makefile|[\w-][\w.-]*\."
    r"(?:py|pyi|js|jsx|mjs|ts|tsx|go|rs|rb|java|kt|cs|cpp|cc|c|hpp|h|swift|sh|sql|md|"
    r"toml|json|yaml|yml|xml|html|css|scss|txt)))"
    r"(?![\w/-]|\.\w)"
    r"(?:(?::|#L|[\"'],\s*line\s+)(?P<line>\d+))?",
    re.ASCII,
)
_TEST_DECLARATION = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+test_\w+|func\s+Test\w+|(?:it|test|describe)\s*\()"
)


def _nearby_tests(path):
    source = PurePosixPath(path)
    if source.name.startswith("test_") or source.stem.endswith(("_test", ".test", ".spec")):
        return ()
    if source.suffix == ".py":
        filenames = [f"test_{source.name}", f"{source.stem}_test.py"]
    elif source.suffix in {".js", ".jsx", ".ts", ".tsx"}:
        filenames = [f"{source.stem}.test{source.suffix}", f"{source.stem}.spec{source.suffix}"]
    elif source.suffix == ".go":
        filenames = [f"{source.stem}_test.go"]
    else:
        return ()
    package = source.relative_to("src") if source.parts[0] == "src" else source
    test_root = PurePosixPath("tests")
    folders = (
        source.parent, source.parent / "tests", test_root / package.parent,
        test_root, PurePosixPath("."),
    )
    return tuple(dict.fromkeys(str(folder / name) for folder in folders for name in filenames))


def issue_source_context(checkout, sha, issue_text):
    """Return a prompt preview and pageable excerpts. Only probe exact Git paths."""
    anchors = {}
    for match in _REFERENCE.finditer(issue_text[:65536]):
        path, line = match.group("path", "line")
        if len(path) <= 200 and (line is None or len(line) <= 7):
            anchors[path, int(line) if line is not None else None] = None
        if len(anchors) == 12:
            break
    if not anchors or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha):
        return None
    tests = {path: _nearby_tests(path) for path, _ in anchors}
    paths = set(tests)
    for names in tests.values():
        paths.update(names)
    entries = git(checkout, "--literal-pathspecs", "ls-tree", "-zl", sha, "--", *sorted(paths))
    blobs = {}
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, _, oid, size = metadata.split()
        if mode in {b"100644", b"100755"} and int(size) <= 256 * 1024:
            blobs[name.decode()] = oid.decode()

    @cache
    def lines(path):
        blob = git(checkout, "cat-file", "blob", blobs[path])
        if b"\0" not in blob:
            try:
                return blob.decode().splitlines()
            except UnicodeDecodeError:
                pass
        return []

    selected = []
    for path, line in sorted(anchors, key=lambda anchor: anchor[1] is None):
        if line is None:
            if any(selected_path == path for selected_path, _ in selected):
                continue
            line = 1
        if path in blobs and 1 <= line <= len(lines(path)):
            selected.append((path, line))
        if len(selected) == 3:
            break
    if not selected:
        return None
    selected_paths = {path for path, _ in selected}
    related_candidates = (
        name
        for path, _ in selected
        for name in tests[path]
        if name not in selected_paths and name in blobs and lines(name)
    )
    related = next(related_candidates, None)
    if related:
        declarations = (n for n, row in enumerate(lines(related), 1) if _TEST_DECLARATION.match(row))
        line = next(declarations, 1)
        selected.append((related, line))

    previews = []
    sections = []
    for path, line in selected:
        rows = lines(path)
        heading = f"{path}:{line}"
        preview = "\n".join(
            f"{n}: {excerpt(rows[n - 1], 220 if n == line else 100)}"
            for n in range(max(1, line - 1), min(len(rows), line + 2) + 1)
        )
        previews.append(f"{heading}\n{preview}")
        first, last = max(1, line - 8), min(len(rows), line + 8)
        window = "\n".join(f"{n}: {excerpt(rows[n - 1], 180)}" for n in range(first, last + 1))
        sections.append(f"{heading}\n{window}")
    return "\n\n".join(previews), "\n\n".join(sections)

"""Select bug regression proof and describe only evidence actually collected."""

import re
from urllib.parse import quote


FIRST_PR_REGRESSION_INSTRUCTIONS = (
    "\n\nAdd a new runnable regression test using the repository's configured test framework. "
    "Reproduce the reported bug through the same public API on both revisions. "
    "The same named test must fail by assertion on the pinned baseline and pass with the fix."
)


def has_bug_label(labels, bug_label="bug"):
    if not isinstance(bug_label, str) or not bug_label.strip():
        raise ValueError("bug_label must be a nonempty label name")
    names = (label.get("name") if isinstance(label, dict) else label for label in labels)
    return any(isinstance(name, str) and name.casefold() == bug_label.casefold() for name in names)


def reproducible_bug(title: str, body: str) -> bool:
    if re.search(r"(?im)^#{1,6}[ \t]+issue type[ \t]*:?[ \t]*\n\s*bug(?: report)?[ \t]*$", body):
        return True
    if re.search(r"\b(?:docs?|documentation|readme|typos?)\b", title, re.I) or re.match(
        r"\s*document\b", title, re.I
    ):
        return False
    sections = {}
    for match in re.finditer(
        r"(?im)^\s*#{0,6}\s*(expected(?: behavior)?|actual(?: behavior)?|steps to reproduce)\s*:?\s*\n([^#]+?)(?=\n\s*#|\Z)",
        body,
    ):
        sections[match.group(1).lower().split()[0]] = match.group(2).strip()
    if all(sections.get(name) for name in ("expected", "actual", "steps")):
        return sections["expected"] != sections["actual"]
    text = f"{title}\n{body}"
    # A count mismatch often describes the entire bug without using a word like "fails".
    numbers = "zero one two three four five six seven eight nine ten".split()
    count = r"\b(" + "|".join(numbers) + r"|\d+)\s+([\w-]+)"
    expected = re.search(r"\bexpected\s*:?\s*(?:(?:only|exactly)\s+)?" + count, body, re.I)
    if expected:
        def quantity(amount):
            return str(numbers.index(amount)) if amount in numbers else amount.lstrip("0") or "0"

        wanted, noun = expected.groups()
        if any(
            word.removesuffix("s") == noun.lower().removesuffix("s")
            and quantity(amount) != quantity(wanted.lower())
            for amount, word in re.findall(count, text.lower())
        ):
            return True
    # Template headings alone are not evidence; require a concrete symptom.
    symptom = re.search(
        r"\b(?:crash(?:es|ed|ing)?|fails?|failed|broken|incorrect|wrong|unexpected|regression|"
        r"raises?\s+\w*(?:Error|Exception)|returns?\s+(?:None|null|empty))\b",
        text,
        re.I,
    )
    bug = re.search(r"\b(?:bug|fix|crash(?:es)?|regression|broken)\b", title, re.I)
    reproduction = re.search(
        r"\b(?:when|after|calling|clicking|running|reproduce|expected|actual|instead|assert)\b|```|Traceback",
        body,
        re.I,
    )
    return bool(symptom and (bug or reproduction))


def verified_line_summary(patch: bytes, repo: str, sha: str) -> str:
    """Describe observed additions and replacements without inferring their effects."""
    name = None
    number = 0
    old = None
    changes = []
    for raw in patch.splitlines():
        line = raw.decode("utf-8", "replace")
        if line.startswith("diff --git "):
            name, number, old = None, 0, None
        elif not number and line.startswith("+++ b/"):
            name = line[6:]
        elif match := re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line):
            number, old = int(match[1]), None
        elif name and number:
            if line.startswith("-"):
                old = line[1:].strip()
            elif line.startswith("+"):
                new = line[1:].strip()
                if new and not any(found[0] == name for found in changes):
                    changes.append((name, number, old, new))
                number += 1
            elif line.startswith(" "):
                number += 1
                old = None
        if len(changes) >= 3:
            break

    def literal(text):
        return "`" + text[:110].replace("`", "′") + "`"

    parts = []
    for name, number, old, new in changes:
        label = f"{name.replace('[', '').replace(']', '')}, line {number}"
        link = f"[{label}](https://github.com/{repo}/blob/{sha}/{quote(name, safe='/')}#L{number})"
        change = f"Removed {literal(old)} and added {literal(new)}" if old else f"Added {literal(new)}"
        parts.append(f"- {change} in {link}.")
    return "\n".join(parts)


def pull_summary(title: str, patch: bytes, checks, *, verified_lines="", explanation="") -> str:
    """Keep legacy prepared jobs useful without inventing red/green evidence."""
    checks = [c for c in checks if isinstance(c, dict)]
    paths = []
    for match in re.finditer(rb"^\+\+\+ b/(.+)$", patch, re.M):
        path = match.group(1).decode("utf-8", "replace")
        if path not in paths:
            paths.append(path)
    lines = ["## Change", "", title.strip()]
    if paths:
        lines.extend(["", "Changed files:"])
    lines.extend(f"- Updated `{path}`." for path in paths[:20])
    proofs = [
        c
        for c in checks
        if c.get("command", [None])[0] == "verify-regression"
        and c.get("returncode") == 0
    ]
    if proofs:
        proof = proofs[-1]
        lines.extend(
            [
                "",
                "Regression proof:",
                f"Baseline: `{proof['command'][1]}`.",
                proof.get("output", "")[:600],
            ]
        )
    return append_verified_sections("\n".join(lines), verified_lines, explanation)


def append_verified_sections(summary, verified_lines, explanation):
    parts = [summary]
    if verified_lines:
        parts.extend(("### Verified changes", verified_lines))
    if explanation:
        parts.extend(("### Explanation", explanation))
    return "\n\n".join(parts)

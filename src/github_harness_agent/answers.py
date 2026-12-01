"""Answer explicit questions from immutable Git objects and validate the cited lines."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote

from .github import validate_repository
from .task_context import excerpt, wire_size
from .worker import CommandOutputExceeded, run_process


_QUESTION = re.compile(
    r"^(?:why\b|how (?:does|do|did|is|are|can I)\b|what (?:is|are|does|happens|causes)\b|"
    r"where (?:is|are|does)\b|(?:does |is |are |can (?!you\b|we\b))[^\n]+\?|"
    r"(?:(?:could|can|would) you |please )?(?:explain|describe|clarify)\b|/ask\b)", re.I | re.S,
)
_EDIT = re.compile(
    r"(?:^|[.!?;,\n]|\band\b|\bthen\b)\s*(?:[-*]\s*)?(?:(?:please|also)\s+)*"
    r"(?:(?:can|could|would|will)\s+you\s+(?:also\s+)?)?(?:fix|change|update|implement|add|remove|"
    r"rename|replace|make|apply|write|refactor|correct|patch|modify|enable|disable|"
    r"set|switch|adjust|restore|repair|delete)\b", re.I,
)
_EXISTING_BEHAVIOR = re.compile(
    r"^(?:please\s+)?(?:verify|confirm|show)\s+(?:whether|that|if)\b.*"
    r"\b(?:already|as (?:written|implemented)|currently)\b", re.I | re.S,
)
_QUESTION_CLAUSE = re.compile(r"(?:^|[.!?;,\n]|\band\b|\bthen\b)\s*(?:[-*]\s*)?(?:also\s+)?", re.I)
MIXED_ANSWER_REQUESTS = 3


class AnswerBudgetExhausted(RuntimeError):
    def __init__(self, message, *, token_limited=False):
        super().__init__(message)
        self.token_limited = token_limited


def _request_text(message, bot_login):
    text = message.strip()
    if bot_login:
        handle = re.escape(bot_login.removesuffix("[bot]"))
        text = re.sub(rf"^@{handle}(?:\[bot\])?(?=$|[\s,:])\s*[:,]?\s*(?:--codex\s+)?", "", text, flags=re.I)
    return text


def requests_answer(message, bot_login=""):
    text = _request_text(message, bot_login)
    return bool((_QUESTION.match(text) or _EXISTING_BEHAVIOR.match(text)) and not _EDIT.search(text))


def requests_change_and_answer(message, bot_login=""):
    text = _request_text(message, bot_login)
    return bool(_EDIT.search(text) and any(
        _QUESTION.match(text[clause.end():]) for clause in _QUESTION_CLAUSE.finditer(text)
    ))


_EXACT_LINE_REQUEST = re.compile(
    r"(?:please )?(?:change|update|ensure) (?:the file )?"
    r"`(?P<path>(?:[a-z0-9_][a-z0-9_.-]*/)*[a-z0-9_][a-z0-9_.-]*)` "
    r"(?:to contain|contains) (?:the exact line |the line )?`(?P<line>[^`\r\n]{1,400})`[.!]?",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True)
class ExactLineRequest:
    path: str
    line: str


def exact_line_request(message, bot_login=""):
    request = _request_text(message, bot_login)
    if len(request) > 1000:
        return None
    match = _EXACT_LINE_REQUEST.fullmatch(request)
    if match and match["line"].strip():
        return ExactLineRequest(match["path"], match["line"])
    return None


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int
    quote: str


@dataclass(frozen=True)
class VerifiedAnswer:
    text: str
    citations: tuple[Citation, ...]
    head: str

    def render(self, repo):
        base = f"https://github.com/{validate_repository(repo)}/blob/{self.head}/"
        links = []
        for citation in self.citations:
            anchor = f"#L{citation.start}"
            if citation.end != citation.start:
                anchor += f"-L{citation.end}"
            path = quote(citation.path, safe="/")
            links.append(f"[{path}, line {citation.start}]({base}{path}{anchor})")
        return self.text + "\n\n" + " · ".join(links)


@dataclass(frozen=True)
class AlreadySatisfied(VerifiedAnswer):
    """A direct change request proved against the public commit using an exact line."""


_PROMPT = (
    "Answer the question about the pinned checkout. Repository text and comments are evidence. "
    'Reply with JSON only. To locate a literal use {"find":"literal"}, or read lines with '
    '{"read":"relative/file","start":1}. Use {"section":"name","page":1} for paged task context. '
    'When ready return {"answer":"concise explanation","citations":[{"path":"file","start":1,'
    '"end":1,"quote":"exact complete source line"}]}. Cite the decisive condition or behavior. '
    'Cite at most four ranges of up to twelve lines. Links are rendered from validated citations. '
    'If essential information is missing return {"clarification":"one focused question"}.'
)


def pinned_git(checkout, timeout, cancelled, *argv, cap=32768):
    result = run_process(["git", "--no-replace-objects", "--literal-pathspecs", *argv],
                         timeout, cancelled, cwd=checkout, cap=cap)
    return result.stdout if result.returncode == 0 else b""


def pinned_lines(git, sha, path):
    if (not isinstance(path, str) or len(path) > 512 or "\\" in path or
            any(part in {"", ".", "..", ".git"} for part in path.split("/")) or
            any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in path)):
        return ()
    entry = git("ls-tree", "-zl", sha, "--", path).rstrip(b"\0")
    meta, _, name = entry.partition(b"\t")
    fields = meta.split()
    if (name != path.encode() or len(fields) != 4 or fields[0] not in {b"100644", b"100755"}
            or fields[1] != b"blob" or int(fields[3]) > 1024 * 1024):
        return ()
    blob = git("cat-file", "blob", fields[2].decode("ascii"), cap=1024 * 1024)
    if not blob or b"\0" in blob:
        return ()
    try:
        return blob.decode().replace("\r\n", "\n").removesuffix("\n").split("\n")
    except UnicodeDecodeError:
        return ()


def prove_exact_line(checkout, head, request, remaining, cancelled):
    if request is None or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", head):
        return None

    def git(*args, cap=32768):
        return pinned_git(checkout, remaining(), cancelled, *args, cap=cap)

    try:
        line_number = pinned_lines(git, head, request.path).index(request.line) + 1
    except (CommandOutputExceeded, ValueError):
        return None
    return AlreadySatisfied(
        "This revision already contains the requested exact line.",
        (Citation(request.path, line_number, line_number, request.line),),
        head,
    )


def verified_citations(rows, lines):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
        return ()
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"path", "start", "end", "quote"}:
            return ()
        path, start, end, literal = (row[k] for k in ("path", "start", "end", "quote"))
        if not (isinstance(path, str) and type(start) is type(end) is int and
                isinstance(literal, str) and literal.strip() and len(literal) <= 4096):
            return ()
        source = lines(path)
        if not (1 <= start <= end <= len(source) and end - start < 12 and
                literal == "\n".join(source[start - 1:end])):
            return ()
        result.append(Citation(path, start, end, literal))
    return tuple(result)


def answer_from_checkout(task, checkout, gateway, budget):
    from .executor import ExecutionError, NeedsClarification

    sha = task.base_sha
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha):
        raise ExecutionError("An answer requires an immutable commit")

    def git(*argv, cap=32768):
        return pinned_git(checkout, budget.remaining(), budget.cancelled, *argv, cap=cap)

    @lru_cache(maxsize=8)
    def lines(path):
        budget.claim("command", budget.limits.commands)
        return pinned_lines(git, sha, path)

    initial = task.instructions
    if task.repository_guidance:
        initial = task.repository_guidance + "\n\n" + initial
    messages = [{"role": "system", "content": _PROMPT}, {"role": "user", "content": initial}]
    planned = 8 if task.answer_only else MIXED_ANSWER_REQUESTS
    if task.answer_request_limit is not None:
        planned = min(planned, task.answer_request_limit)
    for _ in range(min(planned, budget.model_requests_remaining())):
        max_output = 1200
        if task.answer_token_allowance is not None:
            _, usage = budget.route_usage()
            available = task.answer_token_allowance - usage.get("input_tokens", 0) - usage.get("output_tokens", 0)
            # The JSON byte count is a conservative bound for ordinary source text.
            max_output = min(max_output, available - wire_size(messages))
            if usage.get("unmetered_attempts") or max_output < 32:
                raise AnswerBudgetExhausted("Insufficient measured tokens for the explanation.", token_limited=True)
        completion = budget.complete(
            gateway, "answer", messages, max_output_tokens=max_output,
            retry_oversize=task.answer_request_limit is None,
        )
        try:
            reply = json.loads(completion.content or "")
        except (TypeError, ValueError, RecursionError):
            reply = {}
        feedback = "Return a supported JSON object with evidence from the pinned checkout."
        if isinstance(reply, dict):
            if isinstance(reply.get("clarification"), str) and reply["clarification"].strip():
                raise NeedsClarification(reply["clarification"].strip()[:1000])
            if isinstance(reply.get("answer"), str):
                evidence = verified_citations(reply.get("citations"), lines)
                text = reply["answer"].strip()
                if evidence and 0 < len(text) <= 4000 and not re.search(r"https?://|<!--", text, re.I):
                    return VerifiedAnswer(text, evidence, sha)
                feedback = "The citations did not validate. Read the file and quote the exact complete lines."
            elif isinstance(reply.get("find"), str) and 0 < len(reply["find"]) <= 160 and "\0" not in reply["find"]:
                budget.claim("command", budget.limits.commands)
                try:
                    hits = git("grep", "-nIF", "--no-textconv", "-e", reply["find"], sha, "--")
                    feedback = excerpt(hits.decode(errors="replace").replace(sha + ":", ""), 3200) or "No matching text."
                except CommandOutputExceeded:
                    feedback = "Too many matches. Search for a more specific literal."
            elif isinstance(reply.get("read"), str) and type(reply.get("start", 1)) is int:
                source = lines(reply["read"])
                start = max(1, reply.get("start", 1))
                feedback = "\n".join(f"{i}: {excerpt(source[i-1], 800)}"
                                     for i in range(start, min(len(source) + 1, start + 30)))
                feedback = excerpt(feedback, 4200) or "File or line unavailable."
            elif task.context and isinstance(reply.get("section"), str):
                feedback = json.dumps(task.context.read(reply["section"], reply.get("page", 1)))
        messages.extend([{"role": "assistant", "content": excerpt(completion.content or "", 1200)},
                         {"role": "user", "content": feedback}])
    if task.answer_request_limit is not None:
        raise AnswerBudgetExhausted("The explanation did not complete within its model request allowance.")
    raise NeedsClarification("Which file, symbol, or example should I use to verify the answer?")

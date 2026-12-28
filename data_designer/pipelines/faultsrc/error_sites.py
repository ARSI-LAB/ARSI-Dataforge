"""Error sites, anchor references and the frozen evidence-grade mapping (§2.2).

Anchor kind -> grade is a frozen rule: source/doc anchors support
``source-anchored``; parser anchors only ``parser-anchored``; log anchors only
``report-derived``/``log-replay``; expert anchors never stand alone. A chain's
grade is the weakest anchor grade among its nodes.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import re
from typing import Optional, Sequence

ANCHOR_KINDS = (
    "source_anchor",
    "doc_anchor",
    "parser_anchor",
    "log_anchor",
    "replay_anchor",
    "calibration_anchor",
    "expert_anchor",
)

EVIDENCE_GRADES = (
    "calibrated",
    "log-replay",
    "source-anchored",
    "parser-anchored",
    "report-derived",
)

_GRADE_BY_KIND = {
    "source_anchor": "source-anchored",
    "doc_anchor": "source-anchored",
    "parser_anchor": "parser-anchored",
    "log_anchor": "report-derived",
    "replay_anchor": "log-replay",
    "calibration_anchor": "calibrated",
}

_GRADE_RANK = {
    "calibrated": 4,
    "log-replay": 3,
    "source-anchored": 2,
    "parser-anchored": 1,
    "report-derived": 0,
}


def _non_empty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


_CONTROL_STATEMENT = re.compile(
    r"^(?:"
    r"if|else\s+if|elif|for|while|switch|case|catch|with|"
    r"return|raise|throw|assert|goto|break|continue|yield|await|delete"
    r")\b"
)
_BRACED_CONTROL_STATEMENT = re.compile(
    r"^(?:\}\s*)?(?:else|if|for|while|switch|catch|with|try|finally|do)\b"
)
_DECLARATION_STATEMENT = re.compile(
    r"^(?:"
    r"(?:async\s+)?def|class|func|struct|enum|interface|"
    r"(?:static|inline|extern|constexpr|consteval|constinit|"
    r"public|private|protected|virtual|explicit)\s+"
    r")\b"
)
_ASSIGNMENT = re.compile(
    r"(?<![=!<>])(?:=|:=)(?!=)"
)
_CALL_OR_CONSTRUCT = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*"
    r"(?:(?:::|\.)[A-Za-z_~][A-Za-z0-9_]*)*"
    r"(?:<[^<>{};]+>)?|\)|\])\s*\("
)
_C_TYPE_WORDS = frozenset(
    {
        "auto",
        "bool",
        "char",
        "const",
        "double",
        "extern",
        "float",
        "inline",
        "int",
        "int32_t",
        "int64_t",
        "long",
        "short",
        "signed",
        "size_t",
        "ssize_t",
        "static",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "unsigned",
        "void",
        "volatile",
    }
)
_PROSE_ONLY = re.compile(r"^[A-Za-z][A-Za-z0-9 '_-]*(?:[.!?])?$")


def parse_python_guard(guard: str) -> ast.expr:
    """Parse one complete single-line Python ``if``/``elif`` header."""
    if not isinstance(guard, str):
        raise ValueError("expected_guard must be a string")
    text = guard.strip()
    if "\n" in text or "\r" in text:
        raise ValueError("expected_guard must be a single-line if/elif header")
    keyword = text.split(None, 1)[0] if text else ""
    if keyword not in {"if", "elif"} or not text.endswith(":"):
        raise ValueError("expected_guard must be a complete if/elif header")
    condition = text[len(keyword) :].strip()[:-1].strip()
    if not condition:
        raise ValueError("expected_guard condition must be non-empty")
    wrapper = (
        f"{text}\n    pass\n"
        if keyword == "if"
        else f"if False:\n    pass\n{text}\n    pass\n"
    )
    try:
        parsed = ast.parse(wrapper)
    except SyntaxError as error:
        raise ValueError(
            f"expected_guard is not valid Python: {guard!r}"
        ) from error
    body = (
        parsed.body[0]
        if keyword == "if"
        else parsed.body[0].orelse[0]
    )
    if not isinstance(body, ast.If):
        raise ValueError("expected_guard must be a complete if/elif header")
    return body.test


def is_python_guard_header(guard: str) -> bool:
    """Return whether text is exactly one complete Python guard header."""
    try:
        parse_python_guard(guard)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class StatementSpan:
    start_line: int
    end_line: int
    text: str

    def covers(self, line: int) -> bool:
        return self.start_line <= line <= self.end_line


def _code_plane(text: str) -> str:
    """Mask string literals and comments so punctuation inside prose is inert."""
    masked = list(text)

    def mask_range(start: int, end: int) -> None:
        for masked_index in range(start, min(end, len(masked))):
            if masked[masked_index] not in "\r\n":
                masked[masked_index] = " "

    def quoted_literal_end(start: int, delimiter: str) -> int | None:
        index = start + len(delimiter)
        while index < len(text):
            if text[index] == "\\":
                index += 2
                continue
            if text.startswith(delimiter, index):
                return index + len(delimiter)
            index += 1
        return None

    def raw_string_end(start: int) -> int | None:
        if start and (text[start - 1].isalnum() or text[start - 1] == "_"):
            return None
        prefix_length = 0
        for prefix in ("u8R\"", "uR\"", "UR\"", "LR\"", "R\""):
            if text.startswith(prefix, start):
                prefix_length = len(prefix)
                break
        if not prefix_length:
            return None
        delimiter_start = start + prefix_length
        opening_paren = text.find("(", delimiter_start, delimiter_start + 17)
        if opening_paren < 0:
            return None
        delimiter = text[delimiter_start:opening_paren]
        if any(char.isspace() or char in "\\)\"" for char in delimiter):
            return None
        terminator = ")" + delimiter + "\""
        closing = text.find(terminator, opening_paren + 1)
        if closing < 0:
            return len(text)
        return closing + len(terminator)

    index = 0
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if char == "/" and next_char == "/":
            comment_start = index
            line_end = text.find("\n", index)
            end = len(text) if line_end < 0 else line_end
            mask_range(comment_start, end)
            index = end
            continue
        if char == "/" and next_char == "*":
            closing = text.find("*/", index + 2)
            end = len(text) if closing < 0 else closing + 2
            mask_range(index, end)
            index = end
            continue
        if char == "#":
            line_start = text.rfind("\n", 0, index) + 1
            if not text[line_start:index].strip():
                line_end = text.find("\n", index)
                end = len(text) if line_end < 0 else line_end
                mask_range(index, end)
                index = end
                continue
        raw_end = raw_string_end(index)
        if raw_end is not None:
            mask_range(index, raw_end)
            masked[index] = "x"
            index = raw_end
            continue
        if char in {'"', "'"}:
            delimiter = char * 3 if text.startswith(char * 3, index) else char
            end = quoted_literal_end(index, delimiter)
            if end is None:
                end = len(text)
            mask_range(index, end)
            masked[index] = "x"
            index = end
            continue
        index += 1
    return "".join(masked)


def source_symbol_plane(text: str, *, suffix: str) -> str:
    """Return source text that is safe for identifier and symbol lookup.

    Comments and string literals are masked so a symbol mentioned only in
    prose cannot satisfy a source anchor. JSON members are themselves the
    referenced symbols, so JSON keeps its raw text.
    """
    if suffix.lower() == ".json":
        return text
    return _code_plane(text)


def _has_balanced_delimiters(text: str) -> bool:
    code = _code_plane(text)
    pairs = {")": "(", "]": "[", "}": "{"}
    opens: list[str] = []
    for char in code:
        if char in "([{":
            opens.append(char)
        elif char in pairs:
            if not opens or opens.pop() != pairs[char]:
                return False
    return not opens


def _has_complete_statement_delimiters(text: str) -> bool:
    if _has_balanced_delimiters(text):
        return True
    code = _code_plane(text).strip()
    control_code = code[1:].lstrip() if code.startswith("}") else code
    code = code.rstrip()
    control_code = control_code.rstrip()
    if not code.endswith("{"):
        return False
    header = control_code[:-1].rstrip()
    return bool(_BRACED_CONTROL_STATEMENT.match(header)) and _has_balanced_delimiters(
        header
    )


def is_python_control_block(text: str) -> bool:
    """Return whether text parses as one complete Python control block."""
    try:
        parsed = ast.parse(text)
    except SyntaxError:
        return False
    return (
        len(parsed.body) == 1
        and isinstance(
            parsed.body[0],
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.With,
                ast.AsyncWith,
                ast.Try,
                ast.Match,
            ),
        )
    )


def _python_control_span(
    source: str,
    line: int,
) -> Optional[StatementSpan]:
    try:
        parsed = ast.parse(source)
    except SyntaxError:
        return None
    control_types = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.Match,
    )
    candidates = [
        node
        for node in ast.walk(parsed)
        if isinstance(node, control_types) and node.lineno == line
    ]
    if not candidates:
        return None
    node = min(
        candidates,
        key=lambda candidate: (
            candidate.end_lineno or candidate.lineno,
            type(candidate).__name__,
        ),
    )
    lines = source.splitlines()
    end_line = node.end_lineno or node.lineno
    return StatementSpan(
        start_line=line,
        end_line=end_line,
        text="\n".join(lines[line - 1 : end_line]).strip(),
    )


def is_json_mapping_entry(text: str) -> bool:
    """Return whether text is one complete key/value entry in a JSON table.

    C/C++ error-code catalogs commonly embed JSON raw strings. The authored
    coordinate may identify the exact mapping entry that supplies the fault
    code even though the surrounding assignment spans the whole raw string.
    """
    try:
        _key, _value = _parse_json_member(text)
    except (TypeError, ValueError):
        return False
    return True


def _json_object_without_duplicates(
    pairs: Sequence[tuple[str, object]],
) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for key, value in pairs:
        if key in parsed:
            raise ValueError(f"duplicate JSON key {key!r}")
        parsed[key] = value
    return parsed


def _parse_json_member(text: str) -> tuple[str, object]:
    stripped = text.strip()
    if stripped.endswith(","):
        stripped = stripped[:-1].rstrip()
    if not stripped.startswith('"'):
        raise ValueError("JSON proof must be one complete object member")
    try:
        parsed = json.loads(
            "{" + stripped + "}",
            object_pairs_hook=_json_object_without_duplicates,
        )
    except ValueError as error:
        if "duplicate JSON key" in str(error):
            raise
        raise ValueError(
            "JSON proof must be one complete object member"
        ) from error
    if not isinstance(parsed, dict) or len(parsed) != 1:
        raise ValueError("JSON proof must be exactly one object member")
    return next(iter(parsed.items()))


def _json_value_key(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _line_contains_json_member(
    line: str,
    expected_key: str,
    expected_value: object,
) -> bool:
    decoder = json.JSONDecoder(
        object_pairs_hook=_json_object_without_duplicates
    )
    expected_value_key = _json_value_key(expected_value)
    first = len(line) - len(line.lstrip())
    index = first
    while index < len(line):
        if line[index] != '"' or (index > 0 and line[index - 1] == "\\"):
            index += 1
            continue
        preceding = line[:index].rstrip()
        if preceding and preceding[-1] not in "[{,":
            index += 1
            continue
        try:
            key, key_end = decoder.raw_decode(line, index)
        except (TypeError, ValueError):
            index += 1
            continue
        colon = key_end
        while colon < len(line) and line[colon].isspace():
            colon += 1
        if colon >= len(line) or line[colon] != ":":
            index += 1
            continue
        value_start = colon + 1
        while value_start < len(line) and line[value_start].isspace():
            value_start += 1
        try:
            value, _value_end = decoder.raw_decode(line, value_start)
        except (TypeError, ValueError):
            index += 1
            continue
        if key == expected_key and _json_value_key(value) == expected_value_key:
            return True
        index += 1
    return False


def _source_contains_json_member_starting_on_line(
    source: str,
    line: int,
    expected_key: str,
    expected_value: object,
) -> bool:
    lines = source.splitlines(keepends=True)
    if not 1 <= line <= len(lines):
        return False
    anchor_line = lines[line - 1]
    anchor_offset = sum(len(previous) for previous in lines[: line - 1])
    decoder = json.JSONDecoder(
        object_pairs_hook=_json_object_without_duplicates
    )
    expected_value_key = _json_value_key(expected_value)
    index = len(anchor_line) - len(anchor_line.lstrip())
    while index < len(anchor_line):
        if anchor_line[index] != '"' or (index > 0 and anchor_line[index - 1] == "\\"):
            index += 1
            continue
        preceding = anchor_line[:index].rstrip()
        if preceding and preceding[-1] not in "[{,":
            index += 1
            continue
        try:
            key, key_end = decoder.raw_decode(source, anchor_offset + index)
        except (TypeError, ValueError):
            index += 1
            continue
        colon = key_end
        while colon < len(source) and source[colon].isspace():
            colon += 1
        if colon >= len(source) or source[colon] != ":":
            index += 1
            continue
        value_start = colon + 1
        while value_start < len(source) and source[value_start].isspace():
            value_start += 1
        try:
            value, _value_end = decoder.raw_decode(source, value_start)
        except (TypeError, ValueError):
            index += 1
            continue
        if key == expected_key and _json_value_key(value) == expected_value_key:
            return True
        index += 1
    return False


def validate_json_anchor_proof(
    source: str,
    expected_text: str,
    line: int,
) -> None:
    """Prove that a frozen JSON member starts structurally on ``line``."""
    if not isinstance(source, str):
        raise ValueError("JSON source must be text")
    if not isinstance(line, int) or isinstance(line, bool):
        raise ValueError("JSON proof line must be an integer")
    try:
        json.loads(
            source,
            object_pairs_hook=_json_object_without_duplicates,
        )
    except ValueError as error:
        if "duplicate JSON key" in str(error):
            raise
        raise ValueError(f"JSON source is not valid JSON: {error}") from error
    expected_key, expected_value = _parse_json_member(expected_text)
    lines = source.splitlines()
    if not 1 <= line <= len(lines):
        raise ValueError(
            f"JSON proof line {line} is out of range for {len(lines)} lines"
        )
    if not (
        _line_contains_json_member(
            lines[line - 1],
            expected_key,
            expected_value,
        )
        or _source_contains_json_member_starting_on_line(
            source,
            line,
            expected_key,
            expected_value,
        )
    ):
        raise ValueError(
            f"JSON member {expected_key!r} does not structurally cover "
            f"anchor line {line}"
        )


def _is_statement_boundary(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    return stripped.endswith((";", "{", "}", ":"))


def _line_starts_statement(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _CONTROL_STATEMENT.match(stripped) or _BRACED_CONTROL_STATEMENT.match(stripped):
        return True
    if _ASSIGNMENT.search(stripped):
        return True
    return bool(_CALL_OR_CONSTRUCT.match(stripped))


def _statement_start_index(masked_lines: Sequence[str], anchor_index: int) -> int:
    """Find a local statement start without carrying earlier-file delimiter state."""
    previous_index = anchor_index - 1
    while previous_index >= 0 and not masked_lines[previous_index].strip():
        previous_index -= 1
    previous_continues = (
        previous_index >= 0
        and _line_continues_statement(masked_lines[previous_index])
    )
    anchor_line = masked_lines[anchor_index]
    if _line_starts_statement(anchor_line) and (
        not previous_continues or _ASSIGNMENT.search(anchor_line)
    ):
        return anchor_index
    for index in range(anchor_index - 1, -1, -1):
        if not _is_statement_boundary(masked_lines[index]):
            continue
        start = index + 1
        while start < anchor_index and not masked_lines[start].strip():
            start += 1
        return start
    start = 0
    while start < anchor_index and not masked_lines[start].strip():
        start += 1
    return start


def _line_continues_statement(masked_line: str) -> bool:
    stripped = masked_line.rstrip()
    if not stripped:
        return False
    if stripped.endswith("\\"):
        return True
    return stripped.endswith(
        (
            ",",
            "+",
            "-",
            "*",
            "/",
            "%",
            "&",
            "|",
            "^",
            "=",
            "?",
            ":",
            "(",
            "[",
        )
    )


def statement_span_for_line(source: str, line: int) -> StatementSpan:
    """Return the complete delimiter-balanced statement covering ``line``.

    C/C++ macros, Go/Python calls, and other multiline invocations are treated
    as one statement. The authored coordinate is never moved to a neighboring
    line; callers must either provide a coordinate inside this span or correct
    the scenario.
    """
    lines = source.splitlines()
    if not isinstance(line, int) or isinstance(line, bool):
        raise ValueError("statement line must be an integer")
    if not 1 <= line <= len(lines):
        raise ValueError(
            f"statement line {line} is out of range for {len(lines)} source lines"
        )
    control_span = _python_control_span(source, line)
    if control_span is not None:
        return control_span
    if is_json_mapping_entry(lines[line - 1]):
        return StatementSpan(
            start_line=line,
            end_line=line,
            text=lines[line - 1].strip(),
        )
    masked_lines = _code_plane(source).splitlines()
    if len(masked_lines) != len(lines):
        raise ValueError("masked source line count changed unexpectedly")

    anchor_index = line - 1
    start_index = _statement_start_index(masked_lines, anchor_index)
    paren_depth = 0
    bracket_depth = 0
    initializer_depth = 0
    end_index = -1
    statement_code: list[str] = []

    for index in range(start_index, len(masked_lines)):
        masked_line = masked_lines[index]
        for char in masked_line:
            if char == "(":
                paren_depth += 1
            elif char == ")":
                if paren_depth == 0:
                    raise ValueError(
                        f"statement at line {line} has unbalanced delimiters"
                    )
                paren_depth -= 1
            elif char == "[":
                bracket_depth += 1
            elif char == "]":
                if bracket_depth == 0:
                    raise ValueError(
                        f"statement at line {line} has unbalanced delimiters"
                    )
                bracket_depth -= 1
            elif char == "{":
                at_statement_level = (
                    paren_depth == 0
                    and bracket_depth == 0
                    and initializer_depth == 0
                )
                prefix = "".join(statement_code).strip()
                if at_statement_level and _BRACED_CONTROL_STATEMENT.match(prefix):
                    end_index = index
                    break
                if at_statement_level:
                    initializer_depth += 1
            elif char == "}":
                if initializer_depth > 0:
                    initializer_depth -= 1
                elif (
                    not "".join(statement_code).strip()
                    and paren_depth == 0
                    and bracket_depth == 0
                ):
                    pass
                elif paren_depth == 0 and bracket_depth == 0:
                    raise ValueError(
                        f"statement at line {line} has unbalanced delimiters"
                    )
            elif (
                char == ";"
                and paren_depth == 0
                and bracket_depth == 0
                and initializer_depth == 0
            ):
                end_index = index
                break
            statement_code.append(char)
        if end_index < 0:
            statement_code.append("\n")

        if end_index >= 0:
            break
        if paren_depth or bracket_depth or initializer_depth:
            continue
        if index >= anchor_index and not _line_continues_statement(masked_line):
            end_index = index
            break

    if end_index < 0:
        raise ValueError(f"statement at line {line} is unclosed within the pinned source")

    text = "\n".join(lines[start_index : end_index + 1]).strip()
    if not _has_complete_statement_delimiters(text):
        raise ValueError(f"statement at line {line} has unbalanced delimiters")
    return StatementSpan(
        start_line=start_index + 1,
        end_line=end_index + 1,
        text=text,
    )


def _comment_or_delimiter(text: str) -> bool:
    stripped = text.strip()
    return (
        not stripped
        or stripped.startswith(("//", "/*", "*/", "#", "--"))
        or stripped in {"*", "*/", "{", "}", "};", "else", "else {", "try", "try {"}
    )


def _before_first_paren(text: str) -> str:
    index = text.find("(")
    return text if index < 0 else text[:index]


def _looks_like_c_function_signature(text: str) -> bool:
    """Reject C/C++ prototypes and definitions without rejecting call statements."""
    stripped = text.strip()
    if "(" not in stripped or _CONTROL_STATEMENT.match(stripped):
        return False
    prefix = _before_first_paren(stripped).strip()
    if not prefix or stripped.startswith("("):
        return False
    if _ASSIGNMENT.search(_code_plane(prefix)):
        return False
    prefix = re.sub(r"<[^<>]*>", "", prefix).strip()
    words = prefix.split()
    if len(words) < 2:
        return False
    first = words[0].lower()
    # A qualified identifier with one prefix token is a construction/call (for
    # example ``std::make_unique<Foo>(...)``). A qualified return type followed
    # by a function name is still a declaration and must remain coordinate-only.
    if first.startswith("std::"):
        return len(words) >= 2
    return (
        first in _C_TYPE_WORDS
        or words[0][0].isupper()
        or words[0].endswith(("*", "&"))
        or any("::" in word for word in words[1:])
    )


def is_declaration_or_signature(text: str, file: str) -> bool:
    """Return whether source text is a declaration rather than mechanism proof."""
    stripped = text.strip()
    if not stripped or _comment_or_delimiter(stripped):
        return False
    suffix = file.rsplit(".", 1)[-1].lower() if "." in file else ""
    if stripped.startswith(("func ", "func(")):
        return True
    if re.match(r"^(?:async\s+)?def\s+", stripped):
        return True
    if re.match(r"^class\s+", stripped):
        return True
    if _DECLARATION_STATEMENT.match(stripped):
        return True
    if suffix in {"c", "cc", "cpp", "cxx", "h", "hh", "hpp"}:
        return _looks_like_c_function_signature(stripped)
    return False


def is_mechanism_proof(text: str, file: str) -> bool:
    """Return whether frozen source text proves executable mechanism behaviour.

    A durable proof is a source-supported statement that can explain how the
    fault is produced or handled: control flow, assignment, call/log/report
    invocation, return/raise, a JSON mapping/table entry, or a concrete
    executable predicate. Function declarations, prototypes and signatures are
    coordinates only. ``expected_guard`` follows the same rule and must be a
    complete single-line Python ``if`` header; a declaration cannot be rescued
    by attaching a valid guard.
    """
    stripped = text.strip()
    if not stripped or _comment_or_delimiter(stripped):
        return False
    if is_declaration_or_signature(stripped, file):
        return False
    suffix = file.rsplit(".", 1)[-1].lower() if "." in file else ""
    if suffix == "json":
        return is_json_mapping_entry(stripped)
    if is_json_mapping_entry(stripped):
        return True
    code = _code_plane(stripped)
    if suffix == "py" and re.match(r"^(?:if|elif)\b", code):
        return is_python_control_block(stripped)
    if _CONTROL_STATEMENT.match(code) or _BRACED_CONTROL_STATEMENT.match(code):
        return True
    if not _has_balanced_delimiters(stripped):
        return False
    if stripped.startswith(("//", "/*", "*/")):
        return False
    if _ASSIGNMENT.search(code):
        return True
    if _CALL_OR_CONSTRUCT.search(code):
        return True
    # Multiline macro/call arguments are still executable source. Require a
    # concrete operator or error/table token so prose and diagnostic strings
    # cannot become mechanism evidence merely by being non-empty.
    if suffix != "py":
        if any(
            token in code
            for token in ("==", "!=", ">=", "<=", "&&", "||", "::")
        ) and re.search(r"[A-Za-z_][A-Za-z0-9_]*", stripped):
            return True
    if _PROSE_ONLY.fullmatch(stripped):
        return False
    return False


@dataclass(frozen=True)
class AnchorRef:
    kind: str
    repo: str = ""
    file: str = ""
    line: Optional[int] = None
    function: str = ""
    ref: str = ""
    expected_text: str = ""
    expected_guard: str = ""

    def reference_key(self) -> tuple[str, str, str, Optional[int], str, str]:
        """Identity of the referenced location, excluding frozen proof text."""
        return (
            self.kind,
            self.repo,
            self.file,
            self.line,
            self.function,
            self.ref,
        )

    def same_reference(self, other: "AnchorRef") -> bool:
        return self.reference_key() == other.reference_key()

    def validate(self) -> "AnchorRef":
        if self.kind not in ANCHOR_KINDS:
            raise ValueError(f"anchor kind must be one of {ANCHOR_KINDS}")
        if not isinstance(self.expected_text, str):
            raise ValueError("source_anchor expected_text must be a string")
        if not isinstance(self.expected_guard, str):
            raise ValueError("source_anchor expected_guard must be a string")
        if self.kind == "source_anchor":
            if not _non_empty(self.repo) or not _non_empty(self.file):
                raise ValueError("source_anchor requires repo and file")
            has_line = isinstance(self.line, int) and not isinstance(self.line, bool)
            if not has_line and not _non_empty(self.function):
                raise ValueError("source_anchor requires line or function")
        elif self.kind == "parser_anchor":
            if not _non_empty(self.repo) or not (
                _non_empty(self.ref) or _non_empty(self.file)
            ):
                raise ValueError("parser_anchor requires repo and ref/file")
        elif not _non_empty(self.ref):
            raise ValueError(f"{self.kind} requires a non-empty ref")
        return self


def grade_for_anchor_kinds(kinds: Sequence[str]) -> str:
    """Weakest-link evidence grade for a set of anchor kinds (frozen rule)."""
    if not kinds:
        raise ValueError("at least one anchor kind is required")
    grades = []
    for kind in kinds:
        if kind not in ANCHOR_KINDS:
            raise ValueError(f"anchor kind must be one of {ANCHOR_KINDS}")
        grade = _GRADE_BY_KIND.get(kind)
        if grade is not None:
            grades.append(grade)
    if not grades:
        raise ValueError("expert_anchor cannot stand alone as evidence")
    return min(grades, key=lambda grade: _GRADE_RANK[grade])


def classify_anchor_proof(anchor: AnchorRef) -> str:
    """Classify whether an anchor proves a code mechanism or only a location."""
    if anchor.kind != "source_anchor":
        return "external"
    if _non_empty(anchor.expected_text):
        if is_mechanism_proof(anchor.expected_text, anchor.file):
            return "mechanism"
        # A declaration/signature or prose proof is coordinate-only even when a
        # valid guard is also present.
        return "coordinate-only"
    if (
        anchor.file.endswith(".py")
        and _non_empty(anchor.expected_guard)
        and is_python_guard_header(anchor.expected_guard)
    ):
        return "mechanism"
    return "coordinate-only"


@dataclass(frozen=True)
class ErrorSite:
    code: str
    message_template: str
    domain: str
    anchor: AnchorRef
    file: str = ""
    line: Optional[int] = None
    function: str = ""
    conditions: str = ""
    docs_ref: str = ""

    def validate(self) -> "ErrorSite":
        for name in ("code", "message_template", "domain"):
            if not _non_empty(getattr(self, name)):
                raise ValueError(f"ErrorSite.{name} must be a non-empty string")
        if not isinstance(self.anchor, AnchorRef):
            raise ValueError("ErrorSite.anchor must be an AnchorRef")
        self.anchor.validate()
        return self


__all__ = [
    "ANCHOR_KINDS",
    "AnchorRef",
    "ErrorSite",
    "StatementSpan",
    "classify_anchor_proof",
    "grade_for_anchor_kinds",
    "is_declaration_or_signature",
    "is_json_mapping_entry",
    "is_mechanism_proof",
    "is_python_guard_header",
    "is_python_control_block",
    "parse_python_guard",
    "statement_span_for_line",
    "validate_json_anchor_proof",
]

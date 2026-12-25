"""Multi-language code block syntax & quality inspection for SFT conversations.

Zero mandatory extra dependencies:
  - Python blocks are always checked via stdlib ``ast.parse`` (with
    ``textwrap.dedent`` for Markdown list-indented blocks and tutorial-safe
    final-block evaluation).
  - JSON blocks are always checked via stdlib ``json.loads``.
  - Optional ``tree-sitter-language-pack`` automatically enables AST syntax
    validation across 20+ additional languages (JS/TS/TSX/C/C++/Java/C#/Go/
    Rust/PHP/Ruby/Bash/HTML/CSS/Swift/Kotlin/Scala/Lua/Perl/R/Dart/YAML) with
    snippet-aware wrappers to avoid false positives on standalone examples.
  - Optional ``sqlglot`` automatically enables multi-dialect SQL parsing.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import json
import re
import textwrap
from typing import Any

from datautil.conversation.model import DatasetRecord

CODE_LINT_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "no_code_syntax_error",
        "no_code_placeholder_stub",
        "require_code_block",
        "no_mixed_code_indent",
    }
)

FENCE_RE = re.compile(r"```([a-zA-Z0-9_+#.-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
PLACEHOLDER_RE = re.compile(
    r"^[ \t]*(?:#|//|/\*|--)\s*(?:TODO|FIXME|your code here|add your code|implement here|"
    r"rest of (?:the )?code|other code|此处省略|省略.*代码|在这里实现|剩余代码|代码略|同上)\b"
    r"|^[ \t]*\.\.\.[ \t]*(?:#.*)?$",
    re.IGNORECASE | re.MULTILINE,
)
REPL_OR_MAGIC_RE = re.compile(r"^(?:>>>|\.\.\.|In \[\d+\]:|\$\s|%\w+|!\w+)")

LANG_ALIAS: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "python2": "python",
    "py3": "python",
    "js": "javascript",
    "jsx": "tsx",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "typescript",
    "tsx": "tsx",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "h": "c",
    "cs": "csharp",
    "c#": "csharp",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "console": "bash",
    "rb": "ruby",
    "rs": "rust",
    "kt": "kotlin",
    "kts": "kotlin",
    "golang": "go",
    "yml": "yaml",
    "md": "markdown",
    "mysql": "sql",
    "postgresql": "sql",
    "postgres": "sql",
    "sqlite": "sql",
    "plsql": "sql",
    "tsql": "sql",
    "htm": "html",
    "xml": "html",
}

TS_LANGS: frozenset[str] = frozenset(
    {
        "javascript",
        "typescript",
        "tsx",
        "cpp",
        "c",
        "java",
        "csharp",
        "go",
        "rust",
        "php",
        "ruby",
        "bash",
        "html",
        "css",
        "swift",
        "kotlin",
        "scala",
        "lua",
        "perl",
        "r",
        "dart",
        "yaml",
    }
)

_TS_PARSERS: dict[str, Any] = {}
_TSLP_LOADED = False
_TSLP_MOD: Any = None
_SQLGLOT_LOADED = False
_SQLGLOT_MOD: Any = None


def _get_ts_parser(lang: str) -> Any:
    global _TSLP_LOADED, _TSLP_MOD
    if not _TSLP_LOADED:
        _TSLP_LOADED = True
        try:
            import tree_sitter_language_pack as tslp

            _TSLP_MOD = tslp
        except ImportError:
            _TSLP_MOD = None
    if _TSLP_MOD is None:
        return None
    if lang not in _TS_PARSERS:
        try:
            _TS_PARSERS[lang] = _TSLP_MOD.get_parser(lang)
        except Exception:
            _TS_PARSERS[lang] = None
    return _TS_PARSERS[lang]


def _ts_has_error(lang: str, code: str) -> bool:
    parser = _get_ts_parser(lang)
    if parser is None:
        return False
    encoded = code.encode("utf-8", errors="ignore")
    if not parser.parse(encoded).root_node.has_error:
        return False
    if lang == "php" and "<?" not in code[:50]:
        return bool(parser.parse(("<?php\n" + code).encode("utf-8", errors="ignore")).root_node.has_error)
    if lang in ("javascript", "typescript"):
        pt = _get_ts_parser("tsx")
        if pt is not None and not pt.parse(encoded).root_node.has_error:
            return False
    if lang in ("java", "csharp"):
        for wrap in (f"class _W {{\n{code}\n}}", f"class _W {{ void _m() {{\n{code}\n}} }}"):
            if not parser.parse(wrap.encode("utf-8", errors="ignore")).root_node.has_error:
                return False
    if lang in ("c", "cpp"):
        if not parser.parse(f"void _f() {{\n{code}\n}}".encode("utf-8", errors="ignore")).root_node.has_error:
            return False
    if lang == "go" and "package " not in code[:80]:
        for wrap in (f"package main\n{code}", f"package main\nfunc _f() {{\n{code}\n}}"):
            if not parser.parse(wrap.encode("utf-8", errors="ignore")).root_node.has_error:
                return False
    if lang == "rust":
        if not parser.parse(f"fn _f() {{\n{code}\n}}".encode("utf-8", errors="ignore")).root_node.has_error:
            return False
    return True


def _sql_has_error(code: str) -> bool:
    global _SQLGLOT_LOADED, _SQLGLOT_MOD
    if not _SQLGLOT_LOADED:
        _SQLGLOT_LOADED = True
        try:
            import sqlglot

            _SQLGLOT_MOD = sqlglot
        except ImportError:
            _SQLGLOT_MOD = None
    if _SQLGLOT_MOD is None:
        return False
    if re.search(r"^\+[-+]+\+", code.strip(), re.M):
        return False
    for dialect in (None, "mysql", "postgres", "tsql", "sqlite", "oracle"):
        try:
            parsed = _SQLGLOT_MOD.parse(code, read=dialect)
            if parsed and any(node is not None for node in parsed):
                return False
        except Exception:
            continue
    return True


def _py_parses(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, IndentationError, ValueError):
        return False


def _has_mixed_indent(code: str) -> bool:
    has_tab = False
    has_space = False
    for line in code.splitlines():
        if not line.strip():
            continue
        lead = line[: len(line) - len(line.lstrip(" \t"))]
        if "\t" in lead:
            has_tab = True
        if " " in lead:
            has_space = True
        if has_tab and has_space:
            return True
    return False


def _is_substantive_code(lang: str, code: str) -> bool:
    stripped = code.strip()
    if len(stripped) < 15:
        return False
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    if len(lines) < 2 and lang not in ("sql", "json", "bash"):
        return False
    if lang == "python":
        first = lines[0].strip()
        if REPL_OR_MAGIC_RE.match(first):
            return False
        if all(
            ln.strip().startswith(("pip ", "pip3 ", "python ", "python3 ", "conda ", "$ ", "#"))
            for ln in lines[:3]
        ):
            return False
    if lang == "bash":
        if "Traceback (most recent call last)" in stripped:
            return False
        if re.search(r"^\$\s+", stripped, re.M) and len(lines) > 3:
            return False
    return True


@dataclass(frozen=True)
class CodeLintReport:
    """Static syntax and hygiene summary for fenced code blocks in assistant turns."""

    code_block_count: int
    languages: tuple[str, ...]
    syntax_errors: tuple[str, ...]
    has_unclosed_fence: bool
    has_placeholder_stub: bool
    has_mixed_indent: bool

    @property
    def ok(self) -> bool:
        return not (self.syntax_errors or self.has_unclosed_fence or self.has_placeholder_stub)


def inspect_code_blocks(
    record: DatasetRecord,
    *,
    check_syntax: bool = True,
    check_placeholders: bool = True,
    check_mixed_indent: bool = False,
    use_tree_sitter: bool = True,
    use_sqlglot: bool = True,
) -> CodeLintReport:
    """Inspect fenced code blocks across assistant messages in ``record``."""
    asst_text = "\n".join(
        m.content for m in record.conversation.messages if m.role == "assistant" and m.content
    )
    has_unclosed = asst_text.count("```") % 2 != 0
    raw_blocks = FENCE_RE.findall(asst_text)
    if not raw_blocks:
        return CodeLintReport(
            code_block_count=0,
            languages=(),
            syntax_errors=(),
            has_unclosed_fence=has_unclosed,
            has_placeholder_stub=False,
            has_mixed_indent=False,
        )

    blocks_by_lang: dict[str, list[str]] = defaultdict(list)
    seen_langs: list[str] = []
    for raw_l, raw_code in raw_blocks:
        lang = (raw_l or "plain").strip().lower()
        lang = LANG_ALIAS.get(lang, lang)
        if lang not in seen_langs:
            seen_langs.append(lang)
        dedented = textwrap.dedent(raw_code).strip("\r\n")
        if _is_substantive_code(lang, dedented):
            blocks_by_lang[lang].append(dedented)

    syntax_errors: list[str] = []
    has_placeholder = False
    has_mixed = False

    for lang, blks in blocks_by_lang.items():
        final_code = blks[-1]
        if check_placeholders and PLACEHOLDER_RE.search(final_code):
            has_placeholder = True
        if check_mixed_indent and _has_mixed_indent(final_code):
            has_mixed = True
        if not check_syntax:
            continue
        if lang == "python":
            ok = _py_parses(final_code)
            if not ok and any(
                len(b) >= max(40, int(len(final_code) * 0.6)) and _py_parses(b) for b in blks[:-1]
            ):
                ok = True
            if not ok:
                syntax_errors.append("python")
        elif use_tree_sitter and lang in TS_LANGS:
            has_err = _ts_has_error(lang, final_code)
            if has_err and len(blks) > 1:
                if any(
                    len(b) >= max(60, int(len(final_code) * 1.2)) and not _ts_has_error(lang, b)
                    for b in blks[:-1]
                ):
                    has_err = False
            if has_err:
                syntax_errors.append(lang)
        elif use_sqlglot and lang == "sql":
            if _sql_has_error(final_code):
                syntax_errors.append("sql")
        elif lang == "json":
            try:
                json.loads(final_code)
            except (ValueError, TypeError):
                if "..." not in final_code and "//" not in final_code:
                    syntax_errors.append("json")

    return CodeLintReport(
        code_block_count=len(raw_blocks),
        languages=tuple(seen_langs),
        syntax_errors=tuple(syntax_errors),
        has_unclosed_fence=has_unclosed,
        has_placeholder_stub=has_placeholder,
        has_mixed_indent=has_mixed,
    )


def evaluate_code_lint_conditions(
    record: DatasetRecord,
    conditions: dict[str, Any],
) -> bool:
    """Evaluate ``keep_if`` code lint conditions on a conversation record."""
    want_syntax = bool(conditions.get("no_code_syntax_error"))
    want_stub = bool(conditions.get("no_code_placeholder_stub"))
    want_block = bool(conditions.get("require_code_block"))
    want_mixed = bool(conditions.get("no_mixed_code_indent"))
    report = inspect_code_blocks(
        record,
        check_syntax=want_syntax,
        check_placeholders=want_stub,
        check_mixed_indent=want_mixed,
    )
    if want_block and report.code_block_count == 0:
        return False
    if want_syntax and (report.syntax_errors or report.has_unclosed_fence):
        return False
    if want_stub and report.has_placeholder_stub:
        return False
    if want_mixed and report.has_mixed_indent:
        return False
    return True

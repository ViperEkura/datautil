"""Stable document adapters for the staged, verified Parquet dedup pipeline."""

from functools import lru_cache
import json
import os
import re
import tempfile

TEXT_FIELDS = (
    "full_content",
    "content",
    "text",
    "document",
    "body",
    "article",
    "markdown",
    "source_text",
    "code",
)
FALLBACK_FIELDS = (
    "title",
    "problem",
    "question",
    "task",
    "instruction",
    "analysis",
    "solution",
    "answer",
    "response",
    "completion",
    "output",
    "test",
)
_TEXT_FIELD_SET = frozenset(TEXT_FIELDS)
_FALLBACK_FIELD_SET = frozenset(FALLBACK_FIELDS)
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD = re.compile(r"\w+", re.UNICODE)
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
FORMULA = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
_MATH_CRITICAL = re.compile(
    r"\b\w*\d\w*\b|\b[^\W\d_]\b|\\[a-zA-Z]+|[=<>+\-*/^]|[≤≥≠±√∑∫]"
)
_MATH_ANSWER = re.compile(
    r"(?:final\s+answer|answer|result)\s*[:=]\s*([^\n]{1,200})", re.IGNORECASE
)
SCHEMA_VERSION = "4"
_UNSET = object()


def is_single_text_column(columns):
    """Return True when Parquet column extraction reduces to a single plain text column."""
    return len(columns) == 1 and columns[0] in _TEXT_FIELD_SET


def extract_single_text(value):
    return value if isinstance(value, str) and value and not value.isspace() else ""


def extract(row):
    full = row.get("full_content")
    if isinstance(full, str) and full and not full.isspace():
        return full
    messages = row.get("messages")
    if isinstance(messages, list):
        values = [
            {
                key: message[key]
                for key in ("role", "name", "content", "text", "tool_calls")
                if key in message
            }
            for message in messages
            if isinstance(message, dict)
        ]
        if values:
            return json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    structured = any(
        isinstance(row.get(key), str) and row[key].strip()
        for key in (
            "analysis",
            "solution",
            "answer",
            "response",
            "completion",
            "output",
        )
    )
    if structured:
        values = [
            (key, row[key])
            for key in TEXT_FIELDS + FALLBACK_FIELDS
            if isinstance(row.get(key), str) and row[key] and not row[key].isspace()
        ]
        if values:
            return json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    for key in TEXT_FIELDS:
        value = row.get(key)
        if isinstance(value, str) and value and not value.isspace():
            return value
    values = [
        (key, row[key])
        for key in FALLBACK_FIELDS
        if isinstance(row.get(key), str) and row[key] and not row[key].isspace()
    ]
    return (
        json.dumps(values, ensure_ascii=False, separators=(",", ":")) if values else ""
    )


def normalize(text, is_code):
    # Whitespace inside literals and line continuations can change code behavior.
    if is_code:
        return text
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in text:
        text = text.replace("\x00", "")
    return " ".join(text.split())


def near_group(category):
    if tier(category) == 3:
        return None
    if category.startswith("web"):
        return "web:" + category.split("_", 1)[1]
    if category.startswith("code"):
        return "code:" + category.split("_", 1)[1]
    if category.startswith("math"):
        return "math"
    return None


def content_features(text, category):
    if category.startswith("web"):
        text = text.casefold()
    if category.endswith("_zh"):
        chars = "".join(WORD.findall(text))
        n = len(chars)
        if n < 20:
            return set()
        return {chars[i : i + 20] for i in range(n - 19)}
    words = WORD.findall(text)
    if len(words) < 5:
        return set()
    return set(
        map(" ".join, zip(words, words[1:], words[2:], words[3:], words[4:]))
    )


def _verify_features(text, category):
    """Exact lossless feature set for verification; avoids 5-word string joins."""
    if category.startswith("web"):
        text = text.casefold()
    if category.endswith("_zh"):
        chars = "".join(WORD.findall(text))
        n = len(chars)
        if n < 20:
            return set()
        return {chars[i : i + 20] for i in range(n - 19)}
    words = WORD.findall(text)
    if len(words) < 5:
        return set()
    # WORD matches \w+ (never contains whitespace), so 5-tuples are a strict bijection
    # with space-joined 5-grams and yield identical cardinality and Jaccard scores.
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


@lru_cache(maxsize=256)
def cached_features(text, category):
    return content_features(text, category)


@lru_cache(maxsize=256)
def _cached_verify_features(text, category):
    return _verify_features(text, category)


@lru_cache(maxsize=16)
def code_lexer(category):
    from pygments.lexers import get_lexer_by_name

    language = category.split("_", 1)[1]
    language = {
        "cs": "csharp",
        "js": "javascript",
        "py": "python",
        "rb": "ruby",
        "sh": "bash",
        "r": "r",
    }.get(language, language)
    options = {"startinline": True} if language == "php" else {}
    return get_lexer_by_name(language, **options)


@lru_cache(maxsize=128)
def cached_code_tokens(text, category):
    return uncached_code_tokens(text, category)


def code_tokens(text, category):
    if len(text) <= 100000:
        return cached_code_tokens(text, category)
    return uncached_code_tokens(text, category)


def code_token_stream(text, category):
    if category.endswith("_py"):
        import io
        import tokenize

        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type == tokenize.ERRORTOKEN:
                    raise ValueError("Invalid code token")
                if token.type not in (
                    tokenize.COMMENT,
                    tokenize.NL,
                    tokenize.ENDMARKER,
                ):
                    yield (token.type, token.string)
            return
        except (tokenize.TokenError, IndentationError, SyntaxError):
            raise ValueError("Invalid Python tokens")
    from pygments.token import Comment, Error, Text

    previous = None
    for kind, value in code_lexer(category).get_tokens(text):
        if kind in Error:
            raise ValueError("Invalid code token")
        ignored = (
            kind in Comment
            and kind not in Comment.Preproc
            and kind not in Comment.PreprocFile
        )
        if ignored or (kind in Text and value.isspace()):
            if "\n" in value and previous != ("linebreak", "\n"):
                previous = ("linebreak", "\n")
                yield previous
            continue
        if value:
            previous = (str(kind), value)
            yield previous


def uncached_code_tokens(text, category):
    try:
        return tuple(code_token_stream(text, category))
    except ValueError:
        return None


def code_equal(left, right, category, *, right_tokens=_UNSET):
    """Stop lexing as soon as a meaningful token differs."""
    if right_tokens is not _UNSET:
        if not right_tokens:
            return False
        limit = len(right_tokens)
        index = 0
        try:
            for token in code_token_stream(left, category):
                if index >= limit or token != right_tokens[index]:
                    return False
                index += 1
        except ValueError:
            return False
        return index == limit

    from itertools import zip_longest

    sentinel = object()
    seen = False
    try:
        for a, b in zip_longest(
            code_token_stream(left, category),
            code_token_stream(right, category),
            fillvalue=sentinel,
        ):
            if a != b:
                return False
            seen = True
    except ValueError:
        return False
    return seen


def math_key(text):
    return (
        tuple(NUMBER.findall(text)),
        tuple(_MATH_CRITICAL.findall(text)),
        tuple("".join(value.split()) for value in FORMULA.findall(text)),
        tuple(_MATH_ANSWER.findall(text)),
    )


def verify_pair(
    left,
    right,
    category,
    *,
    left_features=None,
    right_features=None,
    right_code_tokens=_UNSET,
    left_math_key=None,
    right_math_key=None,
):
    if not left or not right:
        return False, 0.0, "empty"
    minimum_ratio = 0.8 if category.startswith("web") else 0.9
    len_left, len_right = len(left), len(right)
    if (
        (len_left if len_left < len_right else len_right)
        / (len_right if len_left < len_right else len_left)
    ) < minimum_ratio:
        return False, 0.0, "length"
    if left_features is None and right_features is None:
        left_features = (
            _cached_verify_features(left, category)
            if len_left <= 100000
            else _verify_features(left, category)
        )
        right_features = (
            _cached_verify_features(right, category)
            if len_right <= 100000
            else _verify_features(right, category)
        )
    else:
        if left_features is None:
            left_features = (
                cached_features(left, category)
                if len_left <= 100000
                else content_features(left, category)
            )
        if right_features is None:
            right_features = (
                cached_features(right, category)
                if len_right <= 100000
                else content_features(right, category)
            )
    if min(len(left_features), len(right_features)) < 20:
        return False, 0.0, "short"
    intersection = len(left_features & right_features)
    score = intersection / (len(left_features) + len(right_features) - intersection)
    threshold = 0.9 if category.startswith("web") else 0.95
    if score < threshold:
        return False, score, "content"
    if category.startswith("code"):
        tokens_arg = (
            right_code_tokens()
            if callable(right_code_tokens)
            else right_code_tokens
        )
        if not code_equal(left, right, category, right_tokens=tokens_arg):
            return False, score, "code_changed"
    if category.startswith("math"):
        lk = (
            left_math_key()
            if callable(left_math_key)
            else (left_math_key if left_math_key is not None else math_key(left))
        )
        rk = (
            right_math_key()
            if callable(right_math_key)
            else (right_math_key if right_math_key is not None else math_key(right))
        )
        if lk != rk:
            return False, score, "math_changed"
    return True, score, "verified"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix="." + path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temporary = path.with_name(os.path.basename(tmp_name))
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def ordered_files(manifest):
    return sorted(
        manifest["files"],
        key=lambda item: (
            0 if item["category"].startswith(("web3_", "code3_", "math3_")) else 1,
            item["category"],
            item["output_file"],
        ),
    )


def tier(category):
    match = re.match(r"^(?:web|code|math)([123])(?:_|$)", category)
    if match is None:
        raise RuntimeError(f"Unknown pretraining tier: {category}")
    return int(match.group(1))


def processing_order(files):
    return sorted(
        enumerate(files), key=lambda pair: (3 - tier(pair[1]["category"]), pair[0])
    )


def run(args):
    from datautil.pretrain.manifest_pipeline import run as run_pipeline

    return run_pipeline(args)


def main():
    from datautil.pretrain.manifest_pipeline import main as pipeline_main

    pipeline_main()


if __name__ == "__main__":
    main()

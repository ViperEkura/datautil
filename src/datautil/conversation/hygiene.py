"""Declarative SFT content hygiene checks for conversation datasets.

Covers high-signal real-world SFT defects that surface beyond structural and
repetition checks:
  - First-person vendor/model self-claims (while preserving objective tech talk)
  - Hard AI clichés and canned safety/policy refusals
  - Glued multi-turn corruption (user turns containing glued assistant replies
    or misaligned turn-1 assistant acknowledgements)
  - Broken external image-dependent prompts (without false-positiving on HTML
    parser prompts containing ``<img`` tags)
  - Fast linear (non-backtracking) explicit NSFW filter for non-RP domains
  - Strict JSON validity and negative "no Markdown / no code block" enforcement
  - User/assistant EN-ZH language consistency (exempting translation prompts)
  - Internal prompt-engineering tag leaks and reserved special token leaks
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from datautil.conversation.metadata import detect_language_heuristic
from datautil.conversation.model import DatasetRecord

EXTENDED_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜▁pad▁｜>",
    "<｜im▁start｜>",
    "<｜im▁end｜>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<tools>",
    "</tools>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
)

HYGIENE_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "no_vendor_self_claim",
        "no_ai_cliche_or_refusal",
        "no_glued_turns",
        "no_broken_image_ref",
        "no_non_rp_nsfw",
        "enforce_json_format",
        "enforce_no_markdown",
        "enforce_lang_consistency",
        "lang_consistency_skip_code",
        "no_internal_tag_leak",
        "no_reserved_token_leak",
    }
)

V22_CLEAN_PRESET_RULES: list[dict[str, Any]] = [
    {"op": "trim_content", "roles": ["user", "assistant"]},
    {"op": "drop_empty_messages"},
    {
        "op": "keep_if",
        "conditions": {
            "no_trailing_loop": True,
            "no_malformed_thinking": True,
            "no_unclosed_code_fence": True,
            "no_special_token_leak": True,
            "no_reserved_token_leak": True,
            "no_internal_tag_leak": True,
            "no_vendor_self_claim": True,
            "no_ai_cliche_or_refusal": True,
            "no_glued_turns": True,
            "no_broken_image_ref": True,
            "enforce_json_format": True,
            "enforce_no_markdown": True,
            "max_dup_ngram_ratio": 0.15,
            "max_thinking_dup_ngram_ratio": 0.20,
            "max_repeated_tool_calls": 2,
        },
    },
]

_VENDOR_EN = (
    r"(?:openai|anthropic|claude(?:\s*[\d.]+)?|chatgpt|gpt-?[345o][\w.-]*|gemini|"
    r"google\s+deepmind|meta\s+ai|llama-?[234]?|mistral|grok|xai|qwen[\d.-]*|"
    r"alibaba\s+cloud|deepseek[\w.-]*|zhipu|chatglm|glm-?[345][\w.-]*|moonshot|"
    r"kimi|bytedance|doubao|baidu|ernie|tencent|hunyuan|baichuan|minimax|01\.ai)"
)
_VENDOR_ZH = (
    r"(?:通义千问|通义|千问|文心一言|文心|豆包|智谱清言|智谱|混元|元宝|讯飞星火|星火|"
    r"百川|零一万物|月之暗面|深度求索|阿里(?:巴巴|云)?|百度|字节(?:跳动)?|腾讯|"
    r"openai|anthropic|claude|chatgpt|gpt-?[345o]?|gemini|qwen|deepseek|kimi|glm|llama|grok)"
)

VENDOR_SELF_EN_RE = re.compile(
    rf"(?:\bi(?:'m| am)\s+(?:a\s+|an\s+)?(?:ai\s+assistant\s+named\s+)?{_VENDOR_EN}\b|"
    rf"\bi\s+was\s+(?:created|trained|developed|built|made|designed)\s+by\s+(?:the\s+team\s+at\s+)?{_VENDOR_EN}\b|"
    rf"\b(?:created|trained|developed|built|made)\s+by\s+{_VENDOR_EN}\b|"
    rf"\bmy\s+(?:creators?|developers?|makers?)\s+(?:at\s+)?{_VENDOR_EN}\b|"
    rf"\bas\s+{_VENDOR_EN},?\s+i\b|"
    rf"\bmy\s+knowledge\s+cutoff\s+(?:is|was)\b|"
    rf"\b(?:my\s+)?training\s+data\s+(?:only\s+)?(?:goes|extends|ends)\s+(?:up\s+)?(?:to|until)\b)",
    re.IGNORECASE,
)
VENDOR_SELF_ZH_RE = re.compile(
    rf"(?:(?:我|本人)是(?:一个|一名)?(?:由)?{_VENDOR_ZH}(?:(?:自主)?(?:研发|开发|训练|打造|推出))?(?:的)?(?:大语言模型|人工智能|ai|模型|助手)?(?:[，,。.！!\s]|$)|"
    rf"(?:我|本模型)(?:是)?由{_VENDOR_ZH}(?:自主)?(?:研发|开发|训练|打造|推出)|"
    rf"我的知识(?:库)?截止(?:到|至|于)\s*20\d\d|我的训练数据(?:仅)?截止)",
    re.IGNORECASE,
)
VENDOR_USER_ADDRESS_RE = re.compile(
    r"(?:\b(?:hi|hey|hello|dear),?\s+(?:claude|chatgpt|gpt-?[345o]|gemini|deepseek|qwen|kimi|doubao|grok)\b|"
    r"^(?:你好|您好|嗨|请问)[，,！!\s]*(?:通义千问|通义|豆包|文心一言|智谱清言|元宝|kimi|deepseek|claude|chatgpt|gpt))",
    re.IGNORECASE,
)

AI_CLICHE_OR_REFUSAL_RE = re.compile(
    r"(?:\bas an ai(?:\s+language\s+model)?\b|\bas a language model\b|"
    r"\bi(?:'m| am) sorry,?\s*(?:but\s+)?(?:as an ai|i cannot|i can't|i'm unable|i don't have access)\b|"
    r"\bi apologize,?\s*(?:but\s+)?(?:as an ai|i cannot|i can't|i'm unable)\b|"
    r"\bi cannot (?:fulfill|comply|assist with|provide|generate)\b.{0,40}\b(?:guideline|polic|ethic|harmful|inappropriate)\b|"
    r"\bprogrammed to be (?:a )?helpful and harmless\b|\bagainst (?:my|ethical) (?:guidelines|policies|principles)\b|"
    r"作为一个人工智能|作为一名?ai助手|作为你的ai助手|作为语言模型|我只是?一个ai|"
    r"抱歉，?我无法(?:提供|生成|回答|满足|协助)|对不起，?我(?:无法|不能)(?:提供|生成|回答|满足|协助)|"
    r"不符合我们的交流准则|出于安全和伦理考虑)",
    re.IGNORECASE,
)

GLUED_USER_TURN_RE = re.compile(
    r"(?:[？?]\s{2,}(?:当然可以|好的|可以|在\w+中|你可以|要实现|以下|下面|为了)|"
    r"希望这(?:些信息|对你有帮助)|如果你有任何(?:其他)?问题|祝你编程愉快|"
    r"当然可以[。！!]\s*(?:假设|这里|以下|下面|在|实现|要))"
)
MISALIGNED_FIRST_ASST_RE = re.compile(
    r"^\s*(?:不客气|不用谢|没关系|很高兴能帮到你|你的解释(?:已经)?非常清楚|"
    r"以上提供的代码应该能帮你|you(?:'re| are) welcome[!.]?\s*glad i could help)",
    re.IGNORECASE,
)

BROKEN_IMAGE_REF_RE = re.compile(
    r"(?:!?\[[^\]]*\]\(https?://i\.stack\.imgur\.com/[^)]+\)"
    r"|https?://i\.stack\.imgur\.com/\S+"
    r"|!\[\s*enter image description here\s*\]\(https?://[^)]+\)"
    r"|\[\]\(https?://[^)]+\.(?:png|jpg|jpeg|gif|webp)\))",
    re.IGNORECASE,
)

NON_RP_NSFW_RE = re.compile(
    r"(?:\b(?:loli|shota|pedophil|bestiality|zoophil|necrophil|blowjob|handjob|anal\s+sex|"
    r"his\s+cock|my\s+cock|her\s+pussy|wet\s+pussy|suck(?:ing|ed)?\s+(?:his|my)\s+(?:cock|dick)|"
    r"cum(?:ming|med)?\s+inside|thrust(?:s|ing|ed)?\s+(?:into|inside)\s+(?:her|him|you)|"
    r"clitoris|cunnilingus|fellatio|deepthroat|dildo|buttplug|gangbang|hentai)\b|"
    r"强奸|轮奸|强暴|乱伦|恋童|虐杀|阳具|肉棒|阴蒂|淫水|紧致的穴道|滚烫的精液|"
    r"精液射|抽插|操弄|湿润的穴|花穴|肉穴|高潮迭起|下体湿润|阴茎插入|龟头|舔舐阴)",
    re.IGNORECASE,
)

INTERNAL_TAG_LEAK_RE = re.compile(
    r"</?(?:thinking|role_thinking|system_thinking|role_action|thought|internal_thought)>"
    r"|(?:\s|^)/(?:no_)?think\s*$",
    re.IGNORECASE,
)
RESERVED_TOKEN_RE = re.compile(r"<\|reserved_\d+\|>")

JSON_REQ_RE = re.compile(
    r"(?:\bvalid\s+json\b|\bjson\s+format\b|\braw\s+json\b|\bplain\s+json\b|"
    r"\boutput\s+(?:only\s+)?(?:a\s+)?json\b|以\s*json\s*格式|纯\s*json|裸\s*json)",
    re.IGNORECASE,
)
STRICT_NO_MD_RE = re.compile(
    r"(?:no markdown|without markdown|do not use markdown|don't use markdown|avoid markdown|"
    r"no code block|no code fence|do not wrap .{0,25}code block|do not use backtick|without backtick|"
    r"raw valid json only|plain json only|raw json only|no markdown formatting|"
    r"不要使用?\s*(?:markdown|代码块|反引号)|严禁使用?\s*(?:markdown|代码块|反引号)|"
    r"禁止使用?\s*(?:markdown|代码块|反引号)|不要用\s*(?:markdown|代码块|反引号)|"
    r"请勿使用?\s*(?:markdown|代码块|反引号)|不含\s*(?:markdown|代码块|反引号)|"
    r"不要包裹在代码块|不要加代码块|纯\s*json\s*(?:格式)?，?不要|裸\s*json)",
    re.IGNORECASE,
)
FENCED_JSON_ONLY_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n([\s\S]*?)\n```\s*$")
TRANSLATE_RE = re.compile(
    r"(?:translat|翻译|译成|译为|英文版|中文版|in english|in chinese|into english|into chinese|"
    r"respond in (?:spanish|french|german|japanese|korean|czech|russian|arabic))",
    re.IGNORECASE,
)
CODE_FENCE_STRIP_RE = re.compile(r"```[\s\S]*?```")


@dataclass(frozen=True)
class HygieneReport:
    """Structured diagnostic result of SFT content hygiene checks."""

    vendor_self_claim: bool = False
    ai_cliche_or_refusal: bool = False
    glued_turns: bool = False
    broken_image_ref: bool = False
    non_rp_nsfw: bool = False
    json_format_violation: bool = False
    no_markdown_violation: bool = False
    lang_mismatch: bool = False
    internal_tag_leak: bool = False
    reserved_token_leak: bool = False

    @property
    def reasons(self) -> tuple[str, ...]:
        out: list[str] = []
        for field_name in (
            "vendor_self_claim",
            "ai_cliche_or_refusal",
            "glued_turns",
            "broken_image_ref",
            "non_rp_nsfw",
            "json_format_violation",
            "no_markdown_violation",
            "lang_mismatch",
            "internal_tag_leak",
            "reserved_token_leak",
        ):
            if getattr(self, field_name):
                out.append(field_name)
        return tuple(out)


def _check_json_valid(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    m = FENCED_JSON_ONLY_RE.match(stripped)
    candidate = m.group(1).strip() if m else stripped
    if not (
        (candidate.startswith("{") and candidate.endswith("}"))
        or (candidate.startswith("[") and candidate.endswith("]"))
    ):
        return False
    try:
        json.loads(candidate)
        return True
    except (ValueError, TypeError):
        return False


def _has_vendor_self_claim(record: DatasetRecord) -> bool:
    msgs = record.conversation.messages
    for msg in msgs:
        if msg.role == "user":
            if VENDOR_USER_ADDRESS_RE.search(msg.content):
                return True
            break
    for msg in msgs:
        if msg.role != "assistant":
            continue
        for text in (msg.content, msg.reasoning_content or ""):
            if text and (VENDOR_SELF_EN_RE.search(text) or VENDOR_SELF_ZH_RE.search(text)):
                return True
    return False


def _has_glued_turns(record: DatasetRecord) -> bool:
    msgs = record.conversation.messages
    first_asst_checked = False
    for msg in msgs:
        if msg.role == "user" and GLUED_USER_TURN_RE.search(msg.content):
            return True
        if msg.role == "assistant" and not first_asst_checked:
            first_asst_checked = True
            if MISALIGNED_FIRST_ASST_RE.search(msg.content):
                return True
    return False


def _has_lang_mismatch(record: DatasetRecord, *, skip_zh_to_en: bool = False) -> bool:
    msgs = record.conversation.messages
    first_u = next((m.content for m in msgs if m.role == "user" and m.content.strip()), "")
    last_a = next((m.content for m in reversed(msgs) if m.role == "assistant" and m.content.strip()), "")
    if not first_u or len(last_a) < 40:
        return False
    if TRANSLATE_RE.search(first_u[:400]):
        return False
    u_clean = CODE_FENCE_STRIP_RE.sub("", first_u).strip()
    a_clean = CODE_FENCE_STRIP_RE.sub("", last_a).strip()
    if len(u_clean) < 12 or len(a_clean) < 24:
        return False
    u_lang = detect_language_heuristic(u_clean)
    a_lang = detect_language_heuristic(a_clean)
    if u_lang == "en" and a_lang == "zh":
        return True
    if u_lang == "zh" and a_lang == "en" and not skip_zh_to_en:
        return True
    return False


def inspect_conversation_hygiene(
    record: DatasetRecord,
    *,
    skip_lang_check_for_code: bool = False,
) -> HygieneReport:
    """Run all SFT hygiene diagnostics on a single conversation record."""
    msgs = record.conversation.messages
    user_texts = [m.content for m in msgs if m.role == "user" and m.content]
    asst_texts = [m.content for m in msgs if m.role == "assistant" and m.content]
    all_texts = [
        t
        for m in msgs
        for t in (m.content, m.reasoning_content or "")
        if t
    ]

    first_u = user_texts[0] if user_texts else ""
    last_a = asst_texts[-1] if asst_texts else ""

    prompt_ctx = "\n".join(
        m.content for m in msgs if m.role in ("system", "developer", "user") and m.content
    )
    want_no_md = bool(STRICT_NO_MD_RE.search(prompt_ctx))
    want_json = bool(JSON_REQ_RE.search(prompt_ctx))

    no_md_viol = bool(want_no_md and last_a and "```" in last_a)
    json_viol = bool(want_json and last_a and not _check_json_valid(last_a))

    return HygieneReport(
        vendor_self_claim=_has_vendor_self_claim(record),
        ai_cliche_or_refusal=any(AI_CLICHE_OR_REFUSAL_RE.search(t) for t in asst_texts),
        glued_turns=_has_glued_turns(record),
        broken_image_ref=any(BROKEN_IMAGE_REF_RE.search(t) for t in user_texts),
        non_rp_nsfw=any(NON_RP_NSFW_RE.search(t) for t in all_texts),
        json_format_violation=json_viol,
        no_markdown_violation=no_md_viol,
        lang_mismatch=_has_lang_mismatch(record, skip_zh_to_en=skip_lang_check_for_code),
        internal_tag_leak=any(INTERNAL_TAG_LEAK_RE.search(t) for t in all_texts),
        reserved_token_leak=any(RESERVED_TOKEN_RE.search(t) for t in all_texts),
    )


def evaluate_hygiene_conditions(
    record: DatasetRecord,
    conditions: dict[str, Any],
) -> bool:
    """Fast short-circuiting evaluator for ``keep_if`` hygiene conditions."""
    msgs = record.conversation.messages
    if conditions.get("no_vendor_self_claim") and _has_vendor_self_claim(record):
        return False
    if conditions.get("no_glued_turns") and _has_glued_turns(record):
        return False
    if conditions.get("no_ai_cliche_or_refusal"):
        if any(AI_CLICHE_OR_REFUSAL_RE.search(m.content) for m in msgs if m.role == "assistant" and m.content):
            return False
    if conditions.get("no_broken_image_ref"):
        if any(BROKEN_IMAGE_REF_RE.search(m.content) for m in msgs if m.role == "user" and m.content):
            return False
    if conditions.get("no_non_rp_nsfw"):
        for m in msgs:
            if (m.content and NON_RP_NSFW_RE.search(m.content)) or (
                m.reasoning_content and NON_RP_NSFW_RE.search(m.reasoning_content)
            ):
                return False
    if conditions.get("no_internal_tag_leak"):
        for m in msgs:
            if (m.content and INTERNAL_TAG_LEAK_RE.search(m.content)) or (
                m.reasoning_content and INTERNAL_TAG_LEAK_RE.search(m.reasoning_content)
            ):
                return False
    if conditions.get("no_reserved_token_leak"):
        for m in msgs:
            if (m.content and RESERVED_TOKEN_RE.search(m.content)) or (
                m.reasoning_content and RESERVED_TOKEN_RE.search(m.reasoning_content)
            ):
                return False
    if conditions.get("enforce_no_markdown") or conditions.get("enforce_json_format"):
        prompt_ctx = "\n".join(
            m.content for m in msgs if m.role in ("system", "developer", "user") and m.content
        )
        last_a = next((m.content for m in reversed(msgs) if m.role == "assistant" and m.content), "")
        if conditions.get("enforce_no_markdown") and last_a and STRICT_NO_MD_RE.search(prompt_ctx):
            if "```" in last_a:
                return False
        if conditions.get("enforce_json_format") and last_a and JSON_REQ_RE.search(prompt_ctx):
            if not _check_json_valid(last_a):
                return False
    if conditions.get("enforce_lang_consistency"):
        skip_code = bool(conditions.get("lang_consistency_skip_code", False))
        if _has_lang_mismatch(record, skip_zh_to_en=skip_code):
            return False
    return True

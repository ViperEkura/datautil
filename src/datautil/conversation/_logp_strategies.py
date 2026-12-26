"""Configuration, work items, and batched scoring strategies for OpenAILogpScorer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from datautil.common.errors import DataError
from datautil.conversation._logp_helpers import (
    CompletionsLogpClient,
    compute_ppl,
    summarize_logprobs,
)
from datautil.conversation.model import DatasetRecord
from datautil.conversation.text import project_record_text


@dataclass(frozen=True)
class LogpConfig:
    """Immutable, validated configuration for :class:`OpenAILogpScorer`."""

    model: str
    base_url: str
    mode: str
    score_plugin: str
    target_ppl: float
    max_ppl: float | None
    max_ifd: float
    fields: tuple[str, ...]
    prompt_fields: tuple[str, ...]
    response_fields: tuple[str, ...]
    separator: str
    max_input_chars: int
    window_chars: int | None
    stride_chars: int | None
    max_tokens: int
    extra_body: dict[str, Any] | None
    batch_size: int
    workers: int
    timeout: float
    max_retries: int
    retry_backoff: float
    cache_path: Path | None
    details_path: Path | None
    on_error: str
    fallback_score: float | None
    blend_heuristic_weight: float
    progress: bool
    config_hash: str


@dataclass(frozen=True)
class WorkItem:
    """One prepared scoring item with its cache key and source metadata."""

    index: int
    record_id: str
    location: str
    primary: str
    prefix: str
    meta: dict[str, Any]
    cache_key: str


@dataclass(frozen=True)
class RawMetrics:
    """Raw token log-probability metrics before score_plugin mapping."""

    total_logp: float
    token_count: int
    uncond_ppl: float | None = None
    ifd: float | None = None


class LogpStrategy(Protocol):
    """Strategy interface for sequence, conditional, and IFD logp scoring modes."""

    def prepare(self, record: DatasetRecord, cfg: LogpConfig) -> tuple[str, str]: ...
    def score_one(self, transport: CompletionsLogpClient, item: WorkItem) -> RawMetrics: ...
    def score_batch(self, transport: CompletionsLogpClient, items: Sequence[WorkItem]) -> list[RawMetrics]: ...


def clip_sequence(text: str, cfg: LogpConfig) -> str:
    if cfg.window_chars is None and cfg.max_input_chars > 0 and len(text) > cfg.max_input_chars:
        return text[: cfg.max_input_chars]
    return text


def _prepare_prompt_response(record: DatasetRecord, cfg: LogpConfig) -> tuple[str, str]:
    prompt_txt = project_record_text(record, fields=cfg.prompt_fields) or ""
    resp_txt = project_record_text(record, fields=cfg.response_fields) or ""
    if not resp_txt:
        return "", ""
    prefix = (prompt_txt + cfg.separator) if prompt_txt else ""
    full = prefix + resp_txt
    if cfg.window_chars is None and cfg.max_input_chars > 0 and len(full) > cfg.max_input_chars:
        if len(prefix) >= cfg.max_input_chars:
            keep_resp = min(len(resp_txt), max(1, cfg.max_input_chars // 2))
            keep_pref = cfg.max_input_chars - keep_resp
            prefix = prefix[-keep_pref:] if keep_pref > 0 else ""
            full = prefix + resp_txt[:keep_resp]
        else:
            full = full[: cfg.max_input_chars]
    return full, prefix


class SequenceStrategy:
    """Score full projected sequence perplexity."""

    def prepare(self, record: DatasetRecord, cfg: LogpConfig) -> tuple[str, str]:
        return clip_sequence(project_record_text(record, fields=cfg.fields) or "", cfg), ""

    def score_one(self, transport: CompletionsLogpClient, item: WorkItem) -> RawMetrics:
        if not item.primary:
            raise DataError("empty_input", "No scoreable text projected for sample", item.location)
        lp, tok = transport.score_sequence(item.primary, start_char_offset=0, location=item.location)
        return RawMetrics(total_logp=lp, token_count=tok)

    def score_batch(self, transport: CompletionsLogpClient, items: Sequence[WorkItem]) -> list[RawMetrics]:
        parsed = transport.fetch_batch([it.primary for it in items], items[0].location)
        return [
            RawMetrics(*summarize_logprobs(lps, offs, start_char_offset=0))
            for lps, offs in parsed
        ]


class ConditionalStrategy:
    """Score assistant response log-probability conditioned on prompt: ``log P(A|Q)``."""

    def prepare(self, record: DatasetRecord, cfg: LogpConfig) -> tuple[str, str]:
        return _prepare_prompt_response(record, cfg)

    def score_one(self, transport: CompletionsLogpClient, item: WorkItem) -> RawMetrics:
        if not item.primary:
            raise DataError("empty_input", "No scoreable text projected for sample", item.location)
        lp, tok = transport.score_sequence(
            item.primary, start_char_offset=len(item.prefix), location=item.location
        )
        return RawMetrics(total_logp=lp, token_count=tok)

    def score_batch(self, transport: CompletionsLogpClient, items: Sequence[WorkItem]) -> list[RawMetrics]:
        parsed = transport.fetch_batch([it.primary for it in items], items[0].location)
        need_prefix: list[tuple[int, str]] = []
        raw: list[tuple[float, int] | None] = [None] * len(items)
        for pos, (it, (lps, offs)) in enumerate(zip(items, parsed)):
            start_off = len(it.prefix)
            if start_off > 0 and offs is None:
                need_prefix.append((pos, it.primary[:start_off]))
            else:
                raw[pos] = summarize_logprobs(lps, offs, start_char_offset=start_off)
        if need_prefix:
            pref_parsed = transport.fetch_batch([p for _, p in need_prefix], items[0].location)
            for (pos, _), (pref_lps, _) in zip(need_prefix, pref_parsed):
                full_lp, full_tok = summarize_logprobs(parsed[pos][0])
                pref_lp, pref_tok = summarize_logprobs(pref_lps)
                raw[pos] = (full_lp - pref_lp, max(0, full_tok - pref_tok))
        return [RawMetrics(total_logp=pair[0], token_count=pair[1]) for pair in raw if pair is not None]


class IfdStrategy:
    """Score Instruction-Following Difficulty: ``IFD = PPL(A|Q) / PPL(A)``."""

    def __init__(self) -> None:
        self._cond = ConditionalStrategy()

    def prepare(self, record: DatasetRecord, cfg: LogpConfig) -> tuple[str, str]:
        return _prepare_prompt_response(record, cfg)

    def _combine(self, cond: RawMetrics, u_lp: float, u_tok: int, location: str) -> RawMetrics:
        if u_tok <= 0 or cond.token_count <= 0:
            raise DataError("logp_response", "Empty token count for IFD computation", location)
        uncond_ppl = compute_ppl(-u_lp / u_tok)
        cond_ppl = compute_ppl(-cond.total_logp / cond.token_count)
        return RawMetrics(
            total_logp=cond.total_logp,
            token_count=cond.token_count,
            uncond_ppl=uncond_ppl,
            ifd=cond_ppl / max(1e-8, uncond_ppl),
        )

    def score_one(self, transport: CompletionsLogpClient, item: WorkItem) -> RawMetrics:
        cond = self._cond.score_one(transport, item)
        resp_only = item.primary[len(item.prefix) :]
        u_lp, u_tok = transport.score_sequence(resp_only, start_char_offset=0, location=item.location)
        return self._combine(cond, u_lp, u_tok, item.location)

    def score_batch(self, transport: CompletionsLogpClient, items: Sequence[WorkItem]) -> list[RawMetrics]:
        cond_list = self._cond.score_batch(transport, items)
        resp_prompts = [it.primary[len(it.prefix) :] for it in items]
        unique_resps: list[str] = []
        resp_to_idx: dict[str, int] = {}
        for rp in resp_prompts:
            if rp not in resp_to_idx:
                resp_to_idx[rp] = len(unique_resps)
                unique_resps.append(rp)
        uncond_parsed = transport.fetch_batch(unique_resps, items[0].location)
        uncond_summary = [summarize_logprobs(u_lps, u_offs, start_char_offset=0) for u_lps, u_offs in uncond_parsed]
        out: list[RawMetrics] = []
        for it, cond, rp in zip(items, cond_list, resp_prompts):
            u_lp, u_tok = uncond_summary[resp_to_idx[rp]]
            out.append(self._combine(cond, u_lp, u_tok, it.location))
        return out


STRATEGIES: dict[str, Callable[[], LogpStrategy]] = {
    "sequence": SequenceStrategy,
    "conditional": ConditionalStrategy,
    "ifd": IfdStrategy,
}

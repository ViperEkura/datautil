"""Lightweight plugin registry and loader for optional datautil extensions.

Plugins can be resolved in four ways without adding heavy core dependencies:
1. Built-in lazy factories registered in ``_REGISTRY`` (e.g. ``bge-m3``).
2. Python package entry points under ``datautil.<kind>`` (e.g. ``datautil.embedding``,
   ``datautil.scorer``, ``datautil.resolver``, ``datautil.score_plugin``,
   ``datautil.synth_strategy``, ``datautil.synth_filler``).
3. Explicit dotted import paths in YAML configs (``package.module:ObjectName``).
4. Standalone Python script paths (``path/to/plugin.py:ObjectName``).
"""

from __future__ import annotations

import hashlib
import importlib
from importlib.metadata import entry_points
import importlib.util
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from datautil.common.errors import DataError

PLUGIN_GROUPS: dict[str, str] = {
    "embedding": "datautil.embedding",
    "scorer": "datautil.scorer",
    "resolver": "datautil.resolver",
    "score_plugin": "datautil.score_plugin",
    "synth_strategy": "datautil.synth_strategy",
    "synth_filler": "datautil.synth_filler",
    "synth_verifier": "datautil.synth_verifier",
}

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {
    kind: {} for kind in PLUGIN_GROUPS
}

_LAZY_REGISTRY: dict[str, dict[str, str]] = {
    "embedding": {},
    "scorer": {
        "openai-judge": "datautil.conversation.judge:OpenAIJudgeScorer",
        "llm-judge": "datautil.conversation.judge:OpenAIJudgeScorer",
        "openai-logp": "datautil.conversation.logp:OpenAILogpScorer",
        "logp": "datautil.conversation.logp:OpenAILogpScorer",
        "openai-ppl": "datautil.conversation.logp:OpenAILogpScorer",
    },
    "resolver": {},
    "score_plugin": {},
    "synth_strategy": {
        "self_instruct": "datautil.conversation.synth.strategies:SelfInstructStrategy",
        "evol_instruct": "datautil.conversation.synth.strategies:EvolInstructStrategy",
        "persona_instruct": "datautil.conversation.synth.strategies:PersonaInstructStrategy",
        "doc_to_qa": "datautil.conversation.synth.strategies:DocToQaStrategy",
        "seed_passthrough": "datautil.conversation.synth.verifiable_strategies:SeedPassthroughStrategy",
        "verifiable_if": "datautil.conversation.synth.verifiable_strategies:VerifiableIFStrategy",
    },
    "synth_filler": {
        "tool_fill": "datautil.conversation.synth.fillers:ToolFillFiller",
        "interactive": "datautil.conversation.synth.fillers:InteractiveToolFiller",
    },
    "synth_verifier": {
        "hygiene": "datautil.conversation.synth.verifiers:HygieneVerifier",
        "code_lint": "datautil.conversation.synth.verifiers:CodeLintVerifier",
        "constraints": "datautil.conversation.synth.verifiers:ConstraintsVerifier",
        "thinking_bounds": "datautil.conversation.synth.verifiers:ThinkingBoundsVerifier",
        "tool_schema": "datautil.conversation.synth.verifiers:ToolSchemaVerifier",
    },
}


def register_plugin(
    kind: str, name: str, factory: Callable[..., Any]
) -> None:
    """Register a plugin factory for ``kind`` under ``name``."""
    if kind not in PLUGIN_GROUPS:
        raise DataError(
            "invalid_plugin_kind",
            f"Unsupported plugin kind {kind!r}; expected one of {sorted(PLUGIN_GROUPS)}",
        )
    _REGISTRY[kind][name] = factory


def register_lazy_plugin(kind: str, name: str, dotted_spec: str) -> None:
    """Register a lazily imported ``module:Attr`` plugin spec without import-time side effects."""
    if kind not in PLUGIN_GROUPS:
        raise DataError(
            "invalid_plugin_kind",
            f"Unsupported plugin kind {kind!r}; expected one of {sorted(PLUGIN_GROUPS)}",
        )
    _LAZY_REGISTRY[kind][name] = dotted_spec


def list_plugins(kind: str) -> list[str]:
    """List available plugin names from eager registry, lazy registry, and entry points."""
    if kind not in PLUGIN_GROUPS:
        raise DataError(
            "invalid_plugin_kind",
            f"Unsupported plugin kind {kind!r}; expected one of {sorted(PLUGIN_GROUPS)}",
        )
    names = set(_REGISTRY[kind].keys()) | set(_LAZY_REGISTRY[kind].keys())
    group = PLUGIN_GROUPS[kind]
    eps = entry_points()
    selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
    for ep in selected:
        names.add(ep.name)
    return sorted(names)


def resolve_script_spec_path(spec: str, base_dir: Path) -> str:
    """Resolve a relative ``.py`` plugin script path against ``base_dir``."""
    raw = spec.strip()
    file_part, sep, attr_part = raw.rpartition(":") if ".py:" in raw else (raw, "", "")
    if not file_part.strip().endswith(".py"):
        return spec
    p = Path(file_part.strip())
    resolved = p if p.is_absolute() else (base_dir / p).resolve()
    return f"{resolved}:{attr_part}" if sep else str(resolved)


def _extract_attr(mod: Any, attr: str, source: str) -> Any:
    obj = mod
    for part in attr.split("."):
        if not hasattr(obj, part):
            raise DataError(
                "plugin_import_error",
                f"Plugin attribute {attr!r} not found in {source}",
            )
        obj = getattr(obj, part)
    return obj


def _load_dotted(spec: str) -> Any:
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise DataError(
            "invalid_plugin_spec",
            f"Dotted plugin spec must look like 'module.path:ObjectName', got {spec!r}",
        )
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        raise DataError(
            "plugin_import_error",
            f"Could not import plugin module {module_name!r}: {exc}",
        ) from exc
    return _extract_attr(mod, attr, f"module {module_name!r}")


def _load_script_object(spec: str, *, default_attr: str | None = None) -> Any:
    raw = spec.strip()
    if ".py:" in raw:
        file_part, _, attr = raw.rpartition(":")
    else:
        file_part, attr = raw, (default_attr or "")
    attr = attr.strip()
    if not attr:
        raise DataError(
            "invalid_plugin_spec",
            f"Script plugin spec must look like 'path/to/plugin.py:ObjectName', got {spec!r}",
        )
    script_path = Path(file_part.strip())
    if not script_path.is_file():
        raise DataError("plugin_import_error", f"Plugin script not found: {script_path}")
    mod_id = "_datautil_plugin_" + hashlib.sha256(str(script_path.resolve()).encode("utf-8")).hexdigest()[:12]
    mod_spec = importlib.util.spec_from_file_location(mod_id, script_path)
    if mod_spec is None or mod_spec.loader is None:
        raise DataError("plugin_import_error", f"Could not load plugin script: {script_path}")
    mod = importlib.util.module_from_spec(mod_spec)
    try:
        mod_spec.loader.exec_module(mod)
    except Exception as exc:
        raise DataError("plugin_import_error", f"Error importing plugin script {script_path}: {exc}") from exc
    return _extract_attr(mod, attr, str(script_path))


def resolve_plugin_factory(
    kind: str,
    spec: str,
    *,
    default_script_attr: str | None = None,
) -> Any:
    """Resolve a plugin factory/class/callable without instantiating it."""
    if kind not in PLUGIN_GROUPS:
        raise DataError(
            "invalid_plugin_kind",
            f"Unsupported plugin kind {kind!r}; expected one of {sorted(PLUGIN_GROUPS)}",
        )
    if not isinstance(spec, str) or not spec.strip():
        raise DataError("invalid_plugin_spec", "Plugin spec must be a nonempty string")

    raw = spec.strip()
    if ".py:" in raw or raw.endswith(".py"):
        return _load_script_object(raw, default_attr=default_script_attr)
    if ":" in raw:
        return _load_dotted(raw)

    factory: Any = _REGISTRY[kind].get(raw)
    if factory is None and raw in _LAZY_REGISTRY[kind]:
        factory = _load_dotted(_LAZY_REGISTRY[kind][raw])
        _REGISTRY[kind][raw] = factory
    if factory is None:
        group = PLUGIN_GROUPS[kind]
        eps = entry_points()
        selected = (
            eps.select(group=group, name=raw)
            if hasattr(eps, "select")
            else [ep for ep in eps.get(group, []) if ep.name == raw]
        )
        for ep in selected:
            factory = ep.load()
            break

    if factory is None:
        avail = list_plugins(kind)
        raise DataError(
            "unknown_plugin",
            f"Unknown {kind} plugin {spec!r}; available={avail}, 'script.py:Obj', or 'module:Obj'",
        )
    return factory


def load_plugin(kind: str, spec: str, **kwargs: Any) -> Any:
    """Resolve and instantiate a plugin by registered name, entry point, script, or dotted path."""
    factory = resolve_plugin_factory(kind, spec)
    return factory(**kwargs) if callable(factory) else factory


class SentenceTransformerEmbeddingBackend:
    """Lazy SentenceTransformer / BGE-M3 embedding backend (optional [semantic] extra)."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.normalize_embeddings = bool(normalize_embeddings)
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            st = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise DataError(
                "missing_optional_dependency",
                "Backend 'bge-m3' / 'sentence-transformers' requires optional [semantic] extras: "
                "pip install -e '.[semantic]'",
            ) from exc
        kwargs: dict[str, Any] = {}
        if self.device:
            kwargs["device"] = self.device
        self._model = st.SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_model()
        vecs = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def _bge_m3_factory(**kwargs: Any) -> SentenceTransformerEmbeddingBackend:
    kwargs.setdefault("model_name", "BAAI/bge-m3")
    return SentenceTransformerEmbeddingBackend(**kwargs)


register_plugin("embedding", "bge-m3", _bge_m3_factory)
register_plugin("embedding", "sentence-transformers", SentenceTransformerEmbeddingBackend)

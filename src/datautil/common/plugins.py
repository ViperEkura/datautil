"""Lightweight plugin registry and loader for optional datautil extensions.

Plugins can be resolved in three ways without adding heavy core dependencies:
1. Built-in lazy factories registered in ``_REGISTRY`` (e.g. ``bge-m3``).
2. Python package entry points under ``datautil.<kind>`` (e.g. ``datautil.embedding``,
   ``datautil.scorer``, ``datautil.resolver``).
3. Explicit dotted import paths in YAML configs (``package.module:ClassName``).
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Any, Callable, Sequence

import numpy as np

from datautil.common.errors import DataError

PLUGIN_GROUPS: dict[str, str] = {
    "embedding": "datautil.embedding",
    "scorer": "datautil.scorer",
    "resolver": "datautil.resolver",
}

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {
    kind: {} for kind in PLUGIN_GROUPS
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


def list_plugins(kind: str) -> list[str]:
    """List available plugin names from both the local registry and entry points."""
    if kind not in PLUGIN_GROUPS:
        raise DataError(
            "invalid_plugin_kind",
            f"Unsupported plugin kind {kind!r}; expected one of {sorted(PLUGIN_GROUPS)}",
        )
    names = set(_REGISTRY[kind].keys())
    group = PLUGIN_GROUPS[kind]
    eps = entry_points()
    selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
    for ep in selected:
        names.add(ep.name)
    return sorted(names)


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
    obj = mod
    for part in attr.split("."):
        if not hasattr(obj, part):
            raise DataError(
                "plugin_import_error",
                f"Plugin attribute {attr!r} not found in module {module_name!r}",
            )
        obj = getattr(obj, part)
    return obj


def load_plugin(kind: str, spec: str, **kwargs: Any) -> Any:
    """Resolve and instantiate a plugin by registered name, entry point, or dotted path."""
    if kind not in PLUGIN_GROUPS:
        raise DataError(
            "invalid_plugin_kind",
            f"Unsupported plugin kind {kind!r}; expected one of {sorted(PLUGIN_GROUPS)}",
        )
    if not isinstance(spec, str) or not spec.strip():
        raise DataError("invalid_plugin_spec", "Plugin spec must be a nonempty string")

    factory: Callable[..., Any] | None = None
    if ":" in spec:
        factory = _load_dotted(spec)
    elif spec in _REGISTRY[kind]:
        factory = _REGISTRY[kind][spec]
    else:
        group = PLUGIN_GROUPS[kind]
        eps = entry_points()
        selected = (
            eps.select(group=group, name=spec)
            if hasattr(eps, "select")
            else [ep for ep in eps.get(group, []) if ep.name == spec]
        )
        for ep in selected:
            factory = ep.load()
            break

    if factory is None:
        avail = list_plugins(kind)
        raise DataError(
            "unknown_plugin",
            f"Unknown {kind} plugin {spec!r}; available={avail} or pass 'module:Class'",
        )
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

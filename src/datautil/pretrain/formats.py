"""Document record mappings without file storage dependencies."""

import hashlib
import json
import re
from typing import Any, Dict, Optional, Tuple

from datautil.common.errors import DataError
from datautil.common.paths import (
    build_path_tree,
    check_no_overlap,
    get_parts,
    omit_tree,
    set_parts,
    split_path,
)
from datautil.pretrain.model import DocumentRecord


def validate_fields(fields: Any, location: str) -> dict[str, Any]:
    if not isinstance(fields, dict) or set(fields) - {
        "id",
        "text",
        "metadata",
        "preserve_extra",
    }:
        raise DataError(
            "invalid_document_mapping",
            "fields must map id, text, metadata, or preserve_extra",
            location,
        )
    if not isinstance(fields.get("text"), str) or not fields["text"]:
        raise DataError(
            "invalid_document_mapping", "fields.text must be a field path", location
        )
    if "id" in fields and (not isinstance(fields["id"], str) or not fields["id"]):
        raise DataError(
            "invalid_document_mapping", "fields.id must be a field path", location
        )
    if "preserve_extra" in fields and type(fields["preserve_extra"]) is not bool:
        raise DataError(
            "invalid_document_mapping", "preserve_extra must be boolean", location
        )
    metadata = fields.get("metadata", {})
    if not isinstance(metadata, dict) or any(
        not isinstance(key, str) or not key or not isinstance(value, str) or not value
        for key, value in metadata.items()
    ):
        raise DataError(
            "invalid_document_mapping",
            "fields.metadata must map names to field paths",
            location,
        )
    paths = [fields["text"], fields.get("id", "id"), *metadata.values()]
    for path in paths:
        split_path(path, "invalid_document_mapping", location)
    check_no_overlap(
        paths,
        "invalid_document_mapping",
        "Document field paths must not overlap",
        location,
    )
    return fields


class DocumentFormatAdapter:
    name = "document"
    record_kind = "document"
    layout = "document"
    storage_hint = None

    def __init__(
        self,
        fields: Optional[Dict[str, Any]] = None,
        source: str = "document",
        name: str = "document",
    ) -> None:
        self.fields = validate_fields(
            fields if fields is not None else {"id": "id", "text": "text"}, name
        )
        self.source = source
        self.name = name
        self._text_parts = split_path(
            self.fields["text"], "invalid_document_mapping", name
        )
        self._id_parts = split_path(
            self.fields.get("id", "id"), "invalid_document_mapping", name
        )
        self._preserve_extra: bool = self.fields.get("preserve_extra", True)
        self._meta_items: Tuple[Tuple[str, Tuple[str, ...]], ...] = tuple(
            (key, split_path(path, "invalid_document_mapping", name))
            for key, path in self.fields.get("metadata", {}).items()
        )
        self._omit_tree = build_path_tree(
            [self._text_parts, self._id_parts, *(parts for _, parts in self._meta_items)]
        )

    def matches(self, raw: Any) -> bool:
        return isinstance(raw, dict) and isinstance(
            get_parts(raw, self._text_parts), str
        )

    def parse(self, raw: Any, location: str) -> DocumentRecord:
        if not isinstance(raw, dict):
            raise DataError("invalid_document", "Expected a document object", location)
        text = get_parts(raw, self._text_parts)
        if not isinstance(text, str):
            raise DataError(
                "invalid_document",
                f"Expected text at {self.fields['text']}",
                location,
            )
        record_id = get_parts(raw, self._id_parts)
        if record_id is None:
            record_id = hashlib.sha256(f"{self.source}:{location}".encode()).hexdigest()[
                :24
            ]
        if not isinstance(record_id, (str, int)) or not str(record_id):
            raise DataError(
                "invalid_document",
                "Document ID must be a nonempty string or integer",
                location,
            )
        if self._preserve_extra:
            metadata = omit_tree(raw, self._omit_tree, prune_empty=False)
        else:
            metadata = {}
        for key, parts in self._meta_items:
            value = get_parts(raw, parts)
            if value is not None:
                metadata[key] = value
        nested = metadata.pop("metadata", None)
        if nested is not None:
            if not isinstance(nested, dict):
                raise DataError(
                    "invalid_document", "metadata must be an object", location
                )
            metadata.update(nested)
        encoded = metadata.pop("metadata_json", None)
        if encoded is not None:
            try:
                decoded = json.loads(encoded)
            except (TypeError, ValueError) as exc:
                raise DataError(
                    "invalid_document",
                    "metadata_json must contain a JSON object",
                    location,
                ) from exc
            if not isinstance(decoded, dict):
                raise DataError(
                    "invalid_document",
                    "metadata_json must contain a JSON object",
                    location,
                )
            metadata.update(decoded)
        return DocumentRecord(str(record_id), text, location, metadata, self.name)

    def serialize(self, record: DocumentRecord) -> Dict[str, Any]:
        return {
            "id": record.record_id,
            "text": record.text,
            "metadata": record.metadata,
        }


class YamlDocumentAdapter:
    record_kind = "document"
    layout = "document"

    def __init__(self, config: Dict[str, Any], path: str) -> None:
        if (
            type(config.get("version")) is not int
            or config["version"] != 1
            or config.get("layout") != "document"
            or set(config) - {"version", "name", "layout", "fields", "container"}
        ):
            raise DataError(
                "invalid_profile",
                "Document profile needs version, name, layout, and fields",
                path,
            )
        self.name = config.get("name")
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[a-z][a-z0-9-]*", self.name
        ):
            raise DataError("invalid_profile", "Invalid document profile name", path)
        if not isinstance(config.get("fields"), dict):
            raise DataError(
                "invalid_profile", "Document fields must be a mapping", path
            )
        self.codec = DocumentFormatAdapter(config["fields"], self.name, self.name)
        self.fields = self.codec.fields
        hint = config.get("container")
        if hint is not None and (
            not isinstance(hint, str)
            or hint not in {"json", "jsonl", "parquet", "JSONEachRow"}
        ):
            raise DataError("invalid_profile", "Invalid legacy container hint", path)
        self.storage_hint = "jsonl" if hint == "JSONEachRow" else hint
        self._id_path = self.fields.get("id", "id")
        self._id_parts = self.codec._id_parts
        self._text_path = self.fields["text"]
        self._text_parts = self.codec._text_parts
        self._mapped_keys = set(self.fields.get("metadata", {}))
        self._meta_items = tuple(
            (key, path_str, split_path(path_str, "invalid_document_mapping", path))
            for key, path_str in self.fields.get("metadata", {}).items()
        )

    def matches(self, raw: Any) -> bool:
        return self.codec.matches(raw)

    def parse(self, raw: Any, location: str) -> DocumentRecord:
        return self.codec.parse(raw, location)

    def serialize(self, record: DocumentRecord) -> Dict[str, Any]:
        mapped = self._mapped_keys
        output = {
            key: value for key, value in record.metadata.items() if key not in mapped
        }
        set_parts(
            output,
            self._id_parts,
            record.record_id,
            path=self._id_path,
            container_error_code="metadata_conflict",
            conflict_error_code="metadata_conflict",
            copy_on_write=True,
        )
        set_parts(
            output,
            self._text_parts,
            record.text,
            path=self._text_path,
            container_error_code="metadata_conflict",
            conflict_error_code="metadata_conflict",
            copy_on_write=True,
        )
        for key, path_str, parts in self._meta_items:
            if key in record.metadata:
                set_parts(
                    output,
                    parts,
                    record.metadata[key],
                    path=path_str,
                    container_error_code="metadata_conflict",
                    conflict_error_code="metadata_conflict",
                    copy_on_write=True,
                )
        return output

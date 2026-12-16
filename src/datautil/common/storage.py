"""Raw row storage, independent of conversation and document formats."""

import json
import math
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, ContextManager, Dict, Iterator, List, Optional, Protocol, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from datautil.common.errors import DataError
from datautil.common.textio import RecordWriter, _iter_json_array

_SHAPE_KEY = b"datautil.shape_column"
_VERSION_KEY = b"datautil.shape_version"
_BATCH_SIZE = 2048
_SHAPE_CACHE_LIMIT = 4096
_SCALAR_JSON = {
    type(None): '"n"',
    bool: '"b"',
    int: '"i"',
    float: '"f"',
    str: '"s"',
}


class RowWriter(Protocol):
    def write(self, value: Any) -> None: ...


class StorageBackend(Protocol):
    name: str

    def read(self, path: str, errors: str = "raise") -> Iterator[Tuple[str, Any]]: ...

    def writer(self, path: str) -> ContextManager[RowWriter]: ...


def storage_for(path: str, requested: str = "auto", hint: Optional[str] = None) -> str:
    if not isinstance(requested, str) or (
        hint is not None and not isinstance(hint, str)
    ):
        raise DataError("unknown_storage", "Storage backend must be a name", path)
    # Explicit choices always win. Parquet extensions override legacy text hints.
    selected = requested
    if selected == "auto":
        selected = "parquet" if path.lower().endswith(".parquet") else (hint or "auto")
    if selected == "auto":
        selected = (
            "jsonl"
            if path == "-" or path.lower().endswith((".jsonl", ".ndjson"))
            else "json"
        )
    if selected not in STORAGE_BACKENDS:
        raise DataError(
            "unknown_storage", "Unknown storage backend: " + str(selected), path
        )
    return selected


@contextmanager
def _atomic_target(path: str) -> Iterator[str]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix="." + target.name + ".", suffix=".tmp", dir=target.parent
    )
    os.close(fd)
    try:
        yield temporary
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class TextStorageBackend:
    def __init__(self, name: str) -> None:
        self.name = name

    def read(self, path: str, errors: str = "raise") -> Iterator[Tuple[str, Any]]:
        stream = (
            sys.stdin
            if path == "-"
            else open(path, "r", encoding="utf-8-sig", newline="")
        )
        try:
            if self.name == "jsonl":
                loads = json.loads
                for number, line in enumerate(stream, 1):
                    if line[0] != "{" and not line.strip():
                        continue
                    try:
                        value = loads(line)
                    except json.JSONDecodeError as exc:
                        value = DataError("invalid_json", str(exc), f"{path}:{number}")
                        if errors != "yield":
                            raise value from exc
                    yield f"{path}:{number}", value
            else:
                for number, item in _iter_json_array(stream):
                    yield f"{path}#record-{number}", item
        finally:
            if path != "-":
                stream.close()

    @contextmanager
    def writer(self, path: str) -> Iterator[RowWriter]:
        if path == "-":
            writer = RecordWriter(sys.stdout, self.name)
            yield writer
            writer.finish()
            return
        with _atomic_target(path) as temporary:
            with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
                writer = RecordWriter(stream, self.name)
                yield writer
                writer.finish()
                stream.flush()
                os.fsync(stream.fileno())


def _shape(value: Any) -> Any:
    t = type(value)
    if t is dict:
        return {key: _shape(child) for key, child in value.items()}
    if t is list:
        return [_shape(child) for child in value]
    if isinstance(value, dict):
        return {key: _shape(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_shape(child) for child in value]
    return {type(None): "n", bool: "b", int: "i", float: "f", str: "s"}.get(t, "v")


def _encode_shape_json(value: Any, key_cache: Dict[str, str]) -> Tuple[str, bool]:
    """Encode record shape directly to JSON and report if any non-JSON value appears."""
    t = type(value)
    scalar = _SCALAR_JSON.get(t)
    if scalar is not None:
        return scalar, False
    if t is dict:
        if not value:
            return "{}", False
        opaque = False
        parts: List[str] = []
        append = parts.append
        for key, child in value.items():
            if type(key) is not str:
                opaque = True
            k_json = key_cache.get(key)
            if k_json is None:
                k_json = json.dumps(key, ensure_ascii=False)
                if len(key_cache) < _SHAPE_CACHE_LIMIT:
                    key_cache[key] = k_json
            c_json, c_opaque = _encode_shape_json(child, key_cache)
            if c_opaque:
                opaque = True
            append(k_json + ":" + c_json)
        return "{" + ",".join(parts) + "}", opaque
    if t is list:
        if not value:
            return "[]", False
        opaque = False
        parts = []
        append = parts.append
        for child in value:
            c_json, c_opaque = _encode_shape_json(child, key_cache)
            if c_opaque:
                opaque = True
            append(c_json)
        return "[" + ",".join(parts) + "]", opaque
    if isinstance(value, dict):
        return json.dumps(_shape(value), ensure_ascii=False, separators=(",", ":")), True
    if isinstance(value, list):
        return json.dumps(_shape(value), ensure_ascii=False, separators=(",", ":")), True
    return '"v"', True


def _restore(value: Any, shape: Any) -> Any:
    shape_type = type(shape)
    if shape_type is str:
        if shape == "s":
            if not isinstance(value, str):
                raise ValueError("Invalid string shape")
            return value
        if shape == "n":
            if value is not None:
                raise ValueError("Invalid null shape")
            return None
        if shape == "i":
            val_type = type(value)
            if val_type is int:
                return value
            if val_type is float:
                converted = int(value)
                if converted != value:
                    raise ValueError("Invalid integer shape")
                return converted
            raise ValueError("Invalid integer shape")
        if shape == "b":
            if type(value) is not bool:
                raise ValueError("Invalid boolean shape")
            return value
        if shape == "f":
            val_type = type(value)
            if val_type is float:
                return value
            if val_type is int:
                return float(value)
            raise ValueError("Invalid float shape")
        if shape == "v":
            return value
        raise ValueError("Unknown scalar shape")
    if shape_type is dict:
        if value is None and not shape:
            return {}
        if type(value) is not dict and not isinstance(value, dict):
            raise ValueError("Invalid object shape")
        try:
            return {key: _restore(value[key], child) for key, child in shape.items()}
        except KeyError as exc:
            raise ValueError("Invalid object shape") from exc
    if shape_type is list:
        if (type(value) is not list and not isinstance(value, list)) or len(value) != len(
            shape
        ):
            raise ValueError("Invalid array shape")
        return [_restore(child, entry) for child, entry in zip(value, shape)]
    raise ValueError("Unknown scalar shape")


def _equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float) and math.isnan(left):
        return math.isnan(right)
    return left == right


def _column_name(schema: pa.Schema) -> str:
    name = "_datautil_shape"
    while name in schema.names:
        name += "_"
    return name


def _parquet_type(kind: pa.DataType) -> pa.DataType:
    if pa.types.is_struct(kind):
        return (
            pa.struct(
                [pa.field(field.name, _parquet_type(field.type)) for field in kind]
            )
            if len(kind)
            else pa.null()
        )
    if pa.types.is_list(kind):
        return pa.list_(_parquet_type(kind.value_type))
    if pa.types.is_large_list(kind):
        return pa.large_list(_parquet_type(kind.value_type))
    return kind


def _physical(value: Any, kind: pa.DataType) -> Any:
    if value is None or pa.types.is_null(kind):
        return None
    if pa.types.is_struct(kind):
        return {
            field.name: _physical(value.get(field.name), field.type) for field in kind
        }
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return [_physical(child, kind.value_type) for child in value]
    return value


def _has_empty_struct(kind: pa.DataType) -> bool:
    if pa.types.is_struct(kind):
        if not len(kind):
            return True
        return any(_has_empty_struct(field.type) for field in kind)
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return _has_empty_struct(kind.value_type)
    return False


def _align_table_columnar(
    table: pa.Table,
    stage_column: str,
    target_schema: pa.Schema,
    shape_column: str,
) -> Optional[pa.Table]:
    """Align a validated batch to ``target_schema`` in Arrow without Python roundtrip.

    Returns ``None`` when nested struct evolution, empty-struct coercion, or
    scalar widening (e.g. int64 -> double) requires per-row verification.
    """
    existing = {
        field.name: (index, field.type)
        for index, field in enumerate(table.schema)
        if field.name != stage_column
    }
    target_names = {
        field.name for field in target_schema if field.name != shape_column
    }
    if not existing.keys() <= target_names:
        return None

    # Fast exact-match path: zero-copy reuse of all columns.
    if len(existing) == len(target_names):
        same = True
        for field in target_schema:
            if field.name == shape_column:
                continue
            _, src_type = existing[field.name]
            if src_type != field.type:
                same = False
                break
        if same:
            arrays = [
                table.column(stage_column)
                if field.name == shape_column
                else table.column(field.name)
                for field in target_schema
            ]
            return pa.Table.from_arrays(arrays, schema=target_schema)

    # Top-level null padding / null-to-concrete upgrade path.
    arrays = []
    num_rows = table.num_rows
    for field in target_schema:
        if field.name == shape_column:
            arrays.append(table.column(stage_column))
            continue
        found = existing.get(field.name)
        if found is None:
            arrays.append(pa.nulls(num_rows, type=field.type))
            continue
        _, src_type = found
        if src_type == field.type:
            arrays.append(table.column(field.name))
        elif pa.types.is_null(src_type):
            arrays.append(pa.nulls(num_rows, type=field.type))
        else:
            return None
    return pa.Table.from_arrays(arrays, schema=target_schema)


class ParquetRowWriter:
    """Stage bounded IPC batches to discover a lossless, dataset-wide schema."""

    def __init__(self, target: Any, directory: Optional[str], location: str) -> None:
        self.target = target
        self._directory_arg = directory
        self._tempdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self.directory: Optional[Path] = Path(directory) if directory else None
        self.location = location
        self.rows: List[Dict[str, Any]] = []
        self.schema: Optional[pa.Schema] = None
        self.batches = 0
        self.count = 0
        self._key_cache: Dict[str, str] = {}

    def _stage_dir(self) -> Path:
        if self.directory is None:
            self._tempdir = tempfile.TemporaryDirectory(prefix="datautil-parquet-stage-")
            self.directory = Path(self._tempdir.name)
        return self.directory

    def close(self) -> None:
        if self._tempdir is not None:
            self._tempdir.cleanup()
            self._tempdir = None
            self.directory = None

    def write(self, value: Any) -> None:
        if not isinstance(value, dict):
            raise DataError(
                "invalid_storage_record", "Parquet rows must be objects", self.location
            )
        if len(self.rows) >= _BATCH_SIZE:
            self._flush()
        self.rows.append(value)
        self.count += 1

    def _encode_rows(
        self, rows: List[Dict[str, Any]]
    ) -> Tuple[pa.Table, List[str], bool]:
        # StructArray infers all row fields; Table.from_pylist uses the first row.
        table = pa.Table.from_struct_array(pa.array(rows))
        key_cache = self._key_cache
        shape_jsons: List[str] = []
        append = shape_jsons.append
        has_opaque = False
        for row in rows:
            encoded_shape, row_opaque = _encode_shape_json(row, key_cache)
            append(encoded_shape)
            if row_opaque:
                has_opaque = True
        if has_opaque:
            for original, encoded, shape_json in zip(
                rows, table.to_pylist(), shape_jsons
            ):
                if not _equal(original, _restore(encoded, json.loads(shape_json))):
                    raise DataError(
                        "lossy_storage",
                        "Arrow schema inference would change a record",
                        self.location,
                    )
        return table, shape_jsons, has_opaque

    def _flush(self) -> None:
        if not self.rows:
            return
        try:
            table, shape_jsons, _ = self._encode_rows(self.rows)
            self.schema = (
                table.schema
                if self.schema is None
                else pa.unify_schemas([self.schema, table.schema])
            )
            shape_column = _column_name(table.schema)
            table = table.append_column(
                shape_column,
                pa.array(shape_jsons, type=pa.string()),
            )
            table = table.replace_schema_metadata(
                {_SHAPE_KEY: shape_column.encode(), _VERSION_KEY: b"1"}
            )
            with ipc.new_file(
                str(self._stage_dir() / f"{self.batches}.arrow"), table.schema
            ) as writer:
                writer.write_table(table)
            self.batches += 1
            self.rows.clear()
        except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
            raise DataError(
                "incompatible_storage_schema", str(exc), self.location
            ) from exc

    def _write_fallback_batch(
        self,
        writer: pq.ParquetWriter,
        table: pa.Table,
        stage_column: str,
        schema: pa.Schema,
        shape_column: str,
    ) -> None:
        shape_cache: Dict[str, Any] = {}
        rows = []
        for row in table.to_pylist():
            shape_json = row.pop(stage_column)
            shape = shape_cache.get(shape_json)
            if shape is None:
                shape = json.loads(shape_json)
                if len(shape_cache) < _SHAPE_CACHE_LIMIT:
                    shape_cache[shape_json] = shape
            restored = _restore(row, shape)
            value = {
                field.name: _physical(restored.get(field.name), field.type)
                for field in schema
                if field.name != shape_column
            }
            value[shape_column] = shape_json
            rows.append(value)
        encoded = pa.Table.from_pylist(rows, schema=schema)
        for original, physical in zip(rows, encoded.to_pylist()):
            shape_json = original[shape_column]
            shape = shape_cache.get(shape_json)
            if shape is None:
                shape = json.loads(shape_json)
            if not _equal(_restore(original, shape), _restore(physical, shape)):
                raise DataError(
                    "lossy_storage",
                    "Parquet encoding would change a record",
                    self.location,
                )
        writer.write_table(encoded)

    def finish(self) -> None:
        # Single-batch fast path: write directly to Parquet without IPC disk staging.
        if self.batches == 0:
            try:
                if not self.rows:
                    schema = pa.schema(
                        [pa.field("_datautil_shape", pa.string())]
                    ).with_metadata(
                        {_SHAPE_KEY: b"_datautil_shape", _VERSION_KEY: b"1"}
                    )
                    with pq.ParquetWriter(
                        self.target, schema, compression="snappy"
                    ):
                        return
                table, shape_jsons, _ = self._encode_rows(self.rows)
                raw_schema = table.schema
                phys_fields = [
                    pa.field(field.name, _parquet_type(field.type))
                    for field in raw_schema
                ]
                phys_schema = pa.schema(phys_fields)
                shape_column = _column_name(phys_schema)
                schema = phys_schema.append(
                    pa.field(shape_column, pa.string())
                ).with_metadata(
                    {_SHAPE_KEY: shape_column.encode(), _VERSION_KEY: b"1"}
                )
                with pq.ParquetWriter(
                    self.target, schema, compression="snappy"
                ) as writer:
                    if not any(_has_empty_struct(f.type) for f in raw_schema):
                        out_table = table.append_column(
                            shape_column, pa.array(shape_jsons, type=pa.string())
                        ).replace_schema_metadata(schema.metadata)
                        writer.write_table(out_table)
                    else:
                        stage_column = _column_name(raw_schema)
                        staged = table.append_column(
                            stage_column, pa.array(shape_jsons, type=pa.string())
                        )
                        self._write_fallback_batch(
                            writer, staged, stage_column, schema, shape_column
                        )
                self.rows.clear()
                return
            except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
                raise DataError(
                    "incompatible_storage_schema", str(exc), self.location
                ) from exc

        self._flush()
        schema = pa.schema(
            [
                pa.field(field.name, _parquet_type(field.type))
                for field in (self.schema or pa.schema([]))
            ]
        )
        shape_column = _column_name(schema)
        schema = schema.append(pa.field(shape_column, pa.string())).with_metadata(
            {_SHAPE_KEY: shape_column.encode(), _VERSION_KEY: b"1"}
        )
        try:
            with pq.ParquetWriter(self.target, schema, compression="snappy") as writer:
                stage_dir = self._stage_dir()
                for number in range(self.batches):
                    with pa.memory_map(
                        str(stage_dir / f"{number}.arrow"), "r"
                    ) as stream:
                        table = ipc.open_file(stream).read_all()
                        stage_column = table.schema.metadata[_SHAPE_KEY].decode()
                        aligned = _align_table_columnar(
                            table, stage_column, schema, shape_column
                        )
                        if aligned is not None:
                            writer.write_table(aligned)
                        else:
                            self._write_fallback_batch(
                                writer, table, stage_column, schema, shape_column
                            )
        except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
            raise DataError(
                "incompatible_storage_schema", str(exc), self.location
            ) from exc


class ParquetStorageBackend:
    name = "parquet"

    def read(
        self,
        path: str,
        errors: str = "raise",
        *,
        columns: Optional[List[str]] = None,
    ) -> Iterator[Tuple[str, Any]]:
        temp_ctx = (
            tempfile.TemporaryDirectory(prefix="datautil-parquet-input-")
            if path == "-"
            else nullcontext(None)
        )
        with temp_ctx as directory:
            source = path
            if path == "-":
                source = str(Path(directory) / "stdin.parquet")
                with open(source, "wb") as stream:
                    shutil.copyfileobj(sys.stdin.buffer, stream)
            parquet = None
            try:
                parquet = pq.ParquetFile(source)
                metadata = parquet.schema_arrow.metadata or {}
                shape_column = metadata.get(_SHAPE_KEY)
                if shape_column is not None:
                    if metadata.get(_VERSION_KEY) != b"1":
                        raise ValueError("Unsupported datautil shape version")
                    shape_column = shape_column.decode()
                read_columns = columns
                if read_columns is not None and shape_column is not None:
                    if shape_column not in read_columns:
                        read_columns = [*read_columns, shape_column]
                shape_cache: Dict[str, Any] = {}
                loads = json.loads
                number = 0
                for batch in parquet.iter_batches(
                    batch_size=_BATCH_SIZE, columns=read_columns
                ):
                    if shape_column is None:
                        for raw in batch.to_pylist():
                            number += 1
                            yield f"{path}#row-{number}", raw
                    else:
                        for raw in batch.to_pylist():
                            number += 1
                            shape_json = raw.pop(shape_column)
                            shape = shape_cache.get(shape_json)
                            if shape is None:
                                shape = loads(shape_json)
                                if len(shape_cache) < _SHAPE_CACHE_LIMIT:
                                    shape_cache[shape_json] = shape
                            if columns is not None and isinstance(shape, dict):
                                shape = {k: v for k, v in shape.items() if k in raw}
                            yield f"{path}#row-{number}", _restore(raw, shape)
            except (pa.ArrowException, KeyError, TypeError, ValueError) as exc:
                raise DataError("invalid_parquet", str(exc), path) from exc
            finally:
                if parquet is not None:
                    parquet.close()

    def iter_batches(
        self,
        path: str,
        *,
        columns: Optional[List[str]] = None,
        batch_size: int = _BATCH_SIZE,
    ) -> Iterator[pa.RecordBatch]:
        parquet = None
        try:
            parquet = pq.ParquetFile(path)
            yield from parquet.iter_batches(
                batch_size=batch_size, columns=columns, use_threads=False
            )
        except (pa.ArrowException, ValueError) as exc:
            raise DataError("invalid_parquet", str(exc), path) from exc
        finally:
            if parquet is not None:
                parquet.close()

    @contextmanager
    def writer(self, path: str) -> Iterator[RowWriter]:
        if path == "-":
            writer = ParquetRowWriter(sys.stdout.buffer, None, path)
            try:
                yield writer
                writer.finish()
            finally:
                writer.close()
            return
        with _atomic_target(path) as temporary:
            writer = ParquetRowWriter(temporary, None, path)
            try:
                yield writer
                writer.finish()
            finally:
                writer.close()


STORAGE_BACKENDS: Dict[str, StorageBackend] = {
    "json": TextStorageBackend("json"),
    "jsonl": TextStorageBackend("jsonl"),
    "parquet": ParquetStorageBackend(),
}


def iter_raw(
    path: str, container: str = "auto", errors: str = "raise"
) -> Iterator[Tuple[str, Any]]:
    """Yield raw rows from the selected storage backend."""
    yield from STORAGE_BACKENDS[storage_for(path, container)].read(path, errors)


@contextmanager
def output_writer(path: str, container: str = "auto") -> Iterator[RowWriter]:
    """Open a raw row writer on the selected storage backend."""
    with STORAGE_BACKENDS[storage_for(path, container)].writer(path) as writer:
        yield writer

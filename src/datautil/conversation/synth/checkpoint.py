"""Thread-safe append-only JSONL checkpointing for resumable sft-synth runs."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, TextIO

from datautil.conversation.synth.fillers import GeneratedSample
from datautil.conversation.synth.strategies import TaskSpec


class SynthCheckpoint:
    """Append-only JSONL checkpoint storing proposed tasks and completed samples."""

    def __init__(self, cache_dir: Path, fingerprint: str) -> None:
        self.cache_dir = cache_dir
        self.fingerprint = fingerprint
        self.tasks_path = cache_dir / f"tasks_{fingerprint}.jsonl"
        self.samples_path = cache_dir / f"samples_{fingerprint}.jsonl"
        self.failed_path = cache_dir / f"failed_{fingerprint}.jsonl"
        self._lock = threading.Lock()
        self._tasks_fp: TextIO | None = None
        self._samples_fp: TextIO | None = None
        self._failed_fp: TextIO | None = None

    def clear(self) -> None:
        for path in (self.tasks_path, self.samples_path, self.failed_path):
            if path.exists():
                path.unlink()

    def load_tasks(self) -> list[TaskSpec]:
        if not self.tasks_path.exists():
            return []
        tasks: list[TaskSpec] = []
        seen: set[str] = set()
        for raw_line in self.tasks_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                task = TaskSpec.from_dict(obj)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            if task.task_id not in seen:
                seen.add(task.task_id)
                tasks.append(task)
        return tasks

    def load_samples(self) -> list[GeneratedSample]:
        if not self.samples_path.exists():
            return []
        samples: list[GeneratedSample] = []
        seen: set[str] = set()
        for raw_line in self.samples_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sample = GeneratedSample.from_dict(obj)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            if sample.sample_id not in seen:
                seen.add(sample.sample_id)
                samples.append(sample)
        return samples

    def load_failed_task_ids(self) -> set[str]:
        if not self.failed_path.exists():
            return set()
        failed: set[str] = set()
        for raw_line in self.failed_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tid = str(obj.get("task_id") or "").strip()
                if tid:
                    failed.add(tid)
            except (json.JSONDecodeError, AttributeError):
                continue
        return failed

    def __enter__(self) -> "SynthCheckpoint":
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tasks_fp = self.tasks_path.open("a", encoding="utf-8", newline="\n")
        self._samples_fp = self.samples_path.open("a", encoding="utf-8", newline="\n")
        self._failed_fp = self.failed_path.open("a", encoding="utf-8", newline="\n")
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        for attr in ("_tasks_fp", "_samples_fp", "_failed_fp"):
            fp = getattr(self, attr)
            if fp is not None:
                fp.flush()
                fp.close()
                setattr(self, attr, None)

    def append_task(self, task: TaskSpec) -> None:
        line = json.dumps(task.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            if self._tasks_fp is None:
                raise RuntimeError("SynthCheckpoint must be entered before append_task")
            self._tasks_fp.write(line)
            self._tasks_fp.flush()

    def append_sample(self, sample: GeneratedSample) -> None:
        line = json.dumps(sample.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            if self._samples_fp is None:
                raise RuntimeError("SynthCheckpoint must be entered before append_sample")
            self._samples_fp.write(line)
            self._samples_fp.flush()

    def append_failed_task(self, task_id: str, reason: str) -> None:
        line = json.dumps({"task_id": task_id, "reason": reason[:300]}, ensure_ascii=False) + "\n"
        with self._lock:
            if self._failed_fp is None:
                raise RuntimeError("SynthCheckpoint must be entered before append_failed_task")
            self._failed_fp.write(line)
            self._failed_fp.flush()

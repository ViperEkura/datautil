"""Thread-safe append-only JSONL checkpointing for resumable sft-synth runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from datautil.common.jsonl_store import AppendOnlyJsonlLog
from datautil.conversation.synth.fillers import GeneratedSample
from datautil.conversation.synth.strategies import TaskSpec


class SynthCheckpoint:
    """Append-only JSONL checkpoint storing proposed tasks, completed samples, and failed task IDs."""

    def __init__(
        self,
        cache_dir: Path,
        fingerprint: str,
        *,
        tasks_fingerprint: str | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.fingerprint = fingerprint
        self.tasks_fingerprint = tasks_fingerprint or fingerprint
        self.samples_fingerprint = fingerprint
        self.tasks_path = cache_dir / f"tasks_{self.tasks_fingerprint}.jsonl"
        self.samples_path = cache_dir / f"samples_{self.samples_fingerprint}.jsonl"
        self.failed_path = cache_dir / f"failed_{self.samples_fingerprint}.jsonl"
        self._tasks_log = AppendOnlyJsonlLog(self.tasks_path)
        self._samples_log = AppendOnlyJsonlLog(self.samples_path)
        self._failed_log = AppendOnlyJsonlLog(self.failed_path)

    def clear(self) -> None:
        self._tasks_log.clear()
        self._samples_log.clear()
        self._failed_log.clear()

    def load_tasks(self) -> list[TaskSpec]:
        tasks: list[TaskSpec] = []
        seen: set[str] = set()
        for obj in self._tasks_log.iter_items():
            try:
                task = TaskSpec.from_dict(obj)
            except (KeyError, TypeError, ValueError):
                continue
            if task.task_id not in seen:
                seen.add(task.task_id)
                tasks.append(task)
        return tasks

    def load_samples(self) -> list[GeneratedSample]:
        samples: list[GeneratedSample] = []
        seen: set[str] = set()
        for obj in self._samples_log.iter_items():
            try:
                sample = GeneratedSample.from_dict(obj)
            except (KeyError, TypeError, ValueError):
                continue
            if sample.sample_id not in seen:
                seen.add(sample.sample_id)
                samples.append(sample)
        return samples

    def load_failed_task_ids(self) -> set[str]:
        return {
            tid
            for obj in self._failed_log.iter_items()
            if (tid := str(obj.get("task_id") or "").strip())
        }

    def __enter__(self) -> "SynthCheckpoint":
        self._tasks_log.open_append()
        self._samples_log.open_append()
        self._failed_log.open_append()
        return self

    def __exit__(self, _t: Any, _v: Any, _tb: Any) -> None:
        self._tasks_log.close()
        self._samples_log.close()
        self._failed_log.close()

    def append_task(self, task: TaskSpec) -> None:
        self._tasks_log.append(task.to_dict())

    def append_sample(self, sample: GeneratedSample) -> None:
        self._samples_log.append(sample.to_dict())

    def append_failed_task(self, task_id: str, reason: str) -> None:
        self._failed_log.append({"task_id": task_id, "reason": reason[:300]})

"""Architecture contracts and command orchestration regressions."""

import ast
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from support import DatautilTestCase, write_jsonl

import pyarrow as pa
import pyarrow.parquet as pq

from datautil.application.commands import execute
from datautil.application.datasets import RecordFormats, load_dataset_profiles
from datautil.application.parser import build_parser
from datautil.application.results import CommandSpec
from datautil.cli import main


class ArchitectureTests(DatautilTestCase):
    def test_profiles_are_isolated_between_commands(self):
        first = self.root / "first.yaml"
        second = self.root / "second.yaml"
        for path, name in ((first, "profile-one"), (second, "profile-two")):
            path.write_text(
                f"version: 1\nname: {name}\nlayout: pair\nfields:\n"
                "  prompt: prompt\n  completion: answer\n",
                encoding="utf-8",
            )
        for profile, present, absent in (
            (first, "profile-one", "profile-two"),
            (second, "profile-two", "profile-one"),
        ):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(
                    main(
                        [
                            "convert",
                            "--formats",
                            "--format-config",
                            str(profile),
                        ]
                    ),
                    0,
                )
            names = {item["name"] for item in json.loads(output.getvalue())["formats"]}
            self.assertIn(present, names)
            self.assertNotIn(absent, names)
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["convert", "--formats"]), 0)
        names = {item["name"] for item in json.loads(output.getvalue())["formats"]}
        self.assertNotIn("profile-one", names)
        self.assertNotIn("profile-two", names)

    def test_dispatch_returns_command_result(self):
        source = self.root / "source.jsonl"
        output = self.root / "out.jsonl"
        write_jsonl(
            source, [{"id": "a", "messages": [{"role": "user", "content": "Hi"}]}]
        )
        parsed = build_parser().parse_args(
            ["convert", str(source), "-o", str(output), "--to", "openai-messages"]
        )
        result = execute(CommandSpec(parsed.command, vars(parsed)))
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.summary["written_count"], 1)
        self.assertEqual(result.datasets["output"], str(output))

    def test_pipeline_stops_after_failure(self):
        source = self.root / "bad.jsonl"
        labels = self.root / "labels.jsonl"
        config = self.root / "pipeline.yaml"
        later = self.root / "later.jsonl"
        write_jsonl(
            source, [{"id": "bad", "messages": [{"role": "alien", "content": "Hi"}]}]
        )
        write_jsonl(labels, [{"record_id": "ok", "domain": "test"}])
        config.write_text(
            "steps:\n  - id: first\n    command: label\n"
            "    input: labels.jsonl\n    stats: true\n    by: domain\n"
            "  - id: check\n    command: check\n    only: validate\n    json: true\n"
            "    input: bad.jsonl\n    from: openai-messages\n"
            "  - id: later\n    command: convert\n    input: bad.jsonl\n"
            "    output: later.jsonl\n    from: openai-messages\n"
            "    to: openai-messages\n",
            encoding="utf-8",
        )
        output = io.StringIO()
        with redirect_stderr(io.StringIO()), redirect_stdout(output):
            self.assertEqual(main(["run", str(config)]), 1)
        self.assertIn('"command": "label"', output.getvalue())
        self.assertIn('"command": "check"', output.getvalue())
        self.assertFalse(later.exists())

    def test_dependency_direction(self):
        package = Path(__file__).resolve().parents[1] / "src" / "datautil"
        for domain in ("common", "conversation", "pretrain"):
            for path in (package / domain).glob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        module = node.module or ""
                        self.assertFalse(
                            module == "cli" or module.endswith(".cli"), path
                        )
                        if domain == "common":
                            self.assertFalse(
                                any(
                                    piece in module.split(".")
                                    for piece in ("conversation", "pretrain")
                                ),
                                path,
                            )
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(
                                alias.name == "datautil.cli"
                                or alias.name.startswith("datautil.cli."),
                                path,
                            )
                            if domain == "common":
                                self.assertFalse(
                                    alias.name.startswith(
                                        ("datautil.conversation", "datautil.pretrain")
                                    ),
                                    path,
                                )

    def test_record_formats_is_independent_of_global_contextvar(self):
        profile = self.root / "pair.yaml"
        profile.write_text(
            "version: 1\nname: isolated-pair\nlayout: pair\nfields:\n"
            "  prompt: q\n  completion: a\n",
            encoding="utf-8",
        )
        profiles = load_dataset_profiles([str(profile)])
        formats = RecordFormats(profiles)
        codec = formats.get("isolated-pair")
        self.assertEqual(codec.record_kind, "conversation")
        self.assertEqual(formats.matches({"q": "hi", "a": "hello"}), ["isolated-pair"])

    def test_pretrain_index_command_result_uses_string_dataset_path(self):
        parquet = self.root / "doc.parquet"
        pq.write_table(
            pa.table({"text": ["A valid English document with enough characters to keep."]}),
            parquet,
        )
        manifest = self.root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "status": "downloaded",
                    "files": [
                        {
                            "category": "web2_en",
                            "output_file": parquet.name,
                            "bytes": parquet.stat().st_size,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        out_dir = self.root / "idx"
        parsed = build_parser().parse_args(
            [
                "pretrain",
                "index",
                "--manifest",
                str(manifest),
                "--output",
                str(out_dir),
                "--profile",
                "astrai-100b",
                "--shards",
                "2",
            ]
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = execute(CommandSpec(parsed.command, vars(parsed)))
        self.assertEqual(result.exit_code, 0)
        self.assertIsInstance(result.datasets["output"], str)
    def test_source_files_stay_bounded_and_legacy_modules_are_gone(self):
        package = Path(__file__).resolve().parents[1] / "src" / "datautil"
        files = sorted(package.rglob("*.py"))
        sizes = {path.relative_to(package).as_posix(): len(path.read_text(encoding="utf-8").splitlines()) for path in files}
        self.assertLessEqual(max(sizes.values()), 700, max(sizes, key=sizes.get))
        removals = {
            "application/routing.py",
            "application/commands.py",
            "common/io.py",
            "conversation/transform.py",
            "conversation/contamination.py",
            "conversation/validation.py",
            "pretrain/manifest_pipeline.py",
            "pretrain/manifest_index.py",
        }
        self.assertFalse(removals & set(sizes))
        present = {path.relative_to(package).as_posix() for path in files}
        for name in (
            "pretrain/index.py",
            "pretrain/staged/__init__.py",
            "pretrain/staged/run.py",
            "pretrain/staged/verify.py",
            "pretrain/staged/extract.py",
            "application/operations.py",
            "application/reports.py",
        ):
            self.assertIn(name, present)

    def test_text_api_imports_are_public(self):
        package = Path(__file__).resolve().parents[1] / "src" / "datautil"
        for path in package.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "") == "datautil.conversation.text":
                    self.assertTrue(
                        all(alias.name[0] != "_" for alias in node.names),
                        path,
                    )

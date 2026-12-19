"""Every shipped source dialect round-trips without a checkpoint."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from residual_assembly.compiler import build_plan, compile_program, load_plan


class CompilerTests(unittest.TestCase):
    def test_source_examples(self):
        root = Path(__file__).resolve().parents[1]
        sources = sorted((root / "examples").rglob("*.tq"))
        sources.extend(sorted((root / "tests/fixtures/dialects").glob("*.tq")))
        versions = set()
        with TemporaryDirectory() as tmp:
            for source in sources:
                with self.subTest(source=source.name):
                    versions.add(source.read_text().splitlines()[0])
                    config = compile_program(source)
                    path = Path(tmp) / "roundtrip.tqc"
                    path.write_text(json.dumps(build_plan(config)))
                    self.assertEqual(load_plan(path), config)
        self.assertEqual(versions, {f"TARDIS 0.{v}" for v in range(1, 8)})

    def test_tools_report_the_supported_language_version_without_a_model(self):
        from residual_assembly.language import LANGUAGE_VERSION

        for module in ("residual_assembly.compiler.main", "residual_assembly.runtime.qexec"):
            with self.subTest(module=module):
                command = [sys.executable, "-m", module, "--language-version"]
                result = subprocess.run(command, check=True, text=True, capture_output=True)
                self.assertEqual(result.stdout.strip(), f"Residual Assembly language {LANGUAGE_VERSION}")

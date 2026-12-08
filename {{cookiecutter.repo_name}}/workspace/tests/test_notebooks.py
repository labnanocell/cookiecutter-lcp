"""Every notebook must compile and import only names that exist.

``marimo check`` does not catch a syntax error inside a cell, and neither it nor the unit tests
see a notebook that imports a function that was renamed or removed.
"""

import ast
import importlib
import unittest
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
NOTEBOOKS = sorted([*(ANALYSIS / "templates").glob("*.py"), *(ANALYSIS / "extras").glob("*.py")])


class NotebookTests(unittest.TestCase):
    def test_notebooks_are_found(self):
        self.assertGreaterEqual(len(NOTEBOOKS), 8)

    def test_every_notebook_compiles(self):
        for path in NOTEBOOKS:
            with self.subTest(notebook=path.name):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_every_name_imported_from_the_package_exists(self):
        for path in NOTEBOOKS:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("hca_pipeline")):
                    continue
                module = importlib.import_module(node.module)
                for alias in node.names:
                    with self.subTest(notebook=path.name, name=f"{node.module}.{alias.name}"):
                        if not hasattr(module, alias.name):
                            importlib.import_module(f"{node.module}.{alias.name}")  # a submodule


if __name__ == "__main__":
    unittest.main()

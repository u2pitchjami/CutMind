"""Vérifier le graphe d'import du démarrage sans lancer l'orchestrateur."""

from pathlib import Path
import subprocess
import sys
import unittest


class RuntimeImportsTests(unittest.TestCase):
    def test_startup_imports_with_temporary_configuration(self) -> None:
        script = """
import ast
import os
from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory() as directory:
    config = ast.parse(Path("shared/utils/config.py").read_text())
    for node in ast.walk(config):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or not node.args:
            continue
        key = node.args[0]
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            continue
        if node.func.id == "get_path_required":
            os.environ[key.value] = directory
        elif node.func.id == "get_required":
            os.environ[key.value] = "unused"
    prompts = Path(directory) / "prompts.py"
    prompts.write_text(
        "PROMPTS = {'Chat': 'Extraction fictive'}\\n"
        "CATEGORY_VALIDATION_PROMPT = 'Valider {expected_category}'\\n"
    )
    os.environ["PROMPT_PATH"] = str(prompts)
    os.environ["LOG_FILE_PATH"] = str(Path(directory) / "logs")
    import main
    import shared.models.config_manager
    import orchestrators.master
    from shared.utils.config import PROMPTS
    assert PROMPTS["CATEGORY_VALIDATION_PROMPT"] == "Valider {expected_category}"
    assert PROMPTS["Chat"] == "Extraction fictive"
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

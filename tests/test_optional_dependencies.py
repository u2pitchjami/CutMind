"""Les utilitaires partagés restent utilisables sans moteur IA local."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from IA.keywords.utils.optional_dependencies import require_transformers
from shared.models.exceptions import CutMindError
from tests.test_keywords_backends import load_isolated_module


class OptionalDependenciesTests(unittest.TestCase):
    def test_missing_backend_has_actionable_error(self) -> None:
        with patch("IA.keywords.utils.optional_dependencies.find_spec", return_value=None):
            with patch.dict("sys.modules", {"torch": None}):
                # Une bibliothèque absente de sys.modules doit aussi être introuvable sur disque.
                import sys

                del sys.modules["torch"]
                with self.assertRaisesRegex(CutMindError, "Backend Transformers indisponible.*ollama"):
                    require_transformers()

    def test_gpu_utilities_without_torch(self) -> None:
        module = load_isolated_module(
            "IA/keywords/utils/analyze_torch_utils.py",
            {"shared.utils.logger": SimpleNamespace(LoggerProtocol=object, ensure_logger=lambda *_: MagicMock())},
        )
        with patch.object(module, "find_spec", return_value=None):
            self.assertEqual(module.vram_gpu(), (0.0, 0.0))
            module.release_gpu_memory()
            module.auto_clean_gpu()
            manager = module.ModelManager()
            manager.unload()
            self.assertIsNone(manager.model)
            self.assertIsNone(manager.processor)

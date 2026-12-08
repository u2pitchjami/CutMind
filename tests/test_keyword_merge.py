"""Régression : un mot-clé isolé ne doit pas polluer les résultats multi-batchs."""

import os
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

from shared.utils.settings import KeywordNormalizerSettings
from tests.test_keywords_backends import load_isolated_module


class KeywordMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_isolated_module(
            "IA/keywords/utils/analyze_utils.py",
            {"shared.utils.logger": SimpleNamespace(LoggerProtocol=object, ensure_logger=lambda *_: MagicMock())},
        )

    def merge(self, batches: list[dict[str, Any]], **kwargs: Any) -> list[str]:
        _, words = self.module.merge_keywords_across_batches(batches, **kwargs)
        return list(words)

    def test_removes_singleton_without_counting_duplicates_in_one_batch(self) -> None:
        self.assertEqual(
            self.merge(
                [
                    {"keywords": ["Chien", "chien", " CHAT "]},
                    {"keywords": ["chien"]},
                    {"keywords": ["chien", "lac"]},
                ]
            ),
            ["chien"],
        )
        self.assertEqual(self.merge([{"keywords": ["chat", "chat"]}, {"keywords": ["chien"]}]), [])

    def test_single_batch_and_empty_batches(self) -> None:
        self.assertEqual(self.merge([{"keywords": [" Chien ", "chat", ""]}]), ["chat", "chien"])
        self.assertEqual(self.merge([]), [])
        self.assertEqual(self.merge([{"keywords": ["chat"]}, {}]), [])
        self.assertEqual(self.merge([{"keywords": None}]), [])

    def test_counts_after_normalization_once_per_batch(self) -> None:
        normalizer = MagicMock()
        normalizer.normalize_keywords.side_effect = lambda words: [
            "chien" if word in {"chiens", "chien"} else word for word in words
        ]
        self.assertEqual(
            self.merge(
                [
                    {"keywords": ["chien", "chiens"]},
                    {"keywords": ["chiens", "chat"]},
                ],
                normalizer=normalizer,
            ),
            ["chien"],
        )
        self.assertEqual(normalizer.normalize_keywords.call_count, 2)

    def test_configurable_threshold(self) -> None:
        batches = [{"keywords": ["chien"]}, {"keywords": ["chat"]}]
        self.assertEqual(self.merge(batches, min_batch_occurrences=1), ["chat", "chien"])
        self.assertEqual(self.merge(batches, min_batch_occurrences=3), [])
        with self.assertRaises(ValueError):
            self.merge(batches, min_batch_occurrences=0)

    def test_setting_default_and_environment(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(KeywordNormalizerSettings("local", "full", 0.8).min_batch_occurrences, 2)
            with patch.dict(os.environ, {"KEYWORD_MIN_BATCH_OCCURRENCES": "1"}):
                self.assertEqual(KeywordNormalizerSettings("local", "full", 0.8).min_batch_occurrences, 1)
            with patch.dict(os.environ, {"KEYWORD_MIN_BATCH_OCCURRENCES": "0"}):
                with self.assertRaises(ValueError):
                    KeywordNormalizerSettings("local", "full", 0.8)

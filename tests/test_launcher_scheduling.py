"""Sélection du travail sans base de données, GPU ni configuration de production."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from shared.status_orchestrator.statuses import SegmentStatus


class LauncherSchedulingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = SimpleNamespace(
            forbidden_hours=[22, 23],
            enhancement=True,
            IA=True,
            confidence=True,
            validation=True,
            final_check=True,
            move_post_cut=True,
        )
        spec = importlib.util.spec_from_file_location(
            "launcher_under_test", Path(__file__).resolve().parents[1] / "orchestrators/cutmind_or/launcher.py"
        )
        assert spec is not None and spec.loader is not None
        self.module = importlib.util.module_from_spec(spec)
        stubs = {
            "db.repository": SimpleNamespace(CutMindRepository=MagicMock()),
            "orchestrators.cutmind_or.orchestrator": SimpleNamespace(CutMindOrchestratorV2=MagicMock()),
            "shared.utils.config": SimpleNamespace(
                CUTMIND_PENDING_VALIDATION_DIR=None, OUTPUT_DIR_SC=Path("/output"), POST_CUT_DIR_SC=Path(".post_cut")
            ),
            "shared.utils.logger": SimpleNamespace(LoggerProtocol=object, ensure_logger=MagicMock()),
            "shared.utils.settings": SimpleNamespace(
                get_settings=lambda: SimpleNamespace(router_orchestrator=self.settings)
            ),
        }
        with patch.dict("sys.modules", stubs):
            spec.loader.exec_module(self.module)
        self.repo = MagicMock()
        self.orchestrator = MagicMock()
        self.launcher = self.module.VideoFlowLauncherV2(
            repo=self.repo, orchestrator=self.orchestrator, logger=MagicMock()
        )

    def run_at(self, hour: int) -> bool:
        with patch.object(self.module, "datetime") as clock:
            clock.now.return_value.hour = hour
            return bool(self.launcher.run(randomize=False))

    def test_quiet_hours_keep_cpu_steps_and_skip_blocked_video(self) -> None:
        blocked = SimpleNamespace(id=1, name="blocked")
        ready = SimpleNamespace(id=2, name="ready")

        def active(*, pipeline_targets: list[SegmentStatus]) -> list[SimpleNamespace]:
            return [
                v
                for v, target in [(blocked, SegmentStatus.TO_IA), (ready, SegmentStatus.TO_CHECK)]
                if target in pipeline_targets
            ]

        self.repo.get_active_videos.side_effect = active
        self.assertTrue(self.run_at(22))
        self.orchestrator.run.assert_called_once_with(ready)
        targets = self.repo.get_active_videos.call_args.kwargs["pipeline_targets"]
        self.assertNotIn(SegmentStatus.TO_ENHANCE, targets)
        self.assertNotIn(SegmentStatus.TO_IA_RATINGS, targets)
        self.assertIn(SegmentStatus.TO_VALIDATION, targets)

    def test_only_blocked_work_returns_false(self) -> None:
        self.repo.get_active_videos.side_effect = lambda *, pipeline_targets: (
            [SimpleNamespace(id=1, name="blocked")] if SegmentStatus.TO_IA in pipeline_targets else []
        )
        self.assertFalse(self.run_at(23))
        self.orchestrator.run.assert_not_called()
        self.assertTrue(self.run_at(0))

    def test_disabled_steps_are_excluded(self) -> None:
        self.settings.IA = False
        self.settings.validation = False
        self.repo.get_active_videos.return_value = []
        self.run_at(12)
        targets = self.repo.get_active_videos.call_args.kwargs["pipeline_targets"]
        self.assertNotIn(SegmentStatus.TO_IA, targets)
        self.assertNotIn(SegmentStatus.TO_VALIDATION, targets)
        self.assertIn(SegmentStatus.TO_ENHANCE, targets)

    def test_pending_validation_is_selected_from_both_cache_paths_when_enabled(self) -> None:
        self.repo.get_active_videos.return_value = []
        with patch.object(self.module, "CUTMIND_PENDING_VALIDATION_DIR", Path("/a_valider")):
            self.run_at(12)
            prefixes = self.repo.get_active_videos.call_args.kwargs["pending_validation_prefixes"]
            self.assertIn("/output/", prefixes)
            self.assertIn(".post_cut/", prefixes)
            self.assertIn(Path(".post_cut").resolve().as_posix() + "/", prefixes)

            self.settings.move_post_cut = False
            self.run_at(12)
            self.assertNotIn("pending_validation_prefixes", self.repo.get_active_videos.call_args.kwargs)

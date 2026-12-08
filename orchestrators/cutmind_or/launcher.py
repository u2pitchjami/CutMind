from __future__ import annotations

from datetime import datetime
import random

from db.repository import CutMindRepository
from orchestrators.cutmind_or.orchestrator import CutMindOrchestratorV2
from shared.status_orchestrator.statuses import SegmentStatus
from shared.utils.config import CUTMIND_PENDING_VALIDATION_DIR, OUTPUT_DIR_SC, POST_CUT_DIR_SC
from shared.utils.logger import LoggerProtocol, ensure_logger
from shared.utils.settings import get_settings


class VideoFlowLauncherV2:
    """
    Launcher V2 :
    - sélectionne les vidéos ayant une étape exécutable
    - tient compte des étapes activées et des heures silencieuses
    - laisse l'orchestrateur décider quoi faire
    """

    def __init__(
        self,
        *,
        repo: CutMindRepository | None = None,
        orchestrator: CutMindOrchestratorV2 | None = None,
        logger: LoggerProtocol | None = None,
    ) -> None:
        self.repo = repo or CutMindRepository()
        self.logger = logger or ensure_logger(logger, __name__)
        self.orchestrator = orchestrator or CutMindOrchestratorV2(repo=self.repo, logger=self.logger)

    def run(self, *, limit: int = 1, randomize: bool = True) -> bool:
        settings = get_settings().router_orchestrator
        gpu_allowed = datetime.now().hour not in settings.forbidden_hours
        targets = [
            target
            for target, enabled in (
                (SegmentStatus.TO_ENHANCE, settings.enhancement and gpu_allowed),
                (SegmentStatus.TO_IA, settings.IA and gpu_allowed),
                (SegmentStatus.TO_IA_RATINGS, settings.IA and gpu_allowed),
                (SegmentStatus.TO_CONFIDENCE, settings.confidence),
                (SegmentStatus.TO_VALIDATION, settings.validation),
                (SegmentStatus.TO_CHECK, settings.final_check),
                (SegmentStatus.TO_MOVE, settings.move_post_cut),
            )
            if enabled
        ]
        if settings.move_post_cut and CUTMIND_PENDING_VALIDATION_DIR is not None:
            prefixes = tuple(
                dict.fromkeys(
                    path.as_posix().rstrip("/") + "/"
                    for root in (OUTPUT_DIR_SC, POST_CUT_DIR_SC)
                    for path in (root, root.absolute(), root.resolve())
                )
            )
            videos = self.repo.get_active_videos(pipeline_targets=targets, pending_validation_prefixes=prefixes)
        else:
            videos = self.repo.get_active_videos(pipeline_targets=targets)

        if not videos:
            self.logger.debug("⏸️ Aucune vidéo avec une étape exécutable")
            return False

        if randomize:
            random.shuffle(videos)

        selected = videos[:limit]

        self.logger.info(
            "🚦 Launcher V2 start (%d vidéos sélectionnées)",
            len(selected),
        )

        for video in selected:
            self.logger.info("🎬 Dispatch video id %s : %s", video.id, video.name)
            self.orchestrator.run(video)

            self.logger.info("✅ Traitement de la vidéo id %s : %s terminé", video.id, video.name)

        return True

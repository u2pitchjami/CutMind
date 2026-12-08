from __future__ import annotations

from datetime import datetime
from pathlib import Path

from check.check_segments import CheckSegments
from check.check_status import compute_video_status
from check.histo.processing_checks import evaluate_segment_move
from check.histo.processing_log import processing_step
from db.repository import CutMindRepository
from IA.ia_worker_process import run_ia_for_video
from shared.models.db_models import Segment, Video
from shared.models.exceptions import CutMindError, ErrCode
from shared.services.file_mover import FileMover, sanitize
from shared.status_orchestrator.statuses import SegmentStatus
from shared.utils.config import CUTMIND_BASEDIR, CUTMIND_PENDING_VALIDATION_DIR, OUTPUT_DIR_SC, POST_CUT_DIR_SC
from shared.utils.logger import LoggerProtocol, ensure_logger
from shared.utils.settings import get_settings
from validation.main_validation import validation
from video_enhancer.enhancer_worker import EnhancerWorker


class CutMindOrchestratorV2:
    """
    Orchestrateur CutMind V2 — segment-centric.

    - Les décisions se basent sur les segments
    - Le statut vidéo est une projection recalculée
    - pipeline_target permet le rework ciblé
    """

    def __init__(
        self,
        repo: CutMindRepository | None = None,
        logger: LoggerProtocol | None = None,
    ):
        self.repo = repo or CutMindRepository()
        self.mover = FileMover()
        self.logger = ensure_logger(logger, __name__)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, video: Video) -> None:
        if not video or not video.id:
            raise ValueError("Video must have an ID to run the orchestrator.")
        self.logger.info("🎛️ Orchestration V2 démarrée pour video %s - statut: %s", video.id, video.status)
        # 1️⃣ Enhancement
        self._maybe_run_enhancement(video)

        # 2️⃣ IA
        self._maybe_run_ia(video)

        # 3️⃣ Confidence
        self._maybe_run_confidence(video)

        # 4️⃣ Validation finale
        self._maybe_run_validation(video)

        if CUTMIND_PENDING_VALIDATION_DIR is not None:
            self._maybe_run_move(
                video,
                destination_root=CUTMIND_PENDING_VALIDATION_DIR,
                target=SegmentStatus.PENDING_CHECK_VALIDATION,
                source_roots=(OUTPUT_DIR_SC, POST_CUT_DIR_SC),
            )

        self._maybe_run_final_check(video)

        # 5️⃣ Move post-cut
        self._maybe_run_move(video)

    # ------------------------------------------------------------------
    # Statut recalc
    # ------------------------------------------------------------------
    def _recalc_video_status(self, video: Video) -> None:
        """
        Recalcule le statut de la vidéo en fonction des segments.
        """
        if not video or not video.id:
            raise ValueError("Video must have an ID to run the orchestrator.")
        vid, _seg = self._reload_video_and_segments(video)
        new_status = compute_video_status(vid)
        if new_status != vid.status:
            self.logger.debug(
                "🔄 Video %s statut mis à jour: %s → %s",
                vid.id,
                vid.status,
                new_status,
            )
            vid.status = new_status
            self.repo.update_video(vid)

    # ------------------------------------------------------------------
    # Move post-cut
    # ------------------------------------------------------------------

    def _maybe_run_move(
        self,
        video: Video,
        *,
        destination_root: Path = CUTMIND_BASEDIR,
        target: str = SegmentStatus.TO_MOVE,
        source_roots: tuple[Path, ...] = (),
    ) -> None:
        settings = get_settings()
        MOVE_ENABLED = settings.router_orchestrator.move_post_cut
        if not MOVE_ENABLED:
            self.logger.info("🚫 Move post-cut est désactivé dans les settings. Move inactive.")
            return
        if not video.id:
            raise CutMindError("❌ Erreur fichier prédit manquant pour le déplacement post-cut.", code=ErrCode.NOFILE)
        vid, vid_seg = self._reload_video_and_segments(video)
        segments = [s for s in vid_seg if s.pipeline_target == target]
        if source_roots:
            roots = tuple(root.resolve() for root in source_roots)
            segments = [
                seg
                for seg in segments
                if seg.output_path and any(Path(seg.output_path).resolve().is_relative_to(root) for root in roots)
            ]
        if not segments:
            return

        final_move = target == SegmentStatus.TO_MOVE
        action = "Move Base" if final_move else "Move Pending Validation"
        planned_targets = {}
        safe_name = sanitize(vid.name)
        for seg in segments:
            filename = seg.filename_predicted
            if not final_move:
                filename = Path(seg.output_path).name if seg.output_path else None
            if not filename:
                raise CutMindError(
                    "❌ Erreur fichier prédit manquant pour le déplacement post-cut.", code=ErrCode.NOFILE
                )
            planned_targets[seg.uid] = destination_root / safe_name / Path(filename).name

        segments_by_uid = {seg.uid: seg for seg in segments}

        def save_destination(uid: str, destination: Path) -> None:
            seg = segments_by_uid[uid]
            with processing_step(vid, seg, action=action) as history:
                if final_move:
                    history.status, history.message = evaluate_segment_move(str(destination), str(destination_root))
                    seg.pipeline_target = None
                else:
                    history.status = "ok"
                    history.message = "Fichier déplacé dans le dossier de validation manuelle"
                seg.output_path = str(destination)
                self.repo.update_segment_validation(seg)

        self.logger.info("%s (%s segments) pour video %s", action, len(segments), video.id)
        if not self.mover.move_video_files(
            vid, planned_targets, destination_root=destination_root, on_moved=save_destination
        ):
            raise CutMindError("Échec déplacement fichiers post-cut", code=ErrCode.FILE_ERROR)

        self._recalc_video_status(video)

    # ------------------------------------------------------------------
    # Enhancement
    # ------------------------------------------------------------------

    def _maybe_run_enhancement(self, video: Video) -> None:
        settings = get_settings()
        ENHANCEMENT_ENABLED = settings.router_orchestrator.enhancement
        forbidden_hours = settings.router_orchestrator.forbidden_hours
        if not ENHANCEMENT_ENABLED:
            self.logger.info("🚫 Enhancement est désactivé dans les settings. Enhancement inactive.")
            return
        # --- DÉCISION INTELLIGENTE ---
        current_hour = datetime.now().hour
        enhancer_allowed = current_hour not in forbidden_hours
        if not enhancer_allowed:
            self.logger.info("🌙 Plage horaire silencieuse Enhancement n'est pas autorisée à cette heure.")
            return
        _, vid_seg = self._reload_video_and_segments(video)
        segments = [s for s in vid_seg if s.pipeline_target == SegmentStatus.TO_ENHANCE]
        self.logger.debug("🔍 Segments à enhanced : %s", [s.id for s in segments])
        if not segments:
            return

        self.logger.info(
            "🎨 Enhancement pour %s segments",
            len(segments),
        )

        worker = EnhancerWorker(vid=video, segments=segments)
        processed_count = worker.run()
        self.logger.info("✅ %d segments traités via Enhancer Worker.", processed_count)
        self._recalc_video_status(video)

    # ------------------------------------------------------------------
    # IA
    # ------------------------------------------------------------------

    def _maybe_run_ia(self, video: Video) -> None:
        settings = get_settings()
        IA_ENABLED = settings.router_orchestrator.IA
        forbidden_hours = settings.router_orchestrator.forbidden_hours
        if not IA_ENABLED:
            self.logger.info("🚫 IA est désactivé dans les settings. IA inactive.")
            return
        # --- DÉCISION INTELLIGENTE ---
        current_hour = datetime.now().hour
        IA_allowed = current_hour not in forbidden_hours
        if not IA_allowed:
            self.logger.info("🌙 Plage horaire silencieuse IA n'est pas autorisée à cette heure. IA inactive.")
            return
        _, vid_seg = self._reload_video_and_segments(video)
        segments = [
            s
            for s in vid_seg
            if s.pipeline_target == SegmentStatus.TO_IA or s.pipeline_target == SegmentStatus.TO_IA_RATINGS
        ]
        self.logger.debug("🔍 Segments analyse ia : %s", [s.id for s in segments])
        if not segments:
            return

        self.logger.info("🧠 IA (%s segments) pour video %s", len(segments), video.id)

        # --- Process GPU isolé ---
        # p = Process(target=run_ia_for_video, args=(video, segments, self.logger), daemon=False)
        # p.start()
        # p.join()
        run_ia_for_video(video, segments, self.logger)
        self._recalc_video_status(video)

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------

    def _maybe_run_confidence(self, video: Video) -> None:
        settings = get_settings()
        CONFIDENCE_ENABLED = settings.router_orchestrator.confidence
        if not CONFIDENCE_ENABLED:
            self.logger.info("🚫 Confidence est désactivé dans les settings. Confidence inactive.")
            return
        _, vid_seg = self._reload_video_and_segments(video)
        segments = [s for s in vid_seg if s.pipeline_target == SegmentStatus.TO_CONFIDENCE]
        self.logger.debug("🔍 Segments confidence : %s", [s.id for s in segments])
        if not segments:
            return

        self.logger.info(
            "📊 Confidence (%s segments) pour video %s",
            len(segments),
            video.id,
        )

        # Le moteur accepte une liste → même 1 segment OK
        from IA.confidence.apply_confidence import (
            apply_confidence_to_session,
        )

        apply_confidence_to_session(
            session=video,
            segments=segments,
            model_name=settings.analyse_confidence.model_confidence,
        )
        self._recalc_video_status(video)

    # ------------------------------------------------------------------
    # Validation finale
    # ------------------------------------------------------------------

    def _maybe_run_validation(self, video: Video) -> None:
        settings = get_settings()
        VALIDATION_ENABLED = settings.router_orchestrator.validation
        if not VALIDATION_ENABLED:
            self.logger.info("🚫 Validation est désactivé dans les settings. Validation inactive.")
            return
        _, vid_seg = self._reload_video_and_segments(video)
        segments = [s for s in vid_seg if s.pipeline_target == SegmentStatus.TO_VALIDATION]
        self.logger.debug("🔍 Segments à valider : %s", [s.id for s in segments])
        if not segments:
            return

        self.logger.info(
            "🏁 Validation (%s segments) pour video %s",
            len(segments),
            video.id,
        )

        # Validation auto / manuelle via CSV
        validation(
            vid=video,
            segments=segments,
            status=SegmentStatus.TO_VALIDATION,
        )

        # ⚠️ La validation peut :
        # - mettre SEGMENT_VALIDATED
        # - ou poser pipeline_target="IA" pour rework
        # self.repo.update_segments(segments)
        self._recalc_video_status(video)

    # ------------------------------------------------------------------
    # Final_Check
    # ------------------------------------------------------------------

    def _maybe_run_final_check(self, video: Video) -> None:
        settings = get_settings()
        FINAL_CHECK_ENABLED = settings.router_orchestrator.final_check
        if not FINAL_CHECK_ENABLED:
            self.logger.info("🚫 Final Check est désactivé dans les settings. Final Check inactive.")
            return
        _, vid_seg = self._reload_video_and_segments(video)
        segments = [s for s in vid_seg if s.pipeline_target == SegmentStatus.TO_CHECK]
        self.logger.debug("🔍 Segments à checker : %s", [s.id for s in segments])
        if not segments:
            return

        self.logger.info(
            "⚒️ Check Final (%s segments) pour video %s",
            len(segments),
            video.id,
        )

        checker = CheckSegments(vid=video, segments=segments)
        checker.run()
        self._recalc_video_status(video)

    # ------------------------------------------------------------------
    # Private helpers

    def _reload_video_and_segments(self, video: Video) -> tuple[Video, list[Segment]]:
        """
        Recharge la vidéo et retourne explicitement la liste des segments.
        """
        vid = self.repo.get_video_with_segments(video_id=video.id)
        if vid is None:
            raise ValueError(f"Video with id {video.id} not found in repository.")

        segments = list(vid.segments)
        self.logger.debug(
            "🔄 Reload video %s | segments status=%s",
            vid.id,
            [s.status for s in segments],
        )

        return vid, segments

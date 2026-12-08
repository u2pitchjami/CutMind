# smartcut/services/analyze/apply_confidence.py

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path

from db.repository import CutMindRepository
from IA.confidence.confidence_service import ConfidenceService
from IA.keywords.utils.analyze_torch_utils import release_gpu_memory, vram_gpu
from IA.keywords.utils.analyze_utils import extract_keywords_from_filename
from shared.models.db_models import Segment, Video
from shared.models.exceptions import CutMindError, ErrCode, get_step_ctx
from shared.services.gpu_guard import guard_gpu_or_requeue
from shared.status_orchestrator.statuses import SegmentStatus
from shared.utils.logger import get_logger
from shared.utils.settings import get_settings


def apply_confidence_to_session(
    session: Video,
    segments: list[Segment],
    model_name: str,
) -> None:
    """
    Applique le calcul de confiance via ConfidenceService et fusionne les mots-clés automatiques.

    Compatible FULL et LITE.
    """
    logger = get_logger("CutMind-Analyse_Confidence")
    logger.info("🚀 Démarrage Confidence")
    logger.info("🎞️ Vidéo '%s' nb segments: %i", session.name, len(segments))
    if not session.video_path:
        raise CutMindError(
            "❌ La session n'a pas de video_path défini.",
            code=ErrCode.NOFILE,
            ctx=get_step_ctx({"video": session.name}),
        )
    base_name = Path(session.video_path).stem
    repo = CutMindRepository()

    local_backend = get_settings().analyse_confidence.backend == "transformers"
    try:
        if not local_backend and os.getenv("OLLAMA_GPU_GUARD", "false").lower() in {"true", "1", "yes"}:
            if not guard_gpu_or_requeue(min_required_mb=None, logger=logger):
                logger.warning("GPU occupé ou mesures indisponibles : confidence Ollama différée.")
                return
        if local_backend:
            free_gb, total_gb = vram_gpu()
            logger.debug(f"📊 VRAM avant chargement : {free_gb:.2f} Go / {total_gb:.2f} Go")

        auto_keywords = extract_keywords_from_filename(base_name)
        logger.debug(f"🔑 Mots-clés automatiques extraits du nom de la vidéo : {auto_keywords}")

        # 👉 Service métier (qui utilise ton ConfidenceExecutor)
        service = ConfidenceService(model_name=model_name)

        # 👉 Calcul batch sur segments
        results = service.compute_for_segments(
            vid=session,
            segments=segments,
            auto_keywords=auto_keywords,
        )
        logger.debug(f"result : {results}")
        if local_backend:
            release_gpu_memory(logger=logger)
            free, total = vram_gpu()
            logger.debug(
                "🧹 VRAM nettoyée ('cache_only') → VRAM libre : %.2f Go / %.2f Go",
                free,
                total,
            )

        # 🔁 Mise à jour de la session
        for res in results:
            seg = next((s for s in segments if s.id == res.segment_id), None)
            if seg is None or not seg.id:
                continue

            seg.confidence = res.confidence
            seg.keywords = res.merged_keywords
            seg.status = SegmentStatus.CONFIDENCE_DONE
            seg.pipeline_target = SegmentStatus.TO_VALIDATION
            seg.last_updated = datetime.now().isoformat()

            repo.update_segment_validation(seg)
            repo.insert_keywords_standalone(seg.id, seg.keywords)

            logger.info(f"🔎 Segment {seg.id}: confidence={seg.confidence:.3f} | keywords={seg.keywords}")

    except CutMindError as err:
        raise err.with_context(get_step_ctx({"video": session.name})) from err
    except Exception as exc:
        raise CutMindError(
            "Erreur lors du traitement IA Confidence.",
            code=ErrCode.UNEXPECTED,
            ctx=get_step_ctx({"video": session.name}),
        ) from exc

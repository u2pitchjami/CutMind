""" """

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

from db.repository import CutMindRepository
from shared.models.db_models import Video
from shared.models.exceptions import CutMindError, ErrCode, get_step_ctx
from shared.status_orchestrator.statuses import OrchestratorStatus
from shared.utils.config import POST_CUT_DIR_SC
from shared.utils.logger import LoggerProtocol, ensure_logger
from shared.utils.settings import get_settings


def relocate_and_rename_segments(
    session: Video, output_dir: Path = POST_CUT_DIR_SC, logger: LoggerProtocol | None = None
) -> None:
    """
    Renomme et déplace tous les segments dans le dossier de sortie.
    """
    logger = ensure_logger(logger, __name__)
    repo = CutMindRepository()
    validation_cut_auto = get_settings().smartcut.validation_cut_auto
    output_dir = output_dir / Path(session.name)
    output_dir.mkdir(parents=True, exist_ok=True)
    for _, seg in enumerate(session.segments, start=1):
        try:
            # Vérifie la source
            src = Path(seg.output_path or seg.filename_predicted or "")
            if not src.exists():
                logger.warning(f"⚠️ Fichier manquant : {src}")
                continue

            # Nouveau nom prédictif
            seg.filename_predicted = f"seg_{seg.id:04d}_{seg.uid}.mp4"
            seg.output_path = str(output_dir / seg.filename_predicted)
            seg.status = (
                OrchestratorStatus.SEGMENT_CUT_VALIDATED if validation_cut_auto else OrchestratorStatus.SEGMENT_CUT_DONE
            )
            seg.pipeline_target = (
                OrchestratorStatus.SEGMENT_TO_ENHANCE
                if validation_cut_auto
                else OrchestratorStatus.SEGMENT_IN_CUT_VALIDATION
            )
            dest = Path(seg.output_path)

            # Déplacement
            shutil.move(str(src), str(dest))
            logger.info(f"📦 Déplacé : {src.name} → {dest}")

            # Mise à jour du segment
            seg.last_updated = datetime.now().isoformat()
            repo.update_segment_validation(seg)

        except Exception as exc:
            seg.error = str(exc)
            raise CutMindError(
                "❌ Erreur déplacement segment.",
                code=ErrCode.UNEXPECTED,
                ctx=get_step_ctx({"seg.id": seg.id}),
            ) from exc

    logger.info(f"✅ Tous les segments ont été déplacés vers {output_dir}")

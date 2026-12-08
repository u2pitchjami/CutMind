from __future__ import annotations

# check/check_enhanced_segments.py
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin

from check.histo.processing_checks import evaluate_ia_output
from check.histo.processing_log import processing_step
from db.repository import CutMindRepository
from IA.keywords.IA_analyze import analyze_IA
from IA.keywords.ia_models import CategoryMismatchError
from IA.keywords.prep.prep_analyze import cleanup_temp
from IA.keywords.utils.ai_result import AIResult
from IA.keywords.utils.analyze_torch_utils import (
    ModelManager,
    release_gpu_memory,
    vram_gpu,
)
from shared.models.db_models import Segment, Video
from shared.models.exceptions import CutMindError, ErrCode, get_step_ctx
from shared.models.timer_manager import Timer
from shared.services.gpu_guard import guard_gpu_or_requeue
from shared.status_orchestrator.statuses import SegmentStatus
from shared.utils.config import (
    BATCH_FRAMES_DIR_SC,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_PURPLE,
    COLOR_RED,
    COLOR_RESET,
)
from shared.utils.logger import get_logger
from shared.utils.remove_empty_dirs import remove_empty_dirs
from shared.utils.settings import get_settings


class IAWorker:
    """
    Gère l'envoi automatique des segments non conformes vers ComfyUI Router.
    """

    processor: ProcessorMixin | None
    model: PreTrainedModel | None
    model_name: str | None
    batch_size: int | None
    model_precision: str | None

    def __init__(self, vid: Video, segments: list[Segment]) -> None:
        self.logger = get_logger("CutMind-Analyse_IA")
        self.video = vid
        self.segments = segments
        self.repo = CutMindRepository()
        self.model_manager = ModelManager()
        self.processor = None
        self.model = None
        self.model_name = None
        self.batch_size = None
        self.model_precision = None

    # ---------------------------------------------------------
    # 🚀 Main Entry Point
    # ---------------------------------------------------------

    def run(self) -> int:
        """
        Exécute un cycle complet d'envoi vers Router.

        Retourne le nombre total de segments envoyés pour traitement.
        """
        settings = get_settings()

        min_frames = settings.analyse_segment.min_frames_per_batch
        max_frames = settings.analyse_segment.max_frames_per_batch

        self.logger.info(
            "🚀 Démarrage IAWorker : %s",
            self.video.name,
        )

        if not self.video:
            self.logger.warning("⚠️ Vidéo introuvable")
            return 0

        processed_count = 0
        current_segment: Segment | None = None

        self.logger.info(
            "🎞️ Vidéo '%s' (%d segments)",
            self.video.name,
            len(self.segments),
        )

        try:
            # -------------------------------------------------
            # 1. Attendre que le GPU soit réellement disponible
            # -------------------------------------------------

            if settings.generate_keywords.backend == "ollama":
                if os.getenv("OLLAMA_GPU_GUARD", "false").lower() in {"true", "1", "yes"}:
                    if not guard_gpu_or_requeue(min_required_mb=None, logger=self.logger):
                        self.logger.warning("GPU occupé ou mesures indisponibles : cycle Ollama différé.")
                        return 0
                self.model_name = settings.generate_keywords.ollama_model
                self.model_precision = "ollama"
                self.batch_size = settings.generate_keywords.ollama_batch_size
                self.logger.info("Moteur Ollama : modèle=%s, images/appel=%d", self.model_name, self.batch_size)
            else:
                from IA.keywords.utils.optional_dependencies import require_transformers

                require_transformers()
                from IA.keywords.prep.load_model import load_and_batches

                free_gb, total_gb = vram_gpu()

                self.logger.debug(
                    "📊 VRAM avant GPU guard : %.2f Go / %.2f Go",
                    free_gb,
                    total_gb,
                )
                if not guard_gpu_or_requeue(logger=self.logger):
                    self.logger.warning("⚠️ GPU indisponible après expiration du GPU guard. Cycle IA abandonné.")
                    return 0
                # -------------------------------------------------
                # 2. Charger le modèle uniquement APRÈS le guard
                # -------------------------------------------------

                free_gb, total_gb = vram_gpu()
                self.logger.debug(
                    "📊 VRAM avant chargement modèle : %.2f Go / %.2f Go",
                    free_gb,
                    total_gb,
                )

                (
                    self.processor,
                    self.model,
                    self.model_name,
                    self.batch_size,
                    self.model_precision,
                ) = load_and_batches(
                    free_gb=free_gb,
                    logger=self.logger,
                )

                free_gb, total_gb = vram_gpu()

                self.logger.debug(
                    "📊 VRAM après chargement modèle : %.2f Go / %.2f Go",
                    free_gb,
                    total_gb,
                )

            # -------------------------------------------------
            # 3. Traitement IA des segments
            # -------------------------------------------------

            with Timer(
                f"Traitement IA pour la vidéo : {self.video.name}",
                self.logger,
            ):
                for seg in self.segments:
                    current_segment = seg

                    with processing_step(
                        self.video,
                        seg,
                        action="Analyse IA",
                    ) as history:
                        with Timer(
                            f"Traitement du segment : {seg.filename_predicted}",
                            self.logger,
                        ):
                            try:
                                (
                                    seg.description,
                                    seg.category,
                                    seg.keywords,
                                    seg.quality_score,
                                    seg.rating,
                                    seg.hashes,
                                    category_match,
                                ) = analyze_IA(
                                    seg=seg,
                                    processor=self.processor,
                                    model=self.model,
                                    model_precision=self.model_precision,
                                    model_name=self.model_name,
                                    batch_size=self.batch_size,
                                    min_frames=min_frames,
                                    max_frames=max_frames,
                                    force=False,
                                    logger=self.logger,
                                )
                            except CategoryMismatchError as err:
                                self.record_ia_failure(seg)
                                history.status = "partial"
                                history.message = str(err)
                                self.logger.warning("Segment %s : %s", seg.id, err)
                                self.log_ai_summary(
                                    {
                                        "category": err.expected_category,
                                        "category_match": False,
                                    }
                                )
                                continue
                            except CutMindError as err:
                                if err.code != ErrCode.IAERROR:
                                    raise
                                self.record_ia_failure(seg)
                                history.status = "error"
                                history.message = str(err)
                                self.logger.warning("Segment %s : %s. Passage au segment suivant.", seg.id, err)
                                continue

                            self.logger.debug(
                                "Résultat IA : description=%s, category=%s, keywords=%s, rating=%s",
                                seg.description,
                                seg.category,
                                seg.keywords,
                                seg.rating,
                            )
                            response: AIResult = {
                                "description": seg.description,
                                "category": seg.category,
                                "keywords": seg.keywords,
                                "quality_rating": seg.quality_score,
                                "interest_rating": seg.rating,
                            }
                            if category_match is not None:
                                response["category_match"] = category_match

                            if not seg.category:
                                history.status = "partial"
                                self.logger.warning(
                                    "Segment %s : aucune catégorie attribuée, passage au segment suivant.", seg.id
                                )
                                self.record_ia_failure(seg)
                                history.message = (
                                    "Aucune catégorie attribuée ; deuxième échec, pipeline_target=IA_error."
                                    if seg.pipeline_target == SegmentStatus.IA_ERROR
                                    else "Aucune catégorie attribuée ; analyse à retenter."
                                )
                                continue

                            seg.status = SegmentStatus.IA_DONE
                            seg.pipeline_target = SegmentStatus.TO_CONFIDENCE
                            seg.ai_model = self.model_name

                            self.logger.debug(
                                "Segment après analyse IA : %s",
                                seg,
                            )

                            self.repo.update_segment_validation(seg)

                            if not seg.id:
                                raise CutMindError(
                                    "❌ Erreur DB : aucun seg.id.",
                                    code=ErrCode.DB,
                                    ctx=get_step_ctx(
                                        {
                                            "video_name": self.video.name,
                                        }
                                    ),
                                )

                            if seg.keywords:
                                self.repo.insert_keywords_standalone(
                                    segment_id=seg.id,
                                    keywords=seg.keywords,
                                )

                            if seg.hashes:
                                self.repo.replace_segment_frame_hashes(
                                    seg.id,
                                    seg.hashes,
                                )

                            processed_count += 1
                            status, message = evaluate_ia_output(seg)
                            history.status = status
                            history.message = message

                            if "ok" not in status:
                                self.logger.warning(
                                    "🚨 Segment en erreur IA : %s — %s",
                                    seg.filename_predicted,
                                    message,
                                )

                                self.record_ia_failure(seg)
                            self.log_ai_summary(response)

                    if settings.generate_keywords.backend == "transformers":
                        free_gb, total_gb = vram_gpu()

                        self.logger.debug(
                            "📊 VRAM après segment : %.2f Go / %.2f Go",
                            free_gb,
                            total_gb,
                        )

        except CutMindError as err:
            if current_segment is not None:
                self.handle_ia_failure(
                    current_segment,
                    err,
                )
            else:
                self.logger.error(
                    "❌ Erreur IA avant le traitement du premier segment: %s",
                    err,
                )

        except Exception as exc:
            if current_segment is not None:
                self.handle_ia_failure(
                    current_segment,
                    exc,
                    message=("❌ Erreur inattendue durant l'appel au moteur IA."),
                    code=ErrCode.UNEXPECTED,
                )
            else:
                self.logger.exception("❌ Erreur inattendue avant le traitement du premier segment.")

        finally:
            if settings.generate_keywords.backend == "transformers":
                self.logger.debug("🧹 Déchargement du modèle IA...")

                # Cleanup du ModelManager existant
                self.model_manager.unload()

                # IMPORTANT : supprimer aussi les références détenues par IAWorker
                self.model = None
                self.processor = None

                # Puis libérer le cache CUDA devenu inutilisé
                release_gpu_memory(
                    logger=self.logger,
                )

                free_gb, total_gb = vram_gpu()

                self.logger.debug(
                    "🧹 VRAM nettoyée ('full release') → VRAM libre : %.2f Go / %.2f Go",
                    free_gb,
                    total_gb,
                )
            # Nettoyage répertoires temporaires
            cleanup_temp()
            remove_empty_dirs(root_path=BATCH_FRAMES_DIR_SC, logger=self.logger)

        # -----------------------------------------------------
        # 5. Résultat du cycle
        # -----------------------------------------------------

        if processed_count == 0:
            self.logger.info("📭 Aucun segment traité lors de ce cycle.")
        else:
            self.logger.info(
                "✅ %d segments envoyés et traités via IA.",
                processed_count,
            )

        self.logger.info("🏁 Cycle IA terminé.")

        return processed_count

    def record_ia_failure(self, seg: Segment) -> None:
        """Enregistre une tentative échouée sans interrompre le cycle."""
        # Gestion des tags / statut segment
        if "IA_error" not in seg.tags:
            seg.add_tag("IA_error")
            seg.pipeline_target = SegmentStatus.TO_IA
            self.logger.warning("🚨 Segment en erreur IA (1ère tentative)")
        else:
            # seg.status = SegmentStatus.IA_ERROR
            seg.pipeline_target = SegmentStatus.IA_ERROR
            self.logger.warning("🚨 Segment en erreur IA (2e tentative) — statut mis à jour")

        self.repo.update_segment_validation(seg)

    def handle_ia_failure(
        self, seg: Segment, exc: Exception, message: str | None = None, code: ErrCode = ErrCode.IAERROR
    ) -> None:
        """
        Gère une erreur IA en centralisant la logique de tag, statut et contexte enrichi.

        Lève toujours une CutMindError enrichie du contexte vidéo.
        """

        # Convertit exc en CutMindError si ce n’en est pas déjà une
        if not isinstance(exc, CutMindError):
            exc = CutMindError(
                message or "Erreur IA",
                code=code,
                ctx=get_step_ctx({"video.name": self.video.name, "video.status": self.video.status}),
            )
            raise exc from exc  # ce "from exc" va utiliser l'ancien `exc` comme cause

        self.record_ia_failure(seg)

        # Enrichissement contexte global avant relance de l'erreur
        raise exc.with_context(get_step_ctx({"video.name": self.video.name, "video.status": self.video.status}))

    def log_ai_summary(
        self,
        response: AIResult,
    ) -> None:
        """Log un résumé coloré du résultat de l'analyse IA."""

        def format_value(value: str | float | None) -> tuple[str, str]:
            """Retourne la valeur formatée et sa couleur."""
            if value is None:
                return "N/A", COLOR_RED

            if isinstance(value, str):
                value = value.strip()
                if not value:
                    return "N/A", COLOR_RED
                return value, COLOR_GREEN

            return f"{value:.2f}", COLOR_GREEN

        def format_keywords(
            keywords: list[str] | None,
        ) -> tuple[str, str]:
            """Formate la liste des mots-clés."""
            if not keywords:
                return "N/A", COLOR_RED

            cleaned = [keyword.strip() for keyword in keywords if keyword and keyword.strip()]

            if not cleaned:
                return "N/A", COLOR_RED

            return ", ".join(cleaned), COLOR_GREEN

        category, category_color = format_value(response.get("category"))
        category_match = response.get("category_match")
        match_label = "N/A" if category_match is None else str(category_match).lower()
        match_color = COLOR_GREEN if category_match is True else COLOR_RED
        description, description_color = format_value(response.get("description"))
        keywords, keywords_color = format_keywords(response.get("keywords"))
        quality, quality_color = format_value(response.get("quality_rating"))
        interest, interest_color = format_value(response.get("interest_rating"))

        self.logger.info(
            "%s🤖 Résumé analyse IA%s",
            COLOR_PURPLE,
            COLOR_RESET,
        )

        self.logger.info(
            "%s📌 Category    : %s%s%s",
            COLOR_BLUE,
            category_color,
            category,
            COLOR_RESET,
        )

        self.logger.info(
            "%s📌 category_match : %s%s%s",
            COLOR_BLUE,
            match_color,
            match_label,
            COLOR_RESET,
        )

        self.logger.info(
            "%s📌 Description : %s%s%s",
            COLOR_BLUE,
            description_color,
            description,
            COLOR_RESET,
        )

        self.logger.info(
            "%s📌 Keywords    : %s%s%s",
            COLOR_BLUE,
            keywords_color,
            keywords,
            COLOR_RESET,
        )

        self.logger.info(
            "%s📌 Qualité     : %s%s%s",
            COLOR_BLUE,
            quality_color,
            quality,
            COLOR_RESET,
        )

        self.logger.info(
            "%s📌 Intérêt     : %s%s%s",
            COLOR_BLUE,
            interest_color,
            interest,
            COLOR_RESET,
        )

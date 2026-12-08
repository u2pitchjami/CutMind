from __future__ import annotations

from collections import Counter
from math import ceil
from pathlib import Path
import shutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin

from IA.keywords.analyze.analyze_batches import process_batches
from IA.keywords.frames.extract_frames import compute_phash_from_frame, extract_segment_frames
from IA.keywords.frames.frames_hash import SegmentFrameHash
from IA.keywords.ia_models import AIContext, CategoryMismatchError
from IA.keywords.prep.prep_analyze import cleanup_temp, open_vid, release_cap
from IA.keywords.utils.ai_result import AIOutputType, AIResult
from IA.keywords.utils.analyze_torch_utils import (
    estimate_visual_tokens,
    release_gpu_memory,
    vram_gpu,
)
from IA.keywords.utils.parse_output import normalize_category
from shared.executors.ffmpeg_utils import get_duration
from shared.models.db_models import Segment
from shared.models.exceptions import CutMindError, ErrCode, get_step_ctx
from shared.models.timer_manager import Timer
from shared.utils.config import BATCH_FRAMES_DIR_SC, PROMPTS
from shared.utils.logger import LoggerProtocol, ensure_logger
from shared.utils.safe_segments import safe_segments
from shared.utils.settings import get_settings

KeywordsBatches = list[AIResult]


def build_category_prompt(category: str, specialized_prompts: dict[str, str], *, forced: bool = False) -> str:
    if forced:
        instructions = specialized_prompts.get(
            "CATEGORY_FORCED_PROMPT",
            "Use {expected_category} as the fixed category for this segment. "
            "Follow the specialized instructions and extract only keywords supported by the images. "
            "Return JSON with description, category, and keywords.",
        )
    else:
        instructions = specialized_prompts["CATEGORY_VALIDATION_PROMPT"]
    instructions = instructions.replace("{expected_category}", category)
    return f"{instructions}\n\n# SPECIALIZED KEYWORD EXTRACTION\n\n{specialized_prompts[category]}"


# ===========================================================
# 🧠 FONCTION PRINCIPALE : analyse de la vidéo par segments
# ===========================================================
@safe_segments
def analyze_IA(
    seg: Segment,
    processor: ProcessorMixin | None,
    model: PreTrainedModel | None,
    model_precision: str,
    model_name: str,
    batch_size: int,
    auto_frames: bool = True,
    min_frames: int = 6,
    max_frames: int = 30,
    fps_extract: float = 1.0,
    force: bool = False,
    logger: LoggerProtocol | None = None,
) -> tuple[str, str | None, list[str], float | None, float | None, list[SegmentFrameHash], bool | None]:
    """
    Extrait des frames pour chaque segment et génère les mots-clés IA.

    Retourne un mapping {segment_uid: keywords}.
    """
    logger = ensure_logger(logger, __name__)
    try:
        # Nettoyage répertoires temporaires
        cleanup_temp()

        if not seg.description:
            seg.description = ""
        if not seg.output_path or not seg.id:
            raise CutMindError(
                "❌ Erreur segment : Aucun output path défini.",
                code=ErrCode.DB,
                ctx=get_step_ctx({"seg.id": seg.id}),
            )

        if seg.pipeline_target in ["RATINGS"]:
            logger.debug("⚡ Analyse segment %s : pipeline_target = RATINGS → analyse ratings uniquement", seg.id)
            analyzetype = "ratings"
        else:
            logger.debug("⚡ Analyse segment %s : pipeline_target = %s → analyse complète", seg.id, seg.pipeline_target)
            analyzetype = "full"

        cap, video_name = open_vid(seg.output_path)

        if get_settings().generate_keywords.backend == "transformers":
            free_vram_gb, total_vram_gb = vram_gpu()
            logger.debug(
                f"🧮 VRAM libre : {free_vram_gb:.2f} Go / {total_vram_gb:.2f} Go total | "
                f"Précision : {model_precision} | Modèle : {model_name} | "
                f"→ Batch recommandé = {batch_size}"
            )

        start: float = 0.0
        if seg.duration is None:
            end: float = get_duration(Path(seg.output_path))
        else:
            end = seg.duration

        logger.debug(f"🎬 Analyse segment {seg.id} ({start:.2f}s → {end:.2f}s)")

        frame_paths = extract_segment_frames(
            cap, video_name, start, end, auto_frames, fps_extract, min_frames, max_frames
        )
        if not frame_paths:
            logger.warning(f"Aucune frame extraite pour le segment {seg.id}")
            raise CutMindError(
                "❌ Erreur segment : Aucune frame extraite pour le segment.",
                code=ErrCode.VIDEO,
                ctx=get_step_ctx({"video_name": video_name, "seg.id": seg.id}),
            )

        frame_paths_paths = [Path(p) for p in frame_paths]

        frame_hashes: list[SegmentFrameHash] = []
        for idx, frame_path in enumerate(frame_paths_paths):
            hash_bytes = compute_phash_from_frame(frame_path)

            frame_hashes.append(
                SegmentFrameHash(
                    segment_id=seg.id,
                    frame_index=idx,
                    hash_type="phash",
                    hash_value=hash_bytes,
                )
            )
            if not frame_path.exists():
                logger.warning("Frame manquante: %s", frame_path)
                continue

        # if force or is_empty(seg.description) or is_empty(seg.category):
        #     output_type: AIOutputType = "full"
        # else:
        #     output_type = "keywords"

        logger.debug(f"🎬 Analyse segment {seg.id} ({start:.2f}s → {end:.2f}s) : {len(frame_paths)} frames extraites.")

        with Timer(f"Traitement Keywords : {seg.id}", logger):
            try:
                context = run_ai_pipeline_v25(
                    video_name=video_name,
                    start=start,
                    end=end,
                    frame_paths=frame_paths,
                    categ=seg.category,
                    batch_size=batch_size,
                    processor=processor,
                    model=model,
                    analyzetype=analyzetype,
                    logger=logger,
                )
            finally:
                release_cap(cap)

        # --- DESCRIPTION ---
        if force:
            seg.description = context.description or ""
        else:
            if is_empty(seg.description) and context.description:
                seg.description = context.description or ""

        if context.quality_rating:
            seg.quality_score = context.quality_rating
            logger.debug(f"seg.quality_score : {seg.quality_score}")
        else:
            seg.quality_score = 0.0

        if context.interest_rating:
            seg.rating = context.interest_rating
            logger.debug(f"seg.rating : {seg.rating}")
        else:
            seg.rating = 0.0

        # --- CATEGORY ---
        if force:
            seg.category = context.category
        else:
            if normalize_category(seg.category) is None:
                seg.category = context.category
        if context.keywords:
            seg.keywords = context.keywords or []
            logger.debug(f"🧠 Segment {seg.id} keywords: {seg.keywords}")
        logger.debug(f"🧠 Segment {seg.id} description: {seg.description}")
        logger.debug(f"🧠 Segment {seg.id} rating: {seg.rating}")

        # --- 💾 Mise à jour du segment
        logger.debug(f"🔍 seg.id={seg.id} mem_id={id(seg)}")

        # seg.ai_model = model_name
        # seg.status = OrchestratorStatus.SEGMENT_IA_DONE
        # repo.update_segment_validation(seg)

        # if seg.keywords:
        # normalizer = KeywordNormalizer()
        # seg.keywords = normalizer.normalize_keywords(seg.keywords)
        # repo.insert_keywords_standalone(segment_id=seg.id, keywords=seg.keywords)

        logger.debug(f"💾 Session mise à jour (segment {seg.id})")
        # logger.debug(f"session : {session}")

        if get_settings().generate_keywords.backend == "transformers":
            free, total = vram_gpu()
            logger.debug(f"📊 VRAM avant release : {free:.2f} Go / {total:.2f} Go")

        seg.hashes.extend(frame_hashes)
        logger.debug("✅ Analyse complète terminée.")
        return (
            seg.description,
            seg.category,
            seg.keywords,
            seg.quality_score,
            seg.rating,
            seg.hashes,
            context.category_match,
        )
    except CutMindError as err:
        raise err.with_context(get_step_ctx({"segment_id": seg.id})) from err
    except Exception as exc:
        raise CutMindError(
            "Erreur lors du traitement IA.",
            code=ErrCode.UNEXPECTED,
            ctx=get_step_ctx({"segment_id": seg.id}),
        ) from exc


def run_prompt_on_batches(
    *,
    video_name: str,
    start: float,
    end: float,
    frame_paths: list[str],
    batch_size: int,
    processor: ProcessorMixin | None,
    model: PreTrainedModel | None,
    prompt_name: str,
    system_prompt: str,
    output_type: AIOutputType,
    logger: LoggerProtocol,
    prompt_text: str | None = None,
) -> KeywordsBatches:
    all_batches: KeywordsBatches = []

    num_batches = ceil(len(frame_paths) / batch_size)

    for b in range(num_batches):
        batch_paths = frame_paths[b * batch_size : (b + 1) * batch_size]
        if not batch_paths:
            continue

        batch_dir = (
            BATCH_FRAMES_DIR_SC / f"{video_name}_seg_{int(start * 10)}_{int(end * 10)}" / prompt_name / f"b{b + 1}"
        )
        batch_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"📁 Création répertoire batch : {batch_dir}")
        for src_path in batch_paths:
            dst_path = batch_dir / Path(src_path).name
            try:
                shutil.copy(src_path, dst_path)
            except Exception as exc:
                raise CutMindError(
                    "❌ Erreur de copie des frames.",
                    code=ErrCode.UNEXPECTED,
                    ctx=get_step_ctx(
                        {
                            "video_name": video_name,
                            "src_path": src_path,
                            "dst_path": dst_path,
                        }
                    ),
                ) from exc

        tokens, limit = estimate_visual_tokens(len(batch_paths))
        logger.debug(
            "📦 Batch %d/%d | Frames=%d | Tokens=%s/%s",
            b + 1,
            num_batches,
            len(batch_paths),
            f"{tokens:,}",
            f"{limit:,}",
        )

        batch_result = process_batches(
            video_name=video_name,
            start=start,
            end=end,
            frame_paths=frame_paths,
            batch_size=batch_size,
            batch_dir=batch_dir,
            batch_paths=batch_paths,
            processor=processor,
            model=model,
            prompt_name=prompt_name,
            prompt_text=prompt_text,
            system_prompt=system_prompt,
            output_type=output_type,
            logger=logger,
        )

        all_batches.append(batch_result)
        free, total = vram_gpu()
        logger.debug(f"📊 VRAM avant release cache only : {free:.2f} Go / {total:.2f} Go")
        release_gpu_memory(logger=logger)
        if get_settings().generate_keywords.backend == "transformers":
            free, total = vram_gpu()
            logger.debug(f"🧹 all_batches : {all_batches}")
            logger.debug(
                "🧹 VRAM nettoyée ('cache_only') → VRAM libre : %.2f Go / %.2f Go",
                free,
                total,
            )
        # delete_frames(batch_dir)

    return all_batches


def merge_description(batches: list[AIResult]) -> str | None:
    descriptions = [batch["description"] for batch in batches if batch.get("description")]
    return descriptions[-1] if descriptions else None


def merge_category(batches: list[AIResult]) -> str | None:
    categories: list[str] = []

    for batch in batches:
        category = normalize_category(batch.get("category"))
        if category:
            categories.append(category)

    if not categories:
        return None

    return Counter(categories).most_common(1)[0][0]


def merge_dual_ratings(batches: list[AIResult]) -> tuple[float | None, float | None]:
    """
    Calcule la moyenne des quality_rating et interest_rating à partir des résultats IA par batch.
    """
    qualities: list[float] = []
    interests: list[float] = []

    for batch in batches:
        q = batch.get("quality_rating")
        i = batch.get("interest_rating")

        if isinstance(q, (int | float)):
            qualities.append(float(q))

        if isinstance(i, (int | float)):
            interests.append(float(i))

    quality_avg = sum(qualities) / len(qualities) if qualities else None
    interest_avg = sum(interests) / len(interests) if interests else None

    return quality_avg, interest_avg


def merge_keywords(batches: list[AIResult], logger: LoggerProtocol | None = None) -> list[str]:
    from IA.keywords.utils.analyze_utils import merge_keywords_across_batches
    from IA.keywords.utils.keyword_normalizer import KeywordNormalizer

    if not any(batch.get("keywords") for batch in batches):
        return []
    settings = get_settings().keyword_normalizer
    normalizer = KeywordNormalizer(
        model_name=settings.model_name_key,
        threshold=settings.similarity_threshold,
        mode=settings.mode,
        logger=logger,
    )
    _, keywords = merge_keywords_across_batches(
        batches,
        normalizer=normalizer,
        logger=logger,
        min_batch_occurrences=settings.min_batch_occurrences,
    )
    return keywords


def run_ai_pipeline_v25(
    *,
    video_name: str,
    start: float,
    end: float,
    frame_paths: list[str],
    batch_size: int,
    processor: ProcessorMixin | None,
    model: PreTrainedModel | None,
    categ: str | None = None,
    analyzetype: str = "full",
    logger: LoggerProtocol,
) -> AIContext:
    context = AIContext()

    categ = normalize_category(categ)
    if categ:
        context.category = categ
    else:
        # ===== PASSAGE 1 : description + catégorie =====
        logger.debug("🧠 IA Pass 1 — Description + Catégorie")

        pass1_batches = run_prompt_on_batches(
            video_name=video_name,
            start=start,
            end=end,
            frame_paths=frame_paths,
            batch_size=batch_size,
            processor=processor,
            model=model,
            output_type=AIOutputType.SCENE_ANALYSIS,
            prompt_name="keywords",
            system_prompt="system_keywords",
            logger=logger,
        )

        for i, batch in enumerate(pass1_batches):
            logger.debug(
                "🧪 Batch %d → description=%s | keywords=%s",
                i,
                batch.get("description"),
                batch.get("keywords"),
            )
        context.description = merge_description(pass1_batches) or ""
        context.category = merge_category(pass1_batches)

        logger.debug(
            "🧠 Pass 1 result → category=%s",
            context.category,
        )

    if not context.category:
        logger.warning("⚠️ Aucune catégorie détectée, on arrête le pipeline IA ici.")
        return context

    else:
        if analyzetype == "full":
            # ===== PASSAGE 2 : keywords guidés =====
            logger.debug("🧠 IA Pass 2 — Keywords guidés : %s", context.category)

            forced_category = categ is not None
            prompt_text = build_category_prompt(context.category, PROMPTS, forced=forced_category)
            output_type = AIOutputType.FORCED_CATEGORY_KEYWORDS if forced_category else AIOutputType.KEYWORD_ANALYSIS
            logger.debug(
                "IA Pass 2 — début du prompt envoyé (200 caractères max) : %r",
                prompt_text[:200],
            )

            pass2_batches = run_prompt_on_batches(
                video_name=video_name,
                start=start,
                end=end,
                frame_paths=frame_paths,
                batch_size=batch_size,
                processor=processor,
                model=model,
                output_type=output_type,
                prompt_name=context.category,
                prompt_text=prompt_text,
                system_prompt="system_keywords",
                logger=logger,
            )
            if not forced_category:
                for batch_number, batch in enumerate(pass2_batches, start=1):
                    category_match = batch.get("category_match")
                    logger.debug(
                        "IA Pass 2 — lot %d/%d : category_match=%s",
                        batch_number,
                        len(pass2_batches),
                        "absent ou invalide" if category_match is None else str(category_match).lower(),
                    )
                    if category_match is False:
                        raise CategoryMismatchError(context.category, batch_number)

                if pass2_batches and all(batch.get("category_match") is True for batch in pass2_batches):
                    context.category_match = True

            context.description = merge_description(pass2_batches) or ""
            context.keywords = merge_keywords(pass2_batches, logger=logger)
            for i, batch in enumerate(pass2_batches):
                logger.debug(
                    "🧪 Batch %d → description=%s | keywords=%s",
                    i,
                    batch.get("description"),
                    batch.get("keywords"),
                )
        else:
            logger.debug("🧠 IA Pass 2 skipped (analyzetype=%s)", analyzetype)

    if (not context.quality_rating and not context.interest_rating) or analyzetype == "ratings":
        # ===== PASSAGE 3 : Ratings =====
        logger.debug("🧠 IA Pass 3 — Ratings")

        pass3_batches = run_prompt_on_batches(
            video_name=video_name,
            start=start,
            end=end,
            frame_paths=frame_paths,
            batch_size=batch_size,
            processor=processor,
            model=model,
            output_type=AIOutputType.SCENE_RATING,
            prompt_name="rating",
            system_prompt="system_keywords",
            logger=logger,
        )
        context.quality_rating, context.interest_rating = merge_dual_ratings(pass3_batches)

        for i, batch in enumerate(pass3_batches):
            logger.debug(
                "🧪 Batch %d → quality_rating=%.2f | interest_rating=%.2f",
                i,
                batch.get("quality_rating"),
                batch.get("interest_rating"),
            )

    return context


def is_empty(value: str | None) -> bool:
    return value is None or not value.strip()


def compute_final_rating(
    quality: float | None,
    interest: float | None,
    *,
    quality_weight: float = 0.4,
    interest_weight: float = 0.6,
) -> float | None:
    if quality is None or interest is None:
        return None

    total_weight = quality_weight + interest_weight
    if total_weight <= 0:
        return None

    return (quality * quality_weight + interest * interest_weight) / total_weight * 2.0

"""
Extraction de mots-clés pour un segment vidéo via Qwen3-VL-4B-Thinking-abliterated (Hugging Face), avec les mêmes
paramètres que le node ComfyUI.
"""

from __future__ import annotations

import json
from typing import cast

from IA.keywords.utils.ai_result import AIOutputType, AIResult
from shared.models.exceptions import CutMindError, ErrCode, get_step_ctx


def normalize_category(category: str | None) -> str | None:
    if not isinstance(category, str):
        return None
    category = category.strip()
    return None if category.lower() in {"", "none", "null"} else category


def parse_json_ai_output(
    decoded_text: str,
    output_type: AIOutputType,
) -> AIResult:
    try:
        data = json.loads(decoded_text)

        if not isinstance(data, dict):
            raise CutMindError(
                "❌ AI output is not a JSON object.",
                code=ErrCode.IAERROR,
                ctx=get_step_ctx({"decoded_text": decoded_text}),
            )

        result: AIResult = {}

        if output_type in (
            AIOutputType.SCENE_ANALYSIS,
            AIOutputType.KEYWORD_ANALYSIS,
            AIOutputType.FORCED_CATEGORY_KEYWORDS,
        ):
            description = data.get("description")
            if isinstance(description, str) and description.strip():
                result["description"] = description.strip()
            category = data.get("category")
            if "category" in data:
                result["category"] = normalize_category(category)

            evidence = data.get("evidence")
            if output_type == AIOutputType.SCENE_ANALYSIS and isinstance(evidence, dict):
                evidence_type = evidence.get("evidence_type")
                observations = evidence.get("observations")
                alternatives = evidence.get("alternative_categories")
                uncertainties = evidence.get("uncertainties")
                if isinstance(evidence_type, str) and all(
                    isinstance(values, list) and all(isinstance(value, str) for value in values)
                    for values in (observations, alternatives, uncertainties)
                ):
                    result["evidence"] = {
                        "observations": cast(list[str], observations),
                        "evidence_type": evidence_type,
                        "alternative_categories": cast(list[str], alternatives),
                        "uncertainties": cast(list[str], uncertainties),
                    }

            category_match = data.get("category_match")
            if output_type == AIOutputType.KEYWORD_ANALYSIS and not isinstance(category_match, bool):
                raise CutMindError(
                    "Réponse mots-clés : category_match doit être un booléen JSON.",
                    code=ErrCode.IAERROR,
                    ctx=get_step_ctx(),
                )
            if output_type != AIOutputType.FORCED_CATEGORY_KEYWORDS and isinstance(category_match, bool):
                result["category_match"] = category_match

            keywords = data.get("keywords")
            if isinstance(keywords, list):
                result["keywords"] = [str(k).strip() for k in keywords if str(k).strip()]

        elif output_type == AIOutputType.SCENE_RATING:
            quality = data.get("quality_rating")
            interest = data.get("interest_rating")

            if isinstance(quality, (int | float)) and isinstance(interest, (int | float)):
                quality_f = max(1.0, min(5.0, float(quality)))
                interest_f = max(1.0, min(10.0, float(interest)))

                result["quality_rating"] = quality_f
                result["interest_rating"] = interest_f

        else:
            raise CutMindError(
                f"❌ Unsupported AI output type: {output_type}",
                code=ErrCode.IAERROR,
                ctx=get_step_ctx(),
            )

        return result

    except json.JSONDecodeError as exc:
        raise CutMindError(
            "❌ Model did not return valid JSON.",
            code=ErrCode.IAERROR,
            ctx=get_step_ctx({"decoded_text": decoded_text}),
        ) from exc

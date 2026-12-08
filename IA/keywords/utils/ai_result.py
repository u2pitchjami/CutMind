from enum import StrEnum
from typing import TypedDict


class CategoryEvidence(TypedDict):
    observations: list[str]
    evidence_type: str
    alternative_categories: list[str]
    uncertainties: list[str]


class AIResult(TypedDict, total=False):
    description: str | None
    category: str | None
    evidence: CategoryEvidence
    category_match: bool
    keywords: list[str] | None
    quality_rating: float | None
    interest_rating: float | None


class AIOutputType(StrEnum):
    SCENE_ANALYSIS = "scene_analysis"
    KEYWORD_ANALYSIS = "keyword_analysis"
    FORCED_CATEGORY_KEYWORDS = "forced_category_keywords"
    SCENE_RATING = "scene_rating"

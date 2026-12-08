"""Vérification des dépendances du backend local, facultatives avec Ollama."""

from importlib.util import find_spec
import sys

from shared.models.exceptions import CutMindError, ErrCode


def require_transformers(*, embeddings: bool = False) -> None:
    packages = ("torch", "sentence_transformers") if embeddings else ("torch", "transformers", "qwen_vl_utils")
    missing = [name for name in packages if name not in sys.modules and find_spec(name) is None]
    if missing:
        raise CutMindError(
            "Backend Transformers indisponible : "
            + ", ".join(missing)
            + ". Utilisez le backend ollama ou une image avec les dépendances Transformers.",
            code=ErrCode.MODEL,
        )

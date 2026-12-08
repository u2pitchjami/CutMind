"""2025-08-20 - module config en lien avec env."""

# config.py
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from dotenv import load_dotenv

# Chargement du .env
load_dotenv("/app/config/.env")


class ConfigError(Exception):
    """
    Erreur de configuration (.env / variables d'environnement).
    """


# --- Fonctions utilitaires ---


def get_required(key: str) -> str:
    """
    Récupère la valeur d'une variable env requise.

    Lève ConfigError si absente.
    """
    value = os.getenv(key)
    if value is None:
        raise ConfigError(f"[CONFIG ERROR] La variable {key} est requise mais absente.")
    return value


def get_bool(key: str, default: str = "false") -> bool:
    """
    Retourne la variable env convertie en booléen.
    """
    return os.getenv(key, default).lower() in ("true", "1", "yes", "y")


def get_str(key: str, default: str = "") -> str:
    """
    Retourne la variable env sous forme de chaîne.
    """
    return os.getenv(key, default)


def get_int(key: str, default: int = 0) -> int:
    """
    Retourne la variable env convertie en entier.

    Lève ConfigError si conversion impossible.
    """
    raw = os.getenv(key, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"[CONFIG ERROR] La variable {key} doit être un entier (valeur: {raw!r}).") from exc


def get_float(key: str, default: float = 0.0) -> float:
    """
    Retourne la variable env convertie en float.

    Lève ConfigError si conversion impossible.
    """
    raw = os.getenv(key, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"[CONFIG ERROR] La variable {key} doit être un float (valeur: {raw!r}).") from exc


def get_path_required(key: str) -> str:
    """
    Retourne un chemin (str) *existant* lu depuis l'env.

    Lève ConfigError si absent ou inexistant.
    """

    value = get_required(key).strip()
    abs_path = str(value)
    if not Path(abs_path).exists():
        raise ConfigError(f"[CONFIG ERROR] {key} pointe vers un chemin inexistant: {abs_path}")
    return abs_path


def load_prompts() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("dynamic_prompts", PROMPT_PATH)
    if spec:
        module = importlib.util.module_from_spec(spec)
        if spec.loader is None:
            raise ImportError(f"Unable to load prompts from {PROMPT_PATH}")
        spec.loader.exec_module(module)
        prompts = dict(getattr(module, "PROMPTS", {}))
        for name in ("CATEGORY_VALIDATION_PROMPT", "CATEGORY_FORCED_PROMPT"):
            if hasattr(module, name):
                prompts[name] = getattr(module, name)
        return prompts
    raise ImportError(f"Unable to load prompts from {PROMPT_PATH}")


# --- Variables d'environnement accessibles globalement ---

USE_SCENE_DETECTION_V2: bool = get_bool("USE_SCENE_DETECTION_V2", "false")

# ENHANCER
INPUT_DIR: Path = Path(get_path_required("INPUT_DIR"))
OUTPUT_DIR: Path = Path(get_path_required("OUTPUT_DIR"))

TEMP_DIR: Path = Path(get_path_required("TEMP_DIR"))
TEMP_AUDIO_DIR: Path = Path(get_path_required("TEMP_AUDIO_DIR"))
TEMP_FRAMES_INPUT_DIR: Path = Path(get_path_required("TEMP_FRAMES_INPUT_DIR"))
TEMP_FRAMES_RIFE_DIR: Path = Path(get_path_required("TEMP_FRAMES_RIFE_DIR"))
TEMP_FRAMES_UPSCALED_DIR: Path = Path(get_path_required("TEMP_FRAMES_UPSCALED_DIR"))

REALESRGAN_MODEL_DIR: Path = Path(get_path_required("REALESRGAN_MODEL_DIR"))
RIFE_MODEL_DIR: Path = Path(get_path_required("RIFE_MODEL_DIR"))
REALESRGAN_BIN: Path = Path(get_path_required("REALESRGAN_BIN"))
RIFE_BIN: Path = Path(get_path_required("RIFE_BIN"))

TRASH_DIR: Path = Path(get_str("TRASH_DIR", ".trash"))

# LOGS
LOG_FILE_PATH = get_str("LOG_FILE_PATH", "logs")
LOG_ROTATION_DAYS = get_int("LOG_ROTATION_DAYS", 100)
LOG_LEVEL: str = get_str("LOG_LEVEL", "INFO").upper()
LOG_SPLIT_LEVELS = get_bool("LOG_SPLIT_LEVELS", "false")

# DEV
DEV_SRC = get_str("DEV_SRC")
DEV_DST = get_str("DEV_DST")
DEV_MODE = get_str("DEV_MODE")

# DB
DB_HOST = str(get_required("DB_HOST"))
DB_PORT = int(get_int("DB_PORT"))
DB_USER = str(get_required("DB_USER"))
DB_PASSWORD = str(get_required("DB_PASSWORD"))
DB_NAME = str(get_required("DB_NAME"))

# MANUAL CSV
MANUAL_CSV_PATH = get_str("MANUAL_CSV_PATH")
MANUAL_CSV_CUT_PATH = get_str("MANUAL_CSV_CUT_PATH")
CSV_LOG_PATH = get_str("CSV_LOG_PATH")
CSV_ARCHIVE_PATH: Path = Path(get_str("CSV_ARCHIVE_PATH", ".csv_archive"))

# SMARTCUT
IMPORT_DIR_SC: Path = Path(get_path_required("IMPORT_DIR_SC"))
WORK_DIR_SC: Path = Path(get_path_required("WORK_DIR_SC"))
_import_queue_dir = get_str("CUTMIND_IMPORT_QUEUE_DIR").strip()
CUTMIND_IMPORT_QUEUE_DIR = Path(_import_queue_dir) if _import_queue_dir else None
TRASH_DIR_SC: Path = Path(get_str("TRASH_DIR_SC", ".trash"))
ERROR_DIR_SC: Path = Path(get_str("ERROR_DIR_SC", ".error"))
OUTPUT_DIR_SC: Path = Path(get_path_required("OUTPUT_DIR_SC"))
POST_CUT_DIR_SC: Path = Path(get_str("POST_CUT_DIR_SC", ".post_cut"))

# IA
TMP_FRAMES_DIR_SC: Path = Path(get_str("TMP_FRAMES_DIR_SC", ".tmp_frames"))
BATCH_FRAMES_DIR_SC: Path = Path(get_str("BATCH_FRAMES_DIR_SC", ".batches"))
MULTIPLE_FRAMES_DIR_SC: Path = Path(get_str("MULTIPLE_FRAMES_DIR_SC", ".multiple"))

KW_CACHE_FILE_SC = Path(get_str("KW_CACHE_FILE_SC"))
KW_MAPPING_FILE_SC = Path(get_path_required("KW_MAPPING_FILE_SC"))
KW_FORBIDDEN_FILE_SC = Path(get_str("KW_FORBIDDEN_FILE_SC"))

PROMPT_PATH: str = get_str("PROMPT_PATH", "/app/config/prompts.py")
PROMPTS = load_prompts()

MIN_CONFIDENCE = get_float("MIN_CONFIDENCE", 0.6)

# CUTMIND BASE
CUTMIND_BASEDIR = Path(get_path_required("CUTMIND_BASEDIR"))
_pending_validation_dir = get_str("CUTMIND_PENDING_VALIDATION_DIR").strip()
CUTMIND_PENDING_VALIDATION_DIR = Path(_pending_validation_dir) if _pending_validation_dir else None

# COMPIL
TEMP_COMPIL = Path(get_str("TEMP_COMPIL", ".temp_compil"))
TEMPLATES_COMPIL = Path(get_str("TEMPLATES_COMPIL", ".templates"))
EXPORTS_COMPIL = Path(get_str("EXPORTS_COMPIL", ".exports"))

# 🎨 ANSI Colors
COLOR_RESET = "\033[0m"
COLOR_BLUE = "\033[94m"
COLOR_GREEN = "\033[92m"
COLOR_YELLOW = "\033[93m"
COLOR_RED = "\033[91m"
COLOR_PURPLE = "\033[95m"
COLOR_CYAN = "\033[96m"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
TRASH_DIR.mkdir(parents=True, exist_ok=True)
REALESRGAN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
RIFE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
TEMP_FRAMES_INPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_FRAMES_RIFE_DIR.mkdir(parents=True, exist_ok=True)
TEMP_FRAMES_UPSCALED_DIR.mkdir(parents=True, exist_ok=True)
IMPORT_DIR_SC.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR_SC.mkdir(parents=True, exist_ok=True)
TMP_FRAMES_DIR_SC.mkdir(parents=True, exist_ok=True)
BATCH_FRAMES_DIR_SC.mkdir(parents=True, exist_ok=True)
MULTIPLE_FRAMES_DIR_SC.mkdir(parents=True, exist_ok=True)
KW_CACHE_FILE_SC.touch(exist_ok=True)
KW_MAPPING_FILE_SC.touch(exist_ok=True)
KW_FORBIDDEN_FILE_SC.touch(exist_ok=True)
TRASH_DIR_SC.mkdir(parents=True, exist_ok=True)
ERROR_DIR_SC.mkdir(parents=True, exist_ok=True)
Path(LOG_FILE_PATH).mkdir(parents=True, exist_ok=True)
CSV_ARCHIVE_PATH.mkdir(parents=True, exist_ok=True)

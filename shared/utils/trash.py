""" """

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
from uuid import uuid4

from shared.models.exceptions import CutMindError, ErrCode, get_step_ctx
from shared.utils.logger import LoggerProtocol, ensure_logger


def cleanup_processing_dirs(
    temp_dirs: list[Path],
    keep_temp_files: bool = False,
    logger: LoggerProtocol | None = None,
) -> tuple[int, int]:
    """
    Clean processing directories content.

    Returns:
        tuple[int, int]:
            files_deleted,
            directories_deleted
    """
    logger = ensure_logger(
        logger,
        __name__,
    )

    files_deleted = 0
    directories_deleted = 0

    if keep_temp_files:
        logger.info("KEEP_TEMP_FILES=true → nettoyage ignoré")
        return files_deleted, directories_deleted

    for temp_dir in temp_dirs:
        if not temp_dir.exists():
            continue

        logger.info(
            "Nettoyage : %s",
            temp_dir,
        )

        try:
            for item in temp_dir.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                    directories_deleted += 1

                else:
                    item.unlink()
                    files_deleted += 1

            logger.info(
                "✅ Nettoyage terminé : %s (files=%s dirs=%s)",
                temp_dir,
                files_deleted,
                directories_deleted,
            )

        except Exception as exc:
            logger.warning(
                "Erreur nettoyage %s : %s",
                temp_dir,
                exc,
            )

    return files_deleted, directories_deleted


def delete_files(path: Path, ext: str = "*.jpg") -> None:
    for file in Path(path).glob(ext):
        # logger.debug(f"🧹 Vérifié : {file.name}")
        try:
            file.unlink()
            # logger.debug(f"🧹 Supprimé : {file.name}")
        except Exception as exc:
            raise CutMindError(
                "❌ Erreur inatendue lors de la suppression.",
                code=ErrCode.UNEXPECTED,
                ctx=get_step_ctx({"path": path, "file": file.name}),
            ) from exc


def move_to_trash(file_path: Path, trash_root: Path) -> Path:
    """
    Déplace un fichier vers la corbeille (trash/YYYY-MM-DD/).

    Renvoie le chemin final. Lève CutMindError en cas d'échec.
    """
    if not file_path.exists():
        raise CutMindError(
            "Fichier introuvable lors du move_to_trash.", code=ErrCode.FILE_ERROR, ctx={"file_path": str(file_path)}
        )

    try:
        date_dir = trash_root / datetime.now().strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)

        dest_path = date_dir / file_path.name
        if file_path.absolute() == dest_path.absolute():
            return dest_path
        if dest_path.exists() or dest_path.is_symlink():
            suffix = "" if file_path.is_dir() else file_path.suffix
            stem = file_path.name if not suffix else file_path.stem
            dest_path = date_dir / f"{stem}-{uuid4().hex}{suffix}"

        shutil.move(str(file_path), dest_path)
        return dest_path

    except Exception as exc:  # pylint: disable=broad-except
        raise CutMindError(
            "Impossible de déplacer le fichier vers la corbeille.",
            code=ErrCode.FILE_ERROR,
            ctx=get_step_ctx({"file_path": str(file_path), "trash_root": str(trash_root)}),
        ) from exc


def purge_old_trash(trash_root: Path, days: int = 7, logger: LoggerProtocol | None = None) -> None:
    logger = ensure_logger(logger, __name__)
    now = datetime.now()
    for folder in trash_root.iterdir():
        if folder.is_dir():
            try:
                date = datetime.strptime(folder.name, "%Y-%m-%d")
                if (now - date).days > days:
                    shutil.rmtree(folder)
                    logger.info(f"🧹 Corbeille purgée : {folder}")
            except ValueError:
                continue

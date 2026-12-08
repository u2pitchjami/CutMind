from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shared.utils.logger import LoggerProtocol


VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".wmv", ".flv", ".webm", ".mpeg", ".mpg", ".m4v"})
RETRY_DELAY_SECONDS = 300


@dataclass
class Transfer:
    name: str
    size: int
    inode: int
    mtime_ns: int
    published: bool = False


@dataclass
class DailyImport:
    date: str
    remaining: int
    complete: bool = False
    transfer: Transfer | None = None


class ImportQueue:
    def __init__(
        self,
        source: Path,
        destination: Path,
        state_path: Path,
        ratio: float,
        start_hour: int,
        logger: LoggerProtocol,
        *,
        min_free_bytes: int,
    ) -> None:
        self.source = source
        self.destination = destination
        self.state_path = state_path
        self.ratio = ratio
        self.start_hour = start_hour
        self.min_free_bytes = min_free_bytes
        self.logger = logger
        self._retry_at = 0.0
        self._blocked_name: str | None = None

    def run_if_due(self, now: datetime | None = None) -> str | None:
        """Retourne le nom d'un éventuel import que SmartCut doit laisser en place."""
        if time.monotonic() < self._retry_at:
            return self._blocked_name

        try:
            with self.state_path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    state = self._load()
                    return state.transfer.name if state and state.transfer else None
                self._run(now or datetime.now())
        except (OSError, ValueError, TypeError) as exc:
            self._retry_at = time.monotonic() + RETRY_DELAY_SECONDS
            self.logger.warning("Import automatique SmartCut en échec, nouvel essai dans 5 min : %s", exc)
        return self._blocked_name

    def _load(self) -> DailyImport | None:
        try:
            data = json.loads(self.state_path.read_text())
        except FileNotFoundError:
            return None
        transfer = data.pop("transfer", None)
        return DailyImport(**data, transfer=Transfer(**transfer) if transfer is not None else None)

    def _save(self, state: DailyImport) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        with tmp.open("w") as stream:
            json.dump(asdict(state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(self.state_path)

    def _available_budget(self) -> int:
        free = shutil.disk_usage(self.destination).free
        return max(0, min(int(free * self.ratio), free - self.min_free_bytes))

    def _run(self, now: datetime) -> None:
        state = self._load()
        today = now.date().isoformat()
        if state and state.transfer:
            self._finish_transfer(state)
        if now.hour < self.start_hour:
            return
        if state is None or state.date != today:
            state = DailyImport(date=today, remaining=self._available_budget())
            self._save(state)
        if state.complete:
            return
        if state.remaining <= 0:
            self.logger.info("Aucun espace disponible pour le lot d’import SmartCut du jour.")
            state.complete = True
            self._save(state)
            return

        source_root = self.source.resolve()
        dest_root = self.destination.resolve()
        if source_root == dest_root or source_root.is_relative_to(dest_root) or dest_root.is_relative_to(source_root):
            raise ValueError("La file d'import et le dossier imports doivent être séparés")
        for source in sorted(self.source.iterdir()):
            if source.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            info = source.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            destination = self.destination / source.name
            if destination.exists() or destination.is_symlink():
                self.logger.warning("Import ignoré, fichier déjà présent : %s", destination)
                continue
            if not 0 < info.st_size <= min(state.remaining, self._available_budget()):
                continue
            state.transfer = Transfer(source.name, info.st_size, info.st_ino, info.st_mtime_ns)
            self._save(state)
            self._finish_transfer(state)

        state.complete = True
        self._save(state)

    @staticmethod
    def _matches(info: os.stat_result, transfer: Transfer) -> bool:
        return (info.st_size, info.st_ino, info.st_mtime_ns) == (transfer.size, transfer.inode, transfer.mtime_ns)

    def _finish_transfer(self, state: DailyImport) -> None:
        transfer = state.transfer
        assert transfer is not None
        self._blocked_name = transfer.name
        source = self.source / transfer.name
        destination = self.destination / transfer.name
        staging = self.destination / ".cutmind-import-queue.partial"
        if not transfer.published:
            if destination.exists() or destination.is_symlink():
                if destination.is_symlink() or not staging.exists() or not destination.samefile(staging):
                    self.logger.warning("Import ignoré, fichier déjà présent : %s", destination)
                    staging.unlink(missing_ok=True)
                    state.transfer = None
                    self._save(state)
                    self._blocked_name = None
                    return
            else:
                staging.unlink(missing_ok=True)
                try:
                    info = source.lstat()
                except FileNotFoundError:
                    info = None
                if info is None or not stat.S_ISREG(info.st_mode) or not self._matches(info, transfer):
                    state.transfer = None
                    self._save(state)
                    self._blocked_name = None
                    return
                if transfer.size > self._available_budget():
                    raise OSError("Espace disponible insuffisant pour reprendre le transfert")
                with source.open("rb") as src, staging.open("xb") as dst:
                    # La taille enregistrée borne la copie même si la source est modifiée.
                    remaining = transfer.size
                    while remaining:
                        block = src.read(min(remaining, 1024 * 1024))
                        if not block:
                            break
                        dst.write(block)
                        remaining -= len(block)
                    if remaining or not self._matches(source.stat(), transfer):
                        raise OSError(f"Source modifiée pendant la copie : {source}")
                    dst.flush()
                    os.fsync(dst.fileno())
                # Publication atomique qui conserve un éventuel fichier importé manuellement.
                os.link(staging, destination)
            transfer.published = True
            self._save(state)

        try:
            info = source.lstat()
        except FileNotFoundError:
            pass
        else:
            if self._matches(info, transfer):
                if not destination.is_file() or not staging.exists() or not destination.samefile(staging):
                    raise OSError(f"Impossible de confirmer la publication de {destination}")
                source.unlink()
        staging.unlink(missing_ok=True)
        state.remaining -= transfer.size
        state.transfer = None
        self._save(state)
        self._blocked_name = None
        self.logger.info("Vidéo importée automatiquement : %s (%d octets)", destination.name, transfer.size)

from datetime import datetime
import errno
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from smartcut.import_queue import ImportQueue


def make_queue(tmp_path: Path, *, min_free_bytes: int = 0) -> ImportQueue:
    source = tmp_path / "queue"
    destination = tmp_path / "imports"
    source.mkdir(exist_ok=True)
    destination.mkdir(exist_ok=True)
    return ImportQueue(
        source,
        destination,
        tmp_path / "state.json",
        0.5,
        6,
        MagicMock(),
        min_free_bytes=min_free_bytes,
    )


def test_import_budget_and_daily_state_survive_restart(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    for name in ("a.mp4", "b.mkv", "c.mp4"):
        (queue.source / name).write_bytes(b"123")
    (queue.source / "notes.txt").write_text("notes")

    with patch("smartcut.import_queue.shutil.disk_usage", return_value=SimpleNamespace(free=14)):
        queue.run_if_due(datetime(2026, 12, 7, 5))
        assert not list(queue.destination.iterdir())
        queue.run_if_due(datetime(2026, 12, 7, 9))
        assert sorted(path.name for path in queue.destination.iterdir()) == ["a.mp4", "b.mkv"]

        restarted = make_queue(tmp_path)
        restarted.run_if_due(datetime(2026, 12, 7, 18))
        assert (queue.source / "c.mp4").is_file()
        restarted.run_if_due(datetime(2026, 12, 8, 6))

    assert (queue.destination / "c.mp4").read_bytes() == b"123"
    assert not (queue.source / "c.mp4").exists()
    assert (queue.source / "notes.txt").exists()


def test_import_rechecks_free_space_without_overwriting_existing_files(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    for name in ("a.mp4", "b.mp4", "c.mp4"):
        (queue.source / name).write_bytes(b"1234")
    (queue.destination / "a.mp4").write_bytes(b"existing")
    values = (20, 20, 20, 6)
    with patch("smartcut.import_queue.shutil.disk_usage", side_effect=[SimpleNamespace(free=n) for n in values]):
        queue.run_if_due(datetime(2026, 12, 7, 6))

    assert (queue.destination / "a.mp4").read_bytes() == b"existing"
    assert (queue.source / "a.mp4").exists()
    assert (queue.destination / "b.mp4").read_bytes() == b"1234"
    assert (queue.source / "c.mp4").exists()


def test_import_recovers_published_file_and_preserves_day_budget(tmp_path: Path) -> None:
    queue = make_queue(tmp_path)
    source = queue.source / "a.mp4"
    source.write_bytes(b"1234")
    (queue.source / "b.mp4").write_bytes(b"1234")
    unlink = Path.unlink

    def fail_source_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == source:
            raise OSError(errno.EIO, "simulated failure")
        unlink(path, missing_ok=missing_ok)

    now = datetime(2026, 12, 7, 6)
    with patch("smartcut.import_queue.shutil.disk_usage", return_value=SimpleNamespace(free=12)):
        with patch.object(Path, "unlink", fail_source_unlink):
            assert queue.run_if_due(now) == "a.mp4"
        assert source.exists()
        assert (queue.destination / "a.mp4").read_bytes() == b"1234"

        restarted = make_queue(tmp_path)
        assert restarted.run_if_due(now) is None

    assert not source.exists()
    assert (queue.source / "b.mp4").exists()
    assert not (queue.destination / "b.mp4").exists()
    assert not (queue.destination / ".cutmind-import-queue.partial").exists()


def test_reserve_limits_daily_budget(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, min_free_bytes=80)
    for name in ("a.mp4", "b.mp4"):
        (queue.source / name).write_bytes(b"x" * 15)

    with patch("smartcut.import_queue.shutil.disk_usage", return_value=SimpleNamespace(free=100)):
        queue.run_if_due(datetime(2026, 12, 8, 6))

    assert (queue.destination / "a.mp4").exists()
    assert (queue.source / "b.mp4").exists()


def test_reserve_prevents_retry_from_copying_when_free_space_drops(tmp_path: Path) -> None:
    queue = make_queue(tmp_path, min_free_bytes=80)
    source = queue.source / "a.mp4"
    source.write_bytes(b"x" * 15)
    now = datetime(2026, 12, 8, 6)

    # La marge disparaît après l'enregistrement du transfert.
    free_space = [SimpleNamespace(free=free) for free in (100, 100, 90)]
    with patch("smartcut.import_queue.shutil.disk_usage", side_effect=free_space):
        assert queue.run_if_due(now) == "a.mp4"

    restarted = make_queue(tmp_path, min_free_bytes=80)
    with patch("smartcut.import_queue.shutil.disk_usage", return_value=SimpleNamespace(free=79)):
        assert restarted.run_if_due(now) == "a.mp4"

    assert source.exists()
    assert not list(queue.destination.iterdir())

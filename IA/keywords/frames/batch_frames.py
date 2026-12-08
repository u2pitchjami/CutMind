"""File ordering for batches of extracted video frames."""

from pathlib import Path


def _frame_sort_key(path: Path) -> tuple[bool, int, str]:
    suffix = path.stem.rsplit("_", 1)[-1]
    if suffix.isdecimal():
        return False, int(suffix), path.name
    return True, 0, path.name


def sorted_batch_frames(frame_dir: Path, segment_id: str) -> list[Path]:
    """Sort by the timestamp suffix, which is written without zero padding."""
    return sorted(frame_dir.glob(f"{segment_id}_*.jpg"), key=_frame_sort_key)

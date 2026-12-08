from __future__ import annotations

import time
from typing import Final

from shared.services.zabbix_gpu import ZabbixGPUClient, ZabbixQueryError
from shared.utils.logger import LoggerProtocol, ensure_logger

DEFAULT_MIN_VRAM_MB: Final[int] = 8192
DEFAULT_MAX_GPU_UTIL_PERCENT: Final[int] = 50
DEFAULT_MAX_GPU_TEMP_CELSIUS: Final[int] = 82
DEFAULT_CHECK_INTERVAL_SEC: Final[int] = 5
DEFAULT_TIMEOUT_SEC: Final[int] = 360
DEFAULT_MAX_RETRIES: Final[int] = 20


def is_gpu_available(
    *,
    min_required_mb: int | None = DEFAULT_MIN_VRAM_MB,
    max_gpu_util_percent: int = DEFAULT_MAX_GPU_UTIL_PERCENT,
    max_gpu_temp_celsius: int = DEFAULT_MAX_GPU_TEMP_CELSIUS,
    logger: LoggerProtocol | None = None,
) -> bool:
    """
    Returns True if the configured metrics source reports sufficient GPU capacity.

    Missing, invalid or stale metrics return False; no CPU fallback is selected.
    Set min_required_mb=None for Ollama, which manages its own model memory.
    """
    logger = ensure_logger(logger, __name__)
    try:
        metrics = ZabbixGPUClient.from_env().read()
        free_vram, used_vram = metrics.free_mib, metrics.used_mib
        gpu_util, gpu_temp = metrics.utilization, metrics.temperature

        logger.debug(
            "[GPU CHECK] free=%.1f MiB used=%.1f MiB util=%.1f%% temp=%.1f°C",
            free_vram,
            used_vram,
            gpu_util,
            gpu_temp,
        )

        memory_available = min_required_mb is None or free_vram >= min_required_mb
        return memory_available and gpu_util <= max_gpu_util_percent and gpu_temp <= max_gpu_temp_celsius

    except ZabbixQueryError as exc:
        logger.warning("[GPU CHECK] Mesures GPU indisponibles, traitement différé : %s", exc)
        return False


def guard_gpu_or_requeue(
    min_required_mb: int | None = DEFAULT_MIN_VRAM_MB,
    check_interval_sec: int = DEFAULT_CHECK_INTERVAL_SEC,
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = DEFAULT_MAX_RETRIES,
    logger: LoggerProtocol | None = None,
) -> bool:
    """
    Ensures sufficient GPU capacity before running a GPU-only AI task.

    If GPU is unavailable:
        - waits up to timeout_sec
        - then requeues event
        - returns False

    Returns:
        True: continue processing
        False: processing stopped and possibly requeued
    """
    logger = ensure_logger(logger, __name__)
    start_time = time.monotonic()
    retry_count = 0
    while True:
        if is_gpu_available(min_required_mb=min_required_mb, logger=logger):
            return True

        elapsed = time.monotonic() - start_time

        if elapsed >= timeout_sec:
            logger.warning(
                "[GPU GUARD] Timeout reached after %.0f sec. Requeueing.",
                elapsed,
            )

            retry_count = retry_count + 1

            if retry_count > max_retries:
                logger.error(
                    "[GPU GUARD] Max retries exceeded",
                )
                return False

            return False

        logger.debug(
            "[GPU GUARD] GPU unavailable. Retrying in %d sec...",
            check_interval_sec,
        )
        time.sleep(check_interval_sec)

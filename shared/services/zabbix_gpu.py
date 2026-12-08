"""Lecture des métriques GPU par l'API Zabbix 7.0, sans dépendance GPU locale."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import time
from typing import Any

import requests


class ZabbixQueryError(RuntimeError):
    """Mesures Zabbix absentes, périmées ou invalides."""


@dataclass(frozen=True)
class GPUMetrics:
    free_mib: float
    used_mib: float
    utilization: float
    temperature: float


@dataclass(frozen=True)
class ZabbixGPUClient:
    api_url: str
    token: str = field(repr=False)
    host: str
    memory_unit: str
    max_age: float = 90
    timeout: float = 3
    free_key: str = "gpu.free"
    used_key: str = "gpu.used"
    utilization_key: str = "gpu.utilisation"
    temperature_key: str = "gpu.temp"

    @classmethod
    def from_env(cls) -> ZabbixGPUClient:
        backend = os.getenv("GPU_METRICS_BACKEND", "zabbix").strip().lower()
        if backend != "zabbix":
            raise ZabbixQueryError("GPU_METRICS_BACKEND doit valoir zabbix.")
        try:
            max_age = float(os.getenv("ZABBIX_GPU_MAX_AGE", "90"))
            timeout = float(os.getenv("ZABBIX_API_TIMEOUT", "3"))
        except ValueError as exc:
            raise ZabbixQueryError("ZABBIX_GPU_MAX_AGE et ZABBIX_API_TIMEOUT doivent être numériques.") from exc
        return cls(
            api_url=os.getenv("ZABBIX_API_URL", ""),
            token=os.getenv("ZABBIX_API_TOKEN", ""),
            host=os.getenv("ZABBIX_HOST", ""),
            memory_unit=os.getenv("ZABBIX_GPU_MEMORY_UNIT", "B"),
            max_age=max_age,
            timeout=timeout,
            free_key=os.getenv("ZABBIX_GPU_FREE_KEY", "gpu.free"),
            used_key=os.getenv("ZABBIX_GPU_USED_KEY", "gpu.used"),
            utilization_key=os.getenv("ZABBIX_GPU_UTILIZATION_KEY", "gpu.utilisation"),
            temperature_key=os.getenv("ZABBIX_GPU_TEMPERATURE_KEY", "gpu.temp"),
        )

    def read(self) -> GPUMetrics:
        factors = {
            "B": 1 / 1024**2,
            "KiB": 1 / 1024,
            "MiB": 1,
            "GiB": 1024,
            "MB": 10**6 / 1024**2,
            "GB": 10**9 / 1024**2,
        }
        if not self.api_url or not self.token or not self.host:
            raise ZabbixQueryError("Configurer ZABBIX_API_URL, ZABBIX_API_TOKEN et ZABBIX_HOST.")
        if self.memory_unit not in factors:
            raise ZabbixQueryError("Configurer ZABBIX_GPU_MEMORY_UNIT : B, KiB, MiB, GiB, MB ou GB.")
        if not math.isfinite(self.max_age) or self.max_age <= 0:
            raise ZabbixQueryError("ZABBIX_GPU_MAX_AGE doit être strictement positif.")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ZabbixQueryError("ZABBIX_API_TIMEOUT doit être strictement positif.")
        keys = (self.free_key, self.used_key, self.utilization_key, self.temperature_key)
        if any(not key.strip() for key in keys) or len(set(keys)) != 4:
            raise ZabbixQueryError("Les quatre clés des métriques GPU doivent être distinctes et non vides.")
        try:
            with requests.post(
                self.api_url,
                headers={"Authorization": f"Bearer {self.token}"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "item.get",
                    "params": {
                        "host": self.host,
                        "filter": {"key_": list(keys)},
                        "output": ["key_", "lastvalue", "lastclock", "status", "state"],
                    },
                },
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                payload: Any = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ZabbixQueryError("Impossible de lire les métriques GPU Zabbix.") from exc
        if not isinstance(payload, dict) or "error" in payload or not isinstance(payload.get("result"), list):
            raise ZabbixQueryError("Réponse API Zabbix invalide ou accès refusé.")
        values: dict[str, float] = {}
        now = time.time()
        for item in payload["result"]:
            if not isinstance(item, dict) or item.get("key_") not in keys:
                raise ZabbixQueryError("Item Zabbix inattendu.")
            key = item["key_"]
            if key in values or str(item.get("status")) != "0" or str(item.get("state")) != "0":
                raise ZabbixQueryError(f"Item Zabbix ambigu ou indisponible : {key}.")
            try:
                value = float(item["lastvalue"])
                clock = float(item["lastclock"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ZabbixQueryError(f"Valeur Zabbix invalide : {key}.") from exc
            if not math.isfinite(value) or value < 0:
                raise ZabbixQueryError(f"Valeur GPU invalide : {key}.")
            if not math.isfinite(clock) or clock <= 0 or not -5 <= now - clock <= self.max_age:
                raise ZabbixQueryError(f"Mesure Zabbix périmée ou horodatage invalide : {key}.")
            values[key] = value
        if set(values) != set(keys) or values[self.utilization_key] > 100:
            raise ZabbixQueryError("Métriques GPU Zabbix incomplètes ou invalides.")
        factor = factors[self.memory_unit]
        return GPUMetrics(
            values[self.free_key] * factor,
            values[self.used_key] * factor,
            values[self.utilization_key],
            values[self.temperature_key],
        )

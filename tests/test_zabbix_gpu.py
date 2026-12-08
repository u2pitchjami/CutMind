"""Validation des mesures Zabbix avant autorisation d'un traitement GPU."""

from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import requests

from shared.services.zabbix_gpu import GPUMetrics, ZabbixGPUClient, ZabbixQueryError
from tests.test_keywords_backends import load_isolated_module


class ZabbixGPUTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = ZabbixGPUClient("http://zabbix/api_jsonrpc.php", "test-token", "pipo-gpu", "MiB")
        self.post = self.enterContext(patch("shared.services.zabbix_gpu.requests.post"))
        self.enterContext(patch("shared.services.zabbix_gpu.time.time", return_value=1000))
        self.items = [
            {"key_": key, "lastvalue": value, "lastclock": "980", "status": "0", "state": "0"}
            for key, value in [
                ("gpu.free", "10000"),
                ("gpu.used", "6000"),
                ("gpu.utilisation", "10"),
                ("gpu.temp", "55"),
            ]
        ]
        self.response = self.post.return_value.__enter__.return_value
        self.response.json.return_value = {"result": self.items}

    def test_payload_and_values(self) -> None:
        metrics = self.client.read()
        self.assertEqual(
            (metrics.free_mib, metrics.used_mib, metrics.utilization, metrics.temperature), (10000, 6000, 10, 55)
        )
        kwargs = self.post.call_args.kwargs
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer test-token"})
        self.assertEqual(kwargs["json"]["method"], "item.get")
        self.assertEqual(kwargs["json"]["params"]["host"], "pipo-gpu")
        self.assertNotIn("test-token", repr(self.client))

    def test_environment_configuration_and_custom_keys(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ZABBIX_API_URL": self.client.api_url,
                "ZABBIX_API_TOKEN": "test-token",
                "ZABBIX_HOST": "pipo-gpu",
                "ZABBIX_GPU_MEMORY_UNIT": "MiB",
                "ZABBIX_GPU_FREE_KEY": "custom.free",
            },
            clear=True,
        ):
            client = ZabbixGPUClient.from_env()
            self.items[0]["key_"] = "custom.free"
            self.assertEqual(client.read().free_mib, 10000)
            self.assertIn("custom.free", self.post.call_args.kwargs["json"]["params"]["filter"]["key_"])
        self.post.reset_mock()
        with patch.dict(os.environ, {"GPU_METRICS_BACKEND": "unsupported"}):
            with self.assertRaises(ZabbixQueryError):
                ZabbixGPUClient.from_env()
        self.post.assert_not_called()

    def test_bytes_are_converted_to_mib(self) -> None:
        metrics = replace(self.client, memory_unit="B").read()
        self.assertEqual(metrics.free_mib, 10000 / 1024**2)

    def test_missing_duplicate_disabled_or_unsupported_item(self) -> None:
        for items in [
            self.items[:-1],
            [*self.items, self.items[0]],
            [{**self.items[0], "status": "1"}, *self.items[1:]],
            [{**self.items[0], "state": "1"}, *self.items[1:]],
        ]:
            with self.subTest(items=items):
                self.response.json.return_value = {"result": items}
                with self.assertRaises(ZabbixQueryError):
                    self.client.read()

    def test_stale_future_and_invalid_values(self) -> None:
        for override in [
            {"lastclock": "900"},
            {"lastclock": "1010"},
            {"lastclock": "nan"},
            {"lastclock": "0"},
            {"lastvalue": "nan"},
            {"lastvalue": "-1"},
            {"lastvalue": ""},
        ]:
            with self.subTest(override=override):
                self.response.json.return_value = {"result": [{**self.items[0], **override}, *self.items[1:]]}
                with self.assertRaises(ZabbixQueryError):
                    self.client.read()

    def test_invalid_configuration_and_api_errors(self) -> None:
        for client in [
            replace(self.client, token=""),
            replace(self.client, memory_unit=""),
            replace(self.client, max_age=float("nan")),
        ]:
            with self.assertRaises(ZabbixQueryError):
                client.read()
        self.post.assert_not_called()
        for response in [{"error": {"data": "Denied"}}, {"result": {}}, []]:
            self.response.json.return_value = response
            with self.assertRaises(ZabbixQueryError):
                self.client.read()
        self.post.side_effect = requests.Timeout()
        with self.assertRaises(ZabbixQueryError):
            self.client.read()


class ZabbixGuardTests(unittest.TestCase):
    def test_guard_uses_zabbix_thresholds_and_rejects_failed_read(self) -> None:
        guard = load_isolated_module(
            "shared/services/gpu_guard.py",
            {
                "shared.utils.logger": SimpleNamespace(LoggerProtocol=object, ensure_logger=lambda *_: MagicMock()),
            },
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(guard.ZabbixGPUClient, "read", return_value=GPUMetrics(10000, 6000, 10, 55)) as read,
        ):
            self.assertTrue(guard.is_gpu_available())
            for metrics in [
                GPUMetrics(8000, 8000, 10, 55),
                GPUMetrics(10000, 6000, 51, 55),
                GPUMetrics(10000, 6000, 10, 83),
            ]:
                read.return_value = metrics
                self.assertFalse(guard.is_gpu_available())
            read.return_value = GPUMetrics(1, 15999, 10, 55)
            self.assertTrue(guard.is_gpu_available(min_required_mb=None))
            self.assertTrue(guard.guard_gpu_or_requeue(min_required_mb=None))
            for metrics in [GPUMetrics(1, 15999, 51, 55), GPUMetrics(1, 15999, 10, 83)]:
                read.return_value = metrics
                self.assertFalse(guard.is_gpu_available(min_required_mb=None))
            read.side_effect = ZabbixQueryError("Mesure périmée")
            self.assertFalse(guard.is_gpu_available())
            self.assertFalse(guard.is_gpu_available(min_required_mb=None))

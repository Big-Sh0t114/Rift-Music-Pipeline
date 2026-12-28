import hashlib
import io
import os
import socket
import ssl
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError, URLError

from music_runtime.installer import RuntimeInstaller
from music_runtime.scripts import fetch_asset
from music_runtime.settings import PipelineError, load_settings


class AssetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.inst = RuntimeInstaller(load_settings(self.root))
        self.addAsyncCleanup(self.inst.close)
        self.models = self.inst.manifest["models"]

    async def test_offline_uvr_metadata_and_repair(self):
        # Missing network weights are the first thing that could need a download.
        files = {item["name"]: item for entry in self.models.values() for item in entry["files"]}
        configs = [v for k, v in files.items() if k.endswith((".json", ".yaml"))]
        self.assertEqual(len(configs), 4)
        for item in configs:
            target = self.root / item["name"]
            args = (target, item["sha256"], item["size_bytes"])
            self.assertTrue(self.inst._install_uvr_config(*args))
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), item["sha256"])
            with patch("os.replace", side_effect=AssertionError("unnecessary write")):
                self.assertTrue(self.inst._install_uvr_config(*args))
            target.write_bytes(b"corrupt")
            self.assertFalse(self.inst._install_uvr_config(target, "0" * 64, item["size_bytes"]))
            self.assertEqual(target.read_bytes(), b"corrupt")
            self.assertTrue(self.inst._install_uvr_config(*args))
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), item["sha256"])

    async def test_download_errors_only_report_safe_details(self):
        url = "https://assets.example/path?signature=SECRET"
        for label, code, expected in (
            ("http_403", "http", "HTTP 403"), ("dns", "dns", "DNS"), ("mismatch", "mismatch", "SHA-256"),
            ("http_403 SECRET", "failed", "退出码"),
        ):
            result = subprocess.CompletedProcess([], 2, label + "\n", url)
            with (
                patch.dict(os.environ, HTTPS_PROXY="https://SECRET@proxy.example"),
                patch.object(self.inst, "_run_capture", new_callable=AsyncMock, return_value=result) as run,
                self.assertRaises(PipelineError) as error,
            ):
                await self.inst._fetch_asset(url, self.root / "model.ckpt", "0" * 64, 10)
            self.assertEqual(run.await_args.kwargs["env"]["HTTPS_PROXY"], "https://SECRET@proxy.example")
            self.assertEqual(error.exception.code, "asset_download_" + code)
            for value in ("model.ckpt", "assets.example", expected):
                self.assertIn(value, error.exception.message)
            self.assertNotIn("SECRET", error.exception.message)

    def test_transient_failures_retry_and_redact(self):
        args = ["--target", "model", "--sha256", "0" * 64, "--url", "https://assets.example"]
        for exc, label, count in (
            (HTTPError("SECRET", 404, "SECRET", {}, None), "http_404", 1),
            (HTTPError("SECRET", 503, "SECRET", {}, None), "http_503", 3),
            (URLError(socket.gaierror("SECRET")), "dns", 3),
            (URLError(ssl.SSLError("SECRET")), "tls", 1),
            (PermissionError("SECRET"), "storage", 1),
            (TimeoutError("SECRET"), "timeout", 3),
        ):
            with (
                patch.object(fetch_asset, "download", side_effect=exc) as download,
                patch.object(fetch_asset.time, "sleep"),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(fetch_asset.main(args), 2)
            self.assertEqual(output.getvalue().strip(), label)
            self.assertEqual(download.call_count, count)

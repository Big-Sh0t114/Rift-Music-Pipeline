"""Test proxy routing using only local sockets and reserved test names."""

import asyncio
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import build_opener

from music_runtime.installer import NeteaseService, RuntimeInstaller, _NeteaseCoordinator
from music_runtime.providers.netease import NeteaseProvider
from music_runtime.runtime import MusicRuntime
from music_runtime.scripts.proxy_env import DownloadProxyHandler, download_environment, proxy_for_url
from music_runtime.settings import load_settings
from music_runtime.workers import netease_qr_login


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = load_settings(self.root)
        self.enterContext(patch.dict(os.environ))
        for key in list(os.environ):
            if key.lower().endswith("_proxy"):
                del os.environ[key]

    def test_subprocesses_preserve_proxies_and_local_exceptions(self):
        os.environ.update(
            HTTP_PROXY="http://http.invalid:8000", HTTPS_PROXY="http://https.invalid:8000",
            ALL_PROXY="http://fallback.invalid:8000", NO_PROXY="internal.example,localhost",
            NODE_PATH="ignored", NODE_OPTIONS="ignored",
        )
        installer = RuntimeInstaller(self.settings)
        self.addAsyncCleanup(installer.close)
        for env in (installer._child_env(), download_environment()):
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
                self.assertEqual(env[key], os.environ[key])
            self.assertNotIn("NODE_OPTIONS", env)
            self.assertNotIn("NODE_PATH", env)
            self.assertEqual(set(env["NO_PROXY"].split(",")), {
                "internal.example", "localhost", "127.0.0.1", "::1", "[::1]",
            })
        self.assertEqual(os.environ["NO_PROXY"], "internal.example,localhost")
        self.assertEqual(proxy_for_url("https://asset.invalid"), os.environ["HTTPS_PROXY"])
        self.assertIsNone(proxy_for_url("https://internal.example"))
        os.environ["NO_PROXY"] = "*"
        self.assertEqual(download_environment()["NO_PROXY"], "*")

    def test_all_proxy_and_loopback(self):
        os.environ["all_proxy"] = "http://proxy.invalid:8080"
        env = download_environment()
        self.assertEqual(env["HTTP_PROXY"], os.environ["all_proxy"])
        self.assertEqual(env["HTTPS_PROXY"], os.environ["all_proxy"])
        os.environ["HTTPS_PROXY"] = "http://specific.invalid:8080"
        self.assertEqual(download_environment()["HTTPS_PROXY"], os.environ["HTTPS_PROXY"])
        del os.environ["HTTPS_PROXY"]
        self.assertEqual(proxy_for_url("https://asset.invalid"), os.environ["all_proxy"])
        for host in ("localhost", "localhost.", "127.0.0.1", "127.0.0.2", "[::1]"):
            self.assertIsNone(proxy_for_url(f"http://{host}:9999/test"))

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_bat_configures_bootstrap_uv(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("start_service.bat", "qr_login.bat"):
            script = (root / name).read_text(encoding="utf8")
            self.assertLess(script.index(r"call scripts\proxy_env.bat"), script.index("uv run"))
        env = dict(os.environ, ALL_PROXY="http://fallback.invalid", HTTP_PROXY="http://custom.invalid",
                   NO_PROXY="internal.example")
        output = subprocess.check_output(
            ["cmd.exe", "/d", "/c", r"call scripts\proxy_env.bat && set HTTP_PROXY && set HTTPS_PROXY && set NO_PROXY"],
            cwd=root, env=env,
        )
        self.assertIn(b"HTTP_PROXY=http://custom.invalid", output)
        self.assertIn(b"HTTPS_PROXY=http://fallback.invalid", output)
        self.assertIn(b"NO_PROXY=internal.example,localhost,127.0.0.1,::1,[::1]", output)

    async def test_real_proxy_and_direct_local_calls(self):
        proxy_requests = []
        direct_requests = []

        async def respond(reader, writer, seen):
            try:
                seen.append(await reader.readuntil(b"\r\n\r\n"))
                body = '{"code":200,"result":{"songs":[]},"name":"网易云音乐 API"}'.encode()
                writer.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async def listen(seen):
            server = await asyncio.start_server(lambda r, w: respond(r, w, seen), "127.0.0.1", 0)
            await self.enterAsyncContext(server)
            return "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])

        proxy = await listen(proxy_requests)
        local = await listen(direct_requests)
        os.environ.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy, ALL_PROXY=proxy)
        self.settings["netease"]["base_url"] = local

        def get(url):
            with build_opener(DownloadProxyHandler()).open(url, timeout=3) as response:
                return response.read()

        await asyncio.to_thread(get, "http://asset.invalid/test")
        await asyncio.to_thread(get, local + "/test")
        provider = NeteaseProvider(self.settings)
        self.addAsyncCleanup(provider.close)
        result = await provider._api_request("login/status", {}, cookie="test=local-only")
        self.assertEqual(result["code"], 200)
        await asyncio.to_thread(netease_qr_login._request, local, "login/qr/check")
        runtime = MusicRuntime(self.settings)
        self.addAsyncCleanup(runtime.close)
        self.assertTrue(await runtime._netease_probe())
        service = NeteaseService(self.settings, _NeteaseCoordinator(self.settings))
        self.assertTrue(await service._identity_probe())
        self.assertEqual(len(direct_requests), 5)
        self.assertIn(b"test=local-only", direct_requests[1])
        self.assertEqual(len(proxy_requests), 1)
        self.assertIn(b"GET http://asset.invalid/test ", proxy_requests[0])
        self.assertNotIn(b"local-only", proxy_requests[0])

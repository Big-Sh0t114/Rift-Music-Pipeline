"""QR polling and cleanup regressions without a live account."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from music_runtime.providers.login import NeteaseLoginManager, _LoginJob
from music_runtime.workers import netease_qr_login as qr


class LoginTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "login" / "test"
        self.job.mkdir(parents=True)
        self.credential = self.root / "credentials" / "test.json"

    def test_recovers_with_same_ticket_after_scan(self):
        responses = [
            {"data": {"unikey": "ticket"}},
            {"data": {"qrurl": "https://example.invalid/login"}},
            {"code": 802},
            qr.LoginFailure("qr_check_unavailable", detail="HTTP 404"),
            {},
            {"code": 200, "data": {"code": "803", "cookie": "MUSIC_U=fixture"}},
            {"data": {"code": 200, "account": {"id": 1}}},
        ]
        with (
            patch.object(qr, "_request", side_effect=responses) as request,
            patch.object(qr, "_make_qr") as image,
            patch.object(qr.time, "sleep"),
        ):
            self.assertEqual(qr.run("http://127.0.0.1:13306", "test", self.job), 0)
        image.assert_called_once()
        keys = [c.args[2]["key"] for c in request.call_args_list if c.args[1] == "login/qr/check"]
        self.assertEqual(keys, ["ticket"] * 4)
        self.assertEqual(json.loads(self.credential.read_bytes())["cookie"], "MUSIC_U=fixture")

    def test_poll_404_is_retryable_and_redacted(self):
        with patch.object(qr, "build_opener") as opener:
            opener.return_value.open.side_effect = HTTPError("http://localhost", 404, "private", {}, None)
            with self.assertRaises(qr.LoginFailure) as caught:
                qr._poll_login("http://127.0.0.1:13306", "ticket")
        self.assertEqual(caught.exception.code, "qr_check_unavailable")
        self.assertEqual(caught.exception.detail, "HTTP 404")

    async def test_shutdown_preserves_terminal_status(self):
        for state in ("error", "success", "expired", "waiting"):
            with self.subTest(state=state):
                manager = NeteaseLoginManager({"runtime_dir": self.root})
                manager._current = _LoginJob("test", self.job, 0)
                status = self.job / "status.json"
                qr._publish(status, state, "fixture", error_code="qr_check_unavailable", detail="HTTP 404")
                await manager.shutdown()
                saved = json.loads(status.read_bytes())
                self.assertEqual(saved["status"], "cancelled" if state == "waiting" else state)
                if state == "error":
                    self.assertEqual(saved["detail"], "HTTP 404")

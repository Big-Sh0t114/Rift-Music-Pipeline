"""Check the actual Windows command lines against the shipped CLI."""

import json
import shlex
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from music_runtime.service import _launcher_token
from scripts import manage


def launcher_args(name):
    path = Path(__file__).resolve().parents[1] / name
    commands = [
        line.split("scripts/manage.py ", 1)[1]
        for line in path.read_text(encoding="utf-8").splitlines()
        if "scripts/manage.py " in line
    ]
    if len(commands) != 1:
        raise AssertionError(f"Expected a single manage.py command in {name}")
    return shlex.split(commands[0])


class LauncherTests(unittest.TestCase):
    def test_both_launchers_provision_the_manifest_uv(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "music_runtime/runtime-manifest.json").read_text(encoding="utf8"))
        requirements = (root / "requirements.txt").read_text(encoding="utf8").splitlines()
        self.assertIn("uv==" + manifest["python"]["uv_version"], requirements)
        for name in ("start_service.bat", "qr_login.bat"):
            command = next(
                line for line in (root / name).read_text(encoding="utf8").splitlines()
                if "scripts/manage.py " in line
            )
            self.assertIn("--with-requirements requirements.txt", command)

    def test_service_batch_dispatches_with_preparation_and_token(self):
        with patch.object(manage, "serve", autospec=True) as start:
            self.assertEqual(manage.main(launcher_args("start_service.bat")), 0)
            start.assert_called_once_with(None, None, interactive=True, prepare=True)

    def test_manual_service_launch_keeps_noninteractive_defaults(self):
        with patch.object(manage, "serve", autospec=True) as start:
            self.assertEqual(manage.main(["serve"]), 0)
            start.assert_called_once_with(None, None, interactive=False, prepare=False)

    def test_login_batch_uses_interactive_flow(self):
        with patch.object(manage, "_login", autospec=True, return_value=0) as login:
            self.assertEqual(manage.main(launcher_args("qr_login.bat")), 0)
            login.assert_awaited_once_with(interactive=True)

    def test_launcher_token_survives_restart(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            token = _launcher_token(root)
            self.assertGreaterEqual(len(token), 32)
            self.assertEqual(_launcher_token(root), token)

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from music_runtime.settings import PipelineError, load_settings, save_settings
from music_runtime.startup import prepare_for_launch


class StartupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.root / "test voice.ckpt"
        self.model.touch()
        self.enterContext(patch("music_runtime.startup.shutil.which", return_value="git"))
        self.enterContext(patch("music_runtime.startup.sys.stdin.isatty", return_value=True))
        self.enterContext(patch("music_runtime.startup.print"))
        self.installer = self.enterContext(patch("music_runtime.startup.RuntimeInstaller")).return_value
        self.ready = {"device": "cpu", "components": {name: {"ready": True} for name in ("login", "netease", "audio", "rift")}}
        self.installer.check.return_value = self.ready
        self.installer.close = AsyncMock()
        self.installer.prepare = AsyncMock(return_value=self.ready)
        self.installer.status.return_value = {}
        self.voices = self.enterContext(patch("music_runtime.startup.discover_speakers"))
        self.voices.return_value = [{"id": "solo"}]
        self.phrases = self.enterContext(patch("music_runtime.startup.phrase_assets_ready", return_value=True))
        self.prepare_phrases = self.enterContext(patch("music_runtime.startup.prepare_phrase_assets"))

    async def test_first_launch_and_restart(self):
        settings = load_settings(self.root)
        with patch("builtins.input", return_value=f'"{self.model}"') as prompt:
            await prepare_for_launch(settings, interactive=True)
            prompt.assert_called_once()
        self.assertEqual(settings["rift"]["speaker"], "solo")
        self.voices.assert_awaited_once()
        config = self.root / "config.toml"
        before = config.read_bytes()
        with patch("builtins.input", side_effect=AssertionError):
            await prepare_for_launch(load_settings(self.root), interactive=True)
        self.assertEqual(before, config.read_bytes())
        self.assertEqual(self.installer.prepare.await_count, 2)
        self.assertEqual(settings["runtime"]["device"], "cpu")
        self.assertEqual(load_settings(self.root)["runtime"]["device"], "auto")
        self.prepare_phrases.assert_not_called()

    async def test_missing_model_stops_before_install(self):
        with self.assertRaises(PipelineError) as error:
            await prepare_for_launch(load_settings(self.root), interactive=False)
        self.assertEqual(error.exception.code, "checkpoint_missing")
        self.installer.check.assert_not_called()

    async def test_closed_console_does_not_raise_eof(self):
        with patch("builtins.input", side_effect=EOFError), self.assertRaises(PipelineError) as error:
            await prepare_for_launch(load_settings(self.root), interactive=True)
        self.assertEqual(error.exception.code, "checkpoint_missing")
        self.installer.check.assert_not_called()

    async def test_separate_backing_and_multi_speaker_choice(self):
        backing = self.root / "backing.pt"
        backing.touch()
        save_settings({"rift": {"checkpoint": str(self.model), "backing_checkpoint": str(backing)}}, self.root)
        self.voices.side_effect = [[{"id": "one"}, {"id": "two"}], [{"id": "other"}]]
        with patch("builtins.input", return_value="two") as prompt:
            await prepare_for_launch(load_settings(self.root), interactive=True)
            prompt.assert_called_once()
        rift = load_settings(self.root)["rift"]
        self.assertEqual((rift["speaker"], rift["backing_speaker"]), ("two", "other"))

    async def test_prepare_and_use_verified_interpreter_for_phrases(self):
        external = self.root / "external-python.exe"
        external.touch()
        save_settings({"rift": {"checkpoint": str(self.model)}, "runtime": {"rift_python": str(external)}}, self.root)
        self.ready["components"]["rift"]["managed_python_fallback"] = True
        self.phrases.return_value = False
        with patch("music_runtime.startup.MusicRuntime") as runtime:
            runtime.return_value._rift_paths.return_value = (self.root, "python")
            settings = load_settings(self.root)
            await prepare_for_launch(settings, interactive=False)
        self.assertEqual(settings["runtime"]["rift_python"], "")
        self.assertEqual(load_settings(self.root)["runtime"]["rift_python"], str(external))
        self.installer.prepare.assert_awaited_once_with("auto")
        self.installer.close.assert_awaited_once()
        self.prepare_phrases.assert_called_once_with(self.root / "models" / "phrases", "python")

    async def test_invalid_explicit_voice_is_preserved(self):
        save_settings({"rift": {"checkpoint": str(self.model), "speaker": "another"}}, self.root)
        with self.assertRaises(PipelineError) as error:
            await prepare_for_launch(load_settings(self.root), interactive=False)
        self.assertEqual(error.exception.code, "speaker_invalid")
        self.assertEqual(load_settings(self.root)["rift"]["speaker"], "another")

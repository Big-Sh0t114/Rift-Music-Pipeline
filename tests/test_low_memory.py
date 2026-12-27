import io
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

from music_runtime.pipeline import _fingerprint_sections
from music_runtime.settings import PipelineError, load_settings
from music_runtime.workers.audio_worker import _Audio, _defer_linear_weights, _prepare_pcm_mix


class LowMemoryTests(unittest.TestCase):
    def test_opt_in_settings_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = load_settings(root)
            self.assertFalse(settings["runtime"]["cpu_low_memory"])
            config = root / "config.toml"
            config.write_text("[runtime]\ncpu_low_memory = true\n", encoding="utf8")
            self.assertTrue(load_settings(root)["runtime"]["cpu_low_memory"])
            config.write_text('[runtime]\ncpu_low_memory = "no"\n', encoding="utf8")
            with self.assertRaises(PipelineError):
                load_settings(root)
            for device in ("cpu", "auto", "cuda"):
                old = {"runtime": {"device": device}}
                current = {"runtime": {"device": device, "cpu_low_memory": False}}
                self.assertEqual(_fingerprint_sections(old), _fingerprint_sections(current))
                current["runtime"]["cpu_low_memory"] = True
                self.assertEqual(device == "cuda", _fingerprint_sections(old) == _fingerprint_sections(current))
            with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                _Audio(root).start({"device": "cpu", "cpu_low_memory": 1, "model_cache": "", "ffmpeg_path": ""})

    def test_checkpoint_storage_is_reused_and_hooks_are_scoped(self):
        import torch

        nn = torch.nn
        original = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2, bias=False))
        weights = original.state_dict()
        with _defer_linear_weights(torch):
            model = nn.Sequential(nn.Linear(8, 4), nn.Linear(4, 2, bias=False))
            self.assertTrue(all(x.is_meta for x in model.parameters()))
            self.assertFalse(nn.LayerNorm(3).weight.is_meta)
            model.load_state_dict(weights)
        for name, value in model.named_parameters():
            self.assertEqual(value.data_ptr(), weights[name].data_ptr())
        x = torch.randn(10, 8)
        torch.testing.assert_close(model(x), original(x))
        with self.assertRaises(ValueError), _defer_linear_weights(torch):
            nn.Linear(8, 4).load_state_dict({})
        self.assertFalse(nn.Linear(8, 4).weight.is_meta)

    def test_pcm_path_keeps_sample_layout_and_falls_back_for_other_rates(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.wav"
            for channels, rate in ((1, 44100), (2, 44100), (2, 48000)):
                samples = np.arange(32 * channels, dtype="<i2").reshape(32, channels)
                with wave.open(str(source), "wb") as target:
                    target.setparams((channels, 2, rate, 0, "NONE", ""))
                    target.writeframes(samples.tobytes())
                result = _prepare_pcm_mix(lambda value: value, source)
                if rate != 44100:
                    self.assertEqual(result, source)
                else:
                    self.assertEqual(result.shape, (32, 2))
                    np.testing.assert_allclose(result, np.broadcast_to(samples, (32, 2)) / 32768)
                    self.assertEqual(result.dtype, np.float32)

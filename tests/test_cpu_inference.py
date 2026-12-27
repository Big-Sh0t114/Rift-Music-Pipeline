import json
import tempfile
import unittest
from pathlib import Path

from music_runtime.pipeline import _fingerprint_sections
from music_runtime.runtime import MusicRuntime
from music_runtime.settings import load_settings
from music_runtime.workers.rift_worker import _inference_settings


class CpuInferenceTests(unittest.TestCase):
    def test_effective_device_controls_budget(self):
        request = {"device": "auto", "infer_steps": 38, "cpu_optimized": True}
        self.assertEqual(_inference_settings(request, "cpu")["infer_steps"], 16)
        gpu = _inference_settings(request, "cuda")
        self.assertEqual(gpu["infer_steps"], 38)
        self.assertFalse(gpu["cpu_optimized"])
        self.assertEqual(_inference_settings(dict(request, infer_steps=8), "cpu")["infer_steps"], 8)
        self.assertEqual(_inference_settings(dict(request, cpu_optimized=False), "cpu")["infer_steps"], 38)
        self.assertEqual(request["infer_steps"], 38)

    def test_full_quality_and_cuda_keep_existing_cache(self):
        for device in ("auto", "cpu", "cuda"):
            settings = {"runtime": {"device": device}, "rift": {"infer_steps": 38}}
            old = _fingerprint_sections(settings)
            settings["rift"]["cpu_optimized"] = False
            self.assertEqual(old, _fingerprint_sections(settings))
            settings["rift"]["cpu_optimized"] = True
            self.assertEqual(old == _fingerprint_sections(settings), device == "cuda")

    def test_cpu_timeouts_cover_both_workers_and_the_combined_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = load_settings(root)
            runtime = MusicRuntime(settings)
            self.assertTrue(settings["rift"]["cpu_optimized"])
            settings["runtime"]["device"] = "cpu"
            for stage in ("separating", "splitting", "cleaning", "voice_converting"):
                self.assertEqual(runtime.inference_timeout(stage, 5), 900)
                self.assertGreater(runtime.inference_timeout(stage, 222), 7600 if stage == "voice_converting" else 1900)
                self.assertGreaterEqual(runtime.inference_timeout(stage), runtime.inference_timeout(stage, 222))
            settings["runtime"]["device"] = "cuda"
            self.assertEqual(runtime.inference_timeout("voice_converting", 222), 900)
            settings["runtime"]["device"] = "auto"
            (root / "installation.json").write_text(json.dumps({
                "audio": {"device": "cuda"}, "rift": {"device": "cpu"},
            }), encoding="utf-8")
            self.assertGreater(runtime.inference_timeout("voice_converting", 222), 7600)
            self.assertEqual(runtime.inference_timeout("separating", 222), 900)

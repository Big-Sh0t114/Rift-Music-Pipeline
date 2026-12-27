import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from music_runtime.runtime import MusicRuntime
from music_runtime.settings import load_settings


class RiftMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_and_cache_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "infer.py").touch()
            settings = load_settings(root)
            settings["rift"]["checkpoint"] = str(Path(__file__).resolve())
            runtime = MusicRuntime(settings)
            with (
                patch.object(runtime, "_rift_paths", return_value=(root, Path(__file__))),
                patch.object(runtime, "_rift_pretrained_ready", return_value=True),
                patch.object(runtime, "_audio_installer_fingerprint", return_value=None),
                patch.object(runtime._rift, "start", new_callable=AsyncMock) as start,
            ):
                for device in ("cpu", "auto", "cuda"):
                    settings["runtime"].update(device=device, cpu_low_memory=False)
                    normal = [runtime.inference_timeout(stage, 120) for stage in ("voice_converting", "separating")]
                    before = runtime.model_fingerprints["rift"]
                    settings["runtime"]["cpu_low_memory"] = True
                    if device != "auto":
                        low = [runtime.inference_timeout(stage, 120) for stage in ("voice_converting", "separating")]
                        self.assertEqual(low, [14700, 5100] if device == "cpu" else normal)
                    after = runtime.model_fingerprints["rift"]
                    for role in ("lead", "backing"):
                        self.assertEqual(before[role] == after[role], device == "cuda")
                settings["runtime"]["device"] = "cpu"
                await runtime.ensure_started()
                self.assertTrue(start.await_args.args[2]["settings"]["cpu_low_memory"])
            await runtime.close()

    def test_streamed_outputs_and_release(self):
        import torch
        from torch import nn
        from music_runtime.workers.rift_low_memory import _load_svc

        class DiT(nn.Module):
            def __init__(self, num_speaker):
                super().__init__()
                self.head = nn.Linear(4, 4)
                self.register_buffer("constant", torch.ones(4), persistent=False)
                self.transformer_blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])

            def forward(self, x):
                x = self.head(x) + self.constant
                for block in self.transformer_blocks:
                    x = block(x)
                return x

        class RF(nn.Module):
            def __init__(self, transformer):
                super().__init__()
                self.transformer = transformer

        infer = SimpleNamespace(
            DiT=DiT, RF=RF, extract_state_dict=lambda ck: (ck["state"], {"test": 0}, {}, {}),
        )
        original = RF(DiT(1))
        state = original.state_dict()
        view = torch.randn(6)
        view[1:5].copy_(state["transformer.head.bias"])
        state["transformer.head.bias"] = view[1:5]
        state["transformer.transformer_blocks.0.weight"] = state["transformer.transformer_blocks.0.weight"].half()
        original.load_state_dict(state)
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            path = Path(folder) / "test.ckpt"
            torch.save({"state": state, "optimizer": torch.randn(1024)}, path)
            model, speakers, _ = _load_svc(infer, path)
            self.assertEqual(speakers, {"test": 0})
            blocks = model.transformer.transformer_blocks
            for _ in range(2):
                x = torch.randn(3, 4)
                torch.testing.assert_close(model.transformer(x), original.transformer(x), rtol=0, atol=0)
                self.assertTrue(all(p.is_meta for p in blocks.parameters()))
            with self.assertRaises(RuntimeError):
                blocks[0](torch.randn(3, 5))
            self.assertTrue(all(p.is_meta for p in blocks.parameters()))
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(OSError, "changed"):
                model.transformer(x)
            del state["transformer.transformer_blocks.1.bias"]
            torch.save({"state": state}, path)
            with self.assertRaises(RuntimeError):
                _load_svc(infer, path)
            self.assertFalse(nn.Linear(4, 4).weight.is_meta)

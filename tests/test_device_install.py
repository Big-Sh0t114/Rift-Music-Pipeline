import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from music_runtime.installer import PLUGIN_DIR, RIFT_CPU_LOCK, RuntimeInstaller, _sha256
from music_runtime.settings import PipelineError, load_settings
from music_runtime.workers.rift_worker import _Rift


class DeviceInstallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.inst = RuntimeInstaller(load_settings(self.root))
        self.addAsyncCleanup(self.inst.close)
        self.capture = self.enterContext(patch.object(self.inst, "_run_capture", new_callable=AsyncMock))

    def result(self, value):
        return subprocess.CompletedProcess([], 0, value + "\n", "")

    def interpreter(self, name):
        python = self.inst._python_executable(self.root / "envs" / name)
        python.parent.mkdir(parents=True, exist_ok=True)
        python.touch()
        return python

    async def test_uv_version_with_or_without_build_info(self):
        python = self.interpreter("test").resolve()
        version = self.inst.manifest["python"]["version"]
        pin = self.inst.manifest["python"]["uv_version"]
        with patch.object(self.inst, "_uv_exe", return_value="uv"), patch.object(self.inst, "_run", new_callable=AsyncMock):
            for output in (f"uv {pin}", f"uv {pin} (test build)"):
                self.capture.side_effect = [self.result(output), self.result(str(python)), self.result(f"Python {version}")]
                self.assertEqual(await self.inst._uv_python(), python)
            self.capture.side_effect = [self.result(f"uv {pin}0")]
            with self.assertRaises(PipelineError) as error:
                await self.inst._uv_python()
            self.assertEqual(error.exception.code, "uv_version_mismatch")

    async def test_driver_visibility_and_forced_modes(self):
        self.assertEqual(await self.inst._resolve_device("cpu"), "cpu")
        self.capture.assert_not_awaited()
        self.capture.return_value = self.result("cpu")
        self.assertEqual(await self.inst._resolve_device("auto"), "cpu")
        with self.assertRaises(PipelineError) as error:
            await self.inst._resolve_device("cuda")
        self.assertEqual(error.exception.code, "cuda_unavailable")
        self.capture.return_value = self.result("cuda")
        self.assertEqual(await self.inst._resolve_device("auto"), "cuda")

    async def test_login_never_probes_or_prepares_inference(self):
        with patch.object(self.inst, "_prepare_component", new_callable=AsyncMock) as prepare:
            await self.inst.prepare(components=["control"])
        self.assertEqual([call.args[0] for call in prepare.await_args_list], ["netease", "login"])
        self.capture.assert_not_awaited()

    async def test_compatible_installs_are_probed_but_never_rebuilt(self):
        for name in ("audio", "rift"):
            self.interpreter(name)
        self.capture.side_effect = [self.result(v) for v in ("cuda", "ok", "ok")]
        ready = {"ready": True, "components": {key: {"ready": True} for key in ("audio", "rift")}, "fingerprints": {}}
        with patch.object(self.inst, "check", return_value=ready), patch.object(self.inst, "_prepare_component") as install:
            await self.inst.prepare(components=["audio", "rift"])
        install.assert_not_called()
        self.assertEqual([c.args[0][-2:] for c in self.capture.await_args_list[1:]], [["audio", "cuda"], ["rift", "cuda"]])

    async def test_auto_recovers_from_cuda_kernel_failure_but_not_oom(self):
        self.interpreter("audio")
        self.capture.side_effect = [self.result(v) for v in ("cuda", "cuda_unusable", "wrong_build")]
        with patch.object(self.inst, "_prepare_component", new_callable=AsyncMock) as install:
            report = await self.inst.prepare(components=["audio", "rift"])
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["device_reason"], "cuda_unusable")
        self.assertEqual([c.args for c in install.await_args_list], [("audio", "cpu"), ("rift", "cpu")])
        for mode, failure in [("auto", "busy"), ("cuda", "cuda_unusable")]:
            self.capture.side_effect = [self.result("cuda"), self.result(failure)]
            with self.assertRaises(PipelineError) as error:
                await self.inst.prepare(mode, components=["audio"])
            self.assertEqual(error.exception.code, "device_busy" if failure == "busy" else failure)

    async def test_rift_only_detects_hardware_and_preserves_custom_python(self):
        external = self.interpreter("external")
        self.inst.settings["runtime"]["rift_python"] = str(external)
        self.capture.side_effect = [self.result("cpu"), self.result("wrong_build")]
        with (
            patch.object(self.inst, "_validate_rift_environment", return_value=True),
            patch.object(self.inst, "_prepare_component", new_callable=AsyncMock) as install,
        ):
            report = await self.inst.prepare(components=["rift"])
        install.assert_awaited_once_with("rift", "cpu")
        self.assertTrue(report["components"]["rift"]["managed_python_fallback"])
        self.assertEqual(self.inst.settings["runtime"]["rift_python"], str(external))
        self.assertTrue(external.is_file())

    async def test_cuda_failure_during_staging_retries_both_on_cpu(self):
        self.capture.return_value = self.result("cuda")
        calls = []

        async def stage(component, device):
            calls.append((component, device))
            if (component, device) == ("rift", "cuda"):
                raise PipelineError("cuda_unusable", "kernel failed")

        with patch.object(self.inst, "_prepare_component", side_effect=stage):
            result = await self.inst.prepare(components=["audio", "rift"])
        self.assertEqual(result["device_reason"], "cuda_unusable")
        self.assertEqual(calls, [("audio", "cuda"), ("rift", "cuda"), ("audio", "cpu"), ("rift", "cpu")])

    async def test_install_errors_do_not_trigger_device_switch(self):
        self.capture.return_value = self.result("cuda")
        with patch.object(self.inst, "_prepare_component", side_effect=PipelineError("asset_hash_mismatch", "bad")) as stage:
            with self.assertRaises(PipelineError) as error:
                await self.inst.prepare(components=["audio"])
        stage.assert_awaited_once_with("audio", "cuda")
        self.assertEqual(error.exception.code, "asset_hash_mismatch")

    async def test_check_reports_cpu_when_existing_cuda_binary_cannot_execute(self):
        self.interpreter("rift")
        self.capture.side_effect = [self.result(v) for v in ("cuda", "cuda_unusable", "wrong_build")]
        with patch.object(self.inst, "_prepare_component", new_callable=AsyncMock) as install:
            result = await self.inst.inspect_devices("auto", ["rift"])
        install.assert_not_awaited()
        self.assertEqual(result["device"], "cpu")
        self.assertFalse(result["components"]["rift"]["environment_ready"])
        self.assertFalse((self.root / "installation.json").exists())

    async def test_rift_cpu_uses_frozen_dependencies_and_hashed_replacements(self):
        source = self.root / "source"
        source.mkdir()
        lock = PLUGIN_DIR / self.inst.manifest["rift"]["lock"]
        (source / "uv.lock").write_bytes(lock.read_bytes())
        self.capture.return_value = self.result("ok")
        with (
            patch.object(self.inst, "_uv_python", return_value=Path("python")),
            patch.object(self.inst, "_uv_exe", return_value="uv"),
            patch.object(self.inst, "_validate_rift_environment", return_value=True),
            patch.object(self.inst, "_run", new_callable=AsyncMock) as run,
        ):
            for device in ("cpu", "cuda"):
                run.reset_mock()
                await self.inst._prepare_rift_environment(source, device)
                commands = [call.args[0] for call in run.await_args_list]
                self.assertIn("--frozen", commands[1])
                self.assertEqual("torch" in commands[1], device == "cpu")
                self.assertEqual("torchaudio" in commands[1], device == "cpu")
                if device == "cpu":
                    self.assertIn("--require-hashes", commands[2])
                    self.assertIn(str(RIFT_CPU_LOCK), commands[2])
                else:
                    self.assertEqual(len(commands), 2)
        self.assertEqual((source / "uv.lock").read_bytes(), lock.read_bytes())

    def test_rift_record_invalidated_by_backend_or_cpu_lock_change(self):
        record = {"lock_sha256": _sha256(PLUGIN_DIR / self.inst.manifest["rift"]["lock"]),
                  "python_version": self.inst.manifest["python"]["version"]}
        self.inst._write_install_record("rift", record)
        self.inst._prepare_device = "cuda"
        self.assertTrue(self.inst._rift_environment_record_ready())
        self.inst._prepare_device = "cpu"
        self.assertFalse(self.inst._rift_environment_record_ready())
        self.inst._write_install_record("rift", dict(record, device="cpu", cpu_lock_sha256="old"))
        self.assertFalse(self.inst._rift_environment_record_ready())
        self.inst._write_install_record("rift", dict(record, device="cpu", cpu_lock_sha256=_sha256(RIFT_CPU_LOCK)))
        self.assertTrue(self.inst._rift_environment_record_ready())
        self.inst._prepare_device = "cuda"
        self.assertFalse(self.inst._rift_environment_record_ready())

    def test_rmvpe_cuda_storages_are_remapped_on_cpu_and_loader_restored(self):
        voice = self.root / "voice.ckpt"
        voice.touch()
        worker = _Rift.__new__(_Rift)
        worker.cpu_low_memory = False
        worker.loaded_key = None
        worker.torch = Mock()
        worker.torch.cuda.is_available.return_value = False
        worker.infer = Mock(torch=worker.torch)
        original = worker.torch.load

        def load_models(path, device, use_fp16):
            self.assertFalse(use_fp16)
            worker.torch.load(path, map_location="cpu")
            worker.torch.load("pretrained/rmvpe/model.pt", weights_only=True)
            worker.torch.load("other.pt", map_location="meta")
            return None, Mock(), None, None, None, {"test": 0}

        worker.infer.load_models.side_effect = load_models
        worker.load(str(voice), "cpu")
        self.assertIs(worker.torch.load, original)
        self.assertEqual(original.call_args_list[0].kwargs, {"map_location": "cpu", "weights_only": False})
        self.assertEqual(original.call_args_list[1].kwargs, {"map_location": "cpu", "weights_only": True})
        self.assertEqual(original.call_args_list[2].kwargs, {"map_location": "meta"})
        worker.infer.load_models.side_effect = RuntimeError("failed")
        worker.loaded_key = None
        with self.assertRaises(RuntimeError):
            worker.load(str(voice), "cpu")
        self.assertIs(worker.torch.load, original)

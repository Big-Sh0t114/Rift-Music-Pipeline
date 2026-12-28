"""Prepare and run the standalone NachoBot music runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

from music_runtime.installer import RuntimeInstaller  # noqa: E402
from music_runtime.octave_probe_assets import prepare_octave_probe_assets  # noqa: E402
from music_runtime.phrase_assets import prepare_phrase_assets  # noqa: E402
from music_runtime.runtime import MusicRuntime, _worker_env, discover_speakers  # noqa: E402
from music_runtime.settings import PipelineError, load_settings  # noqa: E402
from music_runtime.service import ServiceAlreadyRunning, serve  # noqa: E402


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and run the standalone music production service.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Check installed runtime components and models.")
    prepare = commands.add_parser("prepare", help="Prepare isolated UVR, RIFT and Netease runtimes.")
    prepare.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Defaults to [runtime].device.")
    prepare.add_argument(
        "--component", action="append",
        choices=("all", "control", "audio", "rift", "login", "netease"),
        help="May be repeated; defaults to all components.",
    )
    login = commands.add_parser("login", help="Create a QR PNG on this host and complete Netease login.")
    login.add_argument("--interactive", action="store_true", help="Show scan and confirmation prompts in the console.")
    commands.add_parser("speakers", help="Read speaker names from the configured RIFT checkpoint.")
    commands.add_parser("prepare-phrases", help="Prepare isolated Silero and WeSpeaker assets for RIFT phrase clustering.")
    commands.add_parser("prepare-octave-probe", help="Prepare optional pinned Essentia models for shadow octave QA.")
    profile = commands.add_parser("profile-speaker", help="Build a RIFT voice profile from one speaker's training audio.")
    profile.add_argument("--input", type=Path, required=True, help="Training WAV/FLAC directory for one speaker.")
    profile.add_argument("--output", type=Path, required=True, help="New JSON profile path.")
    profile.add_argument("--speaker", help="Speaker name from the checkpoint. Defaults to [rift].speaker.")
    profile.add_argument("--max-files", type=int, default=1000, help="Maximum number of evenly sampled training files.")
    run = commands.add_parser("serve", help="Run the authenticated versioned HTTP API.")
    run.add_argument("--interactive", action="store_true", help="Generate and display a reusable API token if unset.")
    run.add_argument("--prepare", action="store_true", help="Check the voice and prepare missing components before serving.")
    run.add_argument("--host", help="Overrides MUSIC_RUNTIME_HOST; default is 127.0.0.1.")
    run.add_argument("--port", type=int, help="Overrides MUSIC_RUNTIME_PORT; default is 8765.")
    return parser


def _open_qr(png: bytes, path: Path, message: str, interactive: bool):
    try:
        from scripts.qr_display import QRDisplay, tk
    except ImportError:
        pass
    else:
        try:
            return QRDisplay(png, message, interactive=interactive)
        except (tk.TclError, OSError, RuntimeError):
            pass
    if interactive:
        print(f"请手动打开二维码图片 {path}", flush=True)
    if os.name == "nt":
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except OSError:
            pass
    return None


async def _login(*, interactive: bool = False) -> int:
    from music_runtime.providers.login import NeteaseLoginManager

    settings = load_settings()
    if interactive:
        print("正在检查网易云登录环境，首次运行可能需要下载依赖。", flush=True)
    installer = RuntimeInstaller(settings)
    try:
        report = await installer.prepare(components=("control",))
        states = report.get("components", {})
        if not all(isinstance(states.get(name), dict) and states[name].get("ready") for name in ("login", "netease")):
            if interactive:
                print("网易云登录组件尚未就绪，请检查网络和安装环境后重试。")
            else:
                _print({"ready": False, "status": "runtime_not_ready"})
            return 1
    finally:
        await installer.close()

    manager = NeteaseLoginManager(settings)
    await manager.startup()
    display = None
    shown = False
    last_status = None
    try:
        if interactive:
            print("正在启动网易云服务并申请二维码…", flush=True)
        started = await manager.start()
        job_id = str(started.get("job_id") or "")
        if not job_id:
            _print({"ready": False, "status": started.get("status", "error"), "message": started.get("message", "Login could not start.")})
            return 1
        while True:
            current = await manager.status(job_id)
            if current is None:
                if interactive:
                    print("登录任务已结束，请重新运行登录脚本。")
                return 1
            if current.get("terminal") and display:
                display.close()
                display = None
            if current["status"] != last_status:
                last_status = current["status"]
                if display and not display.closed:
                    display.set_message(current["message"])
                if interactive and last_status != "starting" and not (display and display.terminal):
                    print(current["message"], flush=True)
            if current.get("qr_ready") and not shown:
                qr_path = settings["runtime_dir"] / "login" / job_id / "qr.png"
                if not interactive:
                    _print({"ready": True, "status": current.get("status"), "qr_png": str(qr_path)})
                if os.name == "nt" or interactive:
                    png = await manager.read_qr(job_id)
                    if png is None:
                        continue
                    display = _open_qr(png, qr_path, current["message"], interactive)
                shown = True
            if current.get("terminal"):
                success = current.get("status") == "success"
                if not interactive:
                    _print({"ready": success, "status": current.get("status"), "message": current.get("message")})
                return 0 if success else 1
            if display:
                await display.wait_for_poll()
            else:
                await asyncio.sleep(0.4)
    except KeyboardInterrupt:
        return 130
    finally:
        if display:
            display.close()
        await manager.shutdown()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "check":
            installer = RuntimeInstaller()
            report = asyncio.run(installer.inspect_devices(installer.settings["runtime"]["device"]))
            _print(report)
            return 0 if report.get("ready") else 1
        if args.command == "prepare":
            report = asyncio.run(RuntimeInstaller().prepare(args.device, components=args.component))
            _print(report)
            if args.component is None or "all" in args.component:
                selected = ("audio", "rift", "login", "netease")
            else:
                selected_items: list[str] = []
                for component in args.component:
                    if component == "control":
                        selected_items.extend(("netease", "login"))
                    elif component in {"login", "netease", "audio", "rift"}:
                        selected_items.append(component)
                if "login" in selected_items and "netease" not in selected_items:
                    selected_items.append("netease")
                selected = tuple(dict.fromkeys(selected_items))
            states = report.get("components", {})
            return 0 if all(
                isinstance(states.get(name), dict) and states[name].get("ready") for name in selected
            ) else 1
        if args.command == "login":
            return asyncio.run(_login(interactive=args.interactive))
        if args.command == "speakers":
            settings = load_settings()
            speakers = asyncio.run(discover_speakers(settings))
            _print({"ready": bool(speakers), "speakers": speakers})
            return 0 if speakers else 1
        if args.command == "prepare-phrases":
            runtime = MusicRuntime(load_settings())
            _, python = runtime._rift_paths()
            if not python.is_file():
                raise PipelineError("rift_not_ready", "Prepare the RIFT environment before installing phrase models.")
            path = prepare_phrase_assets(runtime.runtime_dir / "models/phrases", python)
            _print({"ready": True, "path": str(path)})
            return 0
        if args.command == "prepare-octave-probe":
            runtime = MusicRuntime(load_settings())
            if not (runtime.runtime_dir / "models/phrases/packages/onnxruntime/__init__.py").is_file():
                raise PipelineError(
                    "rift_phrase_models_missing",
                    "Run prepare-phrases before preparing the octave probe models.",
                )
            path = prepare_octave_probe_assets(runtime.runtime_dir / "models/octave_probe")
            _print({"ready": True, "path": str(path)})
            return 0
        if args.command == "profile-speaker":
            settings = load_settings()
            runtime = MusicRuntime(settings)
            source, python = runtime._rift_paths()
            speaker = args.speaker or settings["rift"]["speaker"]
            if not speaker or not args.input.is_dir():
                raise PipelineError("invalid_profile_input", "Provide a speaker name and its training audio directory.")
            if not python.is_file() or not (source / "infer.py").is_file() or not runtime._rift_pretrained_ready(source):
                raise PipelineError("rift_not_ready", "Prepare the RIFT environment and pretrained assets before profiling.")
            return subprocess.run([
                str(python), str(runtime.worker_dir / "build_voice_profile.py"), "--source", str(source),
                "--input", str(args.input.resolve()), "--output", str(args.output.resolve()), "--speaker", speaker,
                "--device", settings["runtime"]["device"], "--max-files", str(args.max_files),
            ], cwd=source, env=_worker_env(), check=False).returncode
        if args.command == "serve":
            serve(args.host, args.port, interactive=args.interactive, prepare=args.prepare)
            return 0
    except PipelineError as exc:
        _print({"ready": False, "error_code": exc.code, "error": exc.message})
        return 1
    except ServiceAlreadyRunning:
        _print({"ready": False, "error_code": "already_running", "error": "该数据目录已有管线服务运行，请勿重复启动。"})
        return 1
    except OSError as exc:
        if args.command != "serve":
            raise
        _print({"ready": False, "error_code": "startup_failed", "error": str(exc)[:300]})
        return 1
    except (RuntimeError, ValueError) as exc:
        _print({"ready": False, "error_code": "configuration_error", "error": str(exc)[:300]})
        return 1
    except KeyboardInterrupt:
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

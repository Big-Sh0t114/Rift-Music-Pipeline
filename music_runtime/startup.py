"""First-run voice setup and preparation for the Windows service launcher."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .installer import RuntimeInstaller
from .phrase_assets import phrase_assets_ready, prepare_phrase_assets
from .runtime import MusicRuntime, discover_speakers
from .settings import PipelineError, load_settings, save_settings, settings_path


def _prompt(message: str) -> str:
    try:
        return input(message).strip()
    except EOFError:
        # Windows can report an interactive console even for stdin redirected to NUL.
        return ""


async def _prepare_components(settings: dict[str, Any]) -> None:
    installer = RuntimeInstaller(settings)
    try:
        requested = settings["runtime"]["device"]
        print(f"正在检查推理设备（{requested}），首次安装可能需要下载大型模型和依赖。", flush=True)
        task = asyncio.create_task(installer.prepare(requested))
        last_detail = None
        while not task.done():
            await asyncio.wait({task}, timeout=2)
            progress = installer.status()
            detail = progress.get("detail")
            download = progress.get("download")
            if download:
                detail = f"{detail or download['asset']} 已下载 {download['bytes_received'] // 1048576} MiB"
            if detail and detail != last_detail:
                print(detail, flush=True)
                last_detail = detail
        report = await task
        failed = [name for name, item in report["components"].items() if not item["ready"]]
        if failed:
            raise PipelineError("runtime_not_ready", f"以下组件未通过安装校验：{', '.join(failed)}")
        if report.get("device_reason") == "cuda_unusable":
            print("CUDA 运算验证失败，已自动切换到 CPU。")
        # Apply the verified backend to both workers without overwriting config.toml.
        settings["runtime"]["device"] = report["device"]
        if report["components"]["rift"].get("managed_python_fallback"):
            print("指定的 RIFT Python 与目标设备不匹配，本次启动使用独立受管环境。")
            settings["runtime"]["rift_python"] = ""
        print(f"UVR 和 RIFT 已通过 {report['device'].upper()} 运算验证。", flush=True)
    finally:
        await installer.close()


async def _check_voices(settings: dict[str, Any], prompt: bool) -> None:
    rift = settings["rift"]
    voices = {}
    for label, key in (("主唱", "speaker"), ("伴唱", "backing_speaker")):
        checkpoint = rift.get("backing_checkpoint") if key == "backing_speaker" else None
        checkpoint = checkpoint or rift["checkpoint"]
        if checkpoint not in voices:
            probe = {**settings, "rift": {**rift, "checkpoint": checkpoint}}
            voices[checkpoint] = [item["id"] for item in await discover_speakers(probe)]
        names = voices[checkpoint]
        if not names:
            raise PipelineError("checkpoint_unreadable", f"无法读取{label} checkpoint 中的音色，请检查 {checkpoint}")
        speaker = rift[key] or rift["speaker"]
        if speaker in names:
            continue
        if not rift[key] and len(names) == 1:
            speaker = names[0]
        elif prompt:
            print(f"{label}可选音色：{', '.join(names)}")
            speaker = _prompt(f"请输入{label}音色名称：")
        if speaker not in names:
            raise PipelineError("speaker_invalid", f"请设置 [rift].{key}，可选音色：{', '.join(names)}")
        save_settings({"rift": {key: speaker}}, settings["runtime_dir"])
        rift[key] = speaker
    print(f"主唱音色 {rift['speaker']}，伴唱音色 {rift['backing_speaker'] or rift['speaker']}。")


async def prepare_for_launch(settings: dict[str, Any], *, interactive: bool) -> None:
    root = Path(settings["runtime_dir"])
    config = settings_path(root)
    print(f"正在检查管线配置 {config}", flush=True)
    prompt = interactive and sys.stdin is not None and sys.stdin.isatty()
    if not config.exists():
        save_settings({}, root)
    for key in ("checkpoint", "backing_checkpoint"):
        value = settings["rift"][key]
        if not value and key == "backing_checkpoint":
            continue
        if value and (root / Path(value).expanduser()).is_file():
            continue
        if prompt:
            if value:
                print(f"找不到已配置的文件 {value}")
            value = _prompt(f"请拖入 RIFT 音色文件（{key}），然后按回车：").strip('"')
            if value:
                save_settings({"rift": {key: value}}, root)
                settings.update(load_settings(root))
                continue
        raise PipelineError("checkpoint_missing", f"请在 {config} 的 [rift] 中设置有效的 {key} 文件路径。")

    if not shutil.which("git"):
        raise PipelineError("git_missing", "校验和安装 RIFT 需要 Git，请安装 Git 并将其加入 PATH 后重试。")
    await _prepare_components(settings)
    print("正在读取 RIFT 音色列表…", flush=True)
    await _check_voices(settings, prompt)
    rift = settings["rift"]
    if rift["adaptive_quality"] and rift["timbre_slicing"]:
        folder = root / "models" / "phrases"
        if not phrase_assets_ready(folder, verify=True):
            print("正在准备 Silero、WeSpeaker 和 ONNX Runtime…", flush=True)
            _, python = MusicRuntime(settings)._rift_paths()
            try:
                await asyncio.to_thread(prepare_phrase_assets, folder, python)
            except (OSError, subprocess.SubprocessError) as exc:
                raise PipelineError(
                    "phrase_prepare_failed", f"分句模型准备失败（{type(exc).__name__}），请检查网络和 {folder} 的写入权限。"
                ) from exc
    # Newly installed assets (including FFmpeg) must be visible to the first job.
    settings["ffmpeg_path"] = load_settings(root)["ffmpeg_path"]

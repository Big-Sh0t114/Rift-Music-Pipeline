"""Compatibility entry point for the shared pinned asset downloader."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from music_runtime.scripts.fetch_asset import download, main  # noqa: E402

__all__ = ["download", "main"]

if __name__ == "__main__":
    raise SystemExit(main())

"""Per-video disk cache for intermediate results.

Every stage writes its output under data/cache/<video_id>/<stage>.json so that
re-running the pipeline on the same lecture skips work already done. Keyframe
images and other binaries go in the same folder via `artifact_dir`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_YOUTUBE_ID = re.compile(
    r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})"
)
_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


def video_id_for(source: str) -> str:
    """A stable, filesystem-safe id for a YouTube URL or a local file.

    YouTube URLs keep their 11-character video id so the same lecture always
    maps to the same cache folder regardless of extra query parameters. Local
    files use their stem plus a short hash of the absolute path, which keeps two
    different `lecture.mp4` files apart.
    """
    match = _YOUTUBE_ID.search(source)
    if match:
        return match.group(1)

    path = Path(source)
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    stem = _SAFE.sub("-", path.stem).strip("-") or "video"
    return f"{stem[:40]}-{digest}"


class Cache:
    """Reads and writes one video's intermediate outputs."""

    def __init__(self, root: Path | str, video_id: str, enabled: bool = True):
        self.video_id = video_id
        self.enabled = enabled
        self.dir = Path(root) / video_id
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _stage_path(self, stage: str) -> Path:
        return self.dir / f"{stage}.json"

    def has(self, stage: str) -> bool:
        return self.enabled and self._stage_path(stage).exists()

    def load(self, stage: str) -> Any:
        return json.loads(self._stage_path(stage).read_text(encoding="utf-8"))

    def save(self, stage: str, payload: Any) -> Path | None:
        """Write a stage result. Returns the path, or None when caching is off."""
        if not self.enabled:
            return None
        path = self._stage_path(stage)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return path

    def artifact_dir(self, name: str) -> Path:
        """A subfolder for binaries, e.g. cache.artifact_dir('keyframes')."""
        path = self.dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def clear(self, stage: str | None = None) -> None:
        """Drop one stage, or every cached stage for this video."""
        if stage:
            self._stage_path(stage).unlink(missing_ok=True)
            return
        for path in self.dir.glob("*.json"):
            path.unlink()

    def __repr__(self) -> str:
        return f"<Cache video_id={self.video_id!r} dir={self.dir}>"

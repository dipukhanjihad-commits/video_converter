"""Persist user settings and the last session between runs.

The original app forgot everything on exit (codec choice, backup folder, output
folder, suffixes, window state). Settings are stored as JSON next to the logs so
they are easy to inspect, back up, or delete, and unknown/invalid values are
ignored rather than crashing the app after an upgrade.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, fields
from enum import Enum
from pathlib import Path

from .models import (
    AppSettings,
    AudioMode,
    EncodingMode,
    QualityLevel,
)
from .paths import app_data_dir, settings_path

log = logging.getLogger(__name__)

_ENUMS = {
    "encoding_mode": EncodingMode,
    "quality_level": QualityLevel,
    "audio_mode": AudioMode,
}

# Values that must never be written out by accident (none currently, but this
# keeps the contract explicit if secrets are ever added).
_SKIP_FIELDS: set[str] = set()


class SettingsStore:
    """Load/save :class:`AppSettings` plus a small blob of session state."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else settings_path()
        self._lock = threading.Lock()
        self._extra: dict = {}

    # ------------------------------------------------------------------ #
    def load(self) -> AppSettings:
        data = self._read()
        settings = AppSettings()
        if not data:
            return settings
        stored = data.get("settings") or {}
        for f in fields(AppSettings):
            if f.name in stored and f.name not in _SKIP_FIELDS:
                value = stored[f.name]
                setattr(settings, f.name, self._coerce(f.name, value, getattr(settings, f.name)))
        self._extra = data.get("state") or {}
        return settings

    def save(self, settings: AppSettings, state: dict | None = None) -> None:
        with self._lock:
            payload = {
                "version": 2,
                "settings": self._serialise(settings),
                "state": state if state is not None else self._extra,
            }
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
            except OSError as exc:
                log.warning("could not save settings: %s", exc)

    # ------------------------------------------------------------------ #
    @property
    def state(self) -> dict:
        return dict(self._extra)

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            log.warning("settings file unreadable (%s); using defaults", exc)
            try:
                self.path.replace(self.path.with_suffix(".corrupt"))
            except OSError:
                pass
            return {}

    @staticmethod
    def _coerce(name: str, value, default):
        enum_cls = _ENUMS.get(name)
        if enum_cls is not None:
            if isinstance(value, enum_cls):
                return value
            try:
                return enum_cls(value)
            except ValueError:
                return default
        if isinstance(default, bool):
            return bool(value)
        if isinstance(default, int) and not isinstance(default, bool):
            try:
                return int(value)
            except (TypeError, ValueError):
                return default
        if isinstance(default, str):
            return str(value)
        return value

    @staticmethod
    def _serialise(settings: AppSettings) -> dict:
        out = {}
        for key, value in asdict(settings).items():
            if key in _SKIP_FIELDS:
                continue
            out[key] = value.value if isinstance(value, Enum) else value
        return out


def migrate_preset_names(settings: AppSettings) -> AppSettings:
    """Older/alias preset names -> valid ffmpeg/x265 preset names."""
    aliases = {
        "hq": "slow",
        "high": "slow",
        "default": "medium",
        "balanced": "medium",
        "turbo": "veryfast",
        "ultra": "ultrafast",
        "max": "veryslow",
    }
    settings.preset = aliases.get((settings.preset or "").lower(), settings.preset)
    return settings


def data_dir() -> Path:
    return app_data_dir()

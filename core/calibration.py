"""Self-calibration: learn from finished encodes so estimates converge.

After every successful encode we compare the predicted bitrate/time with the
real ones and keep an exponentially-weighted correction factor per
(encoder, content type, platform). The next estimates use those factors, so the
"expected" columns get closer to reality the more the user converts -- instead of
staying a static guess forever.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from .models import VideoRow, platform_tag
from .paths import calibration_path

_ALPHA = 0.35  # EWMA weight for new measurements
_MIN_SAMPLES_BEFORE_MEMORY = 1  # memory is available immediately (stored on disk)
_CLAMP = (0.35, 2.5)


class Calibration:
    def __init__(self, path: Path | None = None):
        self._path = Path(path) if path else calibration_path()
        self._lock = threading.Lock()
        self._data: dict = {"version": 1, "by_encoder": {}, "global": {}}
        self._load()

    # ------------------------------------------------------------------ #
    #  Persistence
    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data.update(raw)
        except (OSError, ValueError):
            pass

    def _save(self) -> None:
        try:
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
            tmp.replace(self._path)
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    #  Keys
    # ------------------------------------------------------------------ #
    @staticmethod
    def _key(encoder_key: str, content_type: str) -> str:
        return f"{platform_tag()}|{encoder_key}|{content_type}"

    # ------------------------------------------------------------------ #
    #  Read side
    # ------------------------------------------------------------------ #
    def bitrate_factor(self, encoder_key: str, content_type: str) -> float:
        with self._lock:
            entry = self._data["by_encoder"].get(self._key(encoder_key, content_type))
            if entry and entry.get("n", 0) >= _MIN_SAMPLES_BEFORE_MEMORY:
                return float(entry.get("bitrate", 1.0))
        return 1.0

    def speed_factor(self, encoder_key: str) -> float:
        with self._lock:
            entry = self._data.get("global", {}).get(f"{platform_tag()}|{encoder_key}")
            if entry and entry.get("n", 0) >= 1:
                return float(entry.get("speed", 1.0))
        return 1.0

    def memory(self) -> dict:
        with self._lock:
            return {
                "encoders": len({k.split("|")[1] for k in self._data["by_encoder"]}),
                "samples": sum(e.get("n", 0) for e in self._data["by_encoder"].values()),
            }

    # ------------------------------------------------------------------ #
    #  Write side
    # ------------------------------------------------------------------ #
    def record(
        self,
        row: VideoRow,
        encoder_key: str,
        predicted_kbps: int,
        predicted_time_sec: float,
        actual_kbps: int,
        actual_time_sec: float,
    ) -> None:
        """Feed one finished encode back into the model."""
        with self._lock:
            key = self._key(encoder_key, row.content_type)
            entry = self._data["by_encoder"].setdefault(key, {"bitrate": 1.0, "n": 0})
            if predicted_kbps > 0 and actual_kbps > 0:
                ratio = _clamp(actual_kbps / predicted_kbps)
                entry["bitrate"] = _ewma(entry.get("bitrate", 1.0), ratio)
            entry["n"] = entry.get("n", 0) + 1

            gkey = f"{platform_tag()}|{encoder_key}"
            g = self._data["global"].setdefault(gkey, {"speed": 1.0, "n": 0})
            if predicted_time_sec > 0 and actual_time_sec > 0:
                # speed factor = how much faster/slower reality is than the model
                ratio = _clamp(predicted_time_sec / actual_time_sec)
                g["speed"] = _ewma(g.get("speed", 1.0), ratio)
            g["n"] = g.get("n", 0) + 1
            self._save()

    def reset(self) -> None:
        with self._lock:
            self._data = {"version": 1, "by_encoder": {}, "global": {}}
            self._save()


def _ewma(old: float, new: float, alpha: float = _ALPHA) -> float:
    return _clamp((1 - alpha) * old + alpha * new)


def _clamp(value: float, bounds=_CLAMP) -> float:
    return max(bounds[0], min(bounds[1], float(value)))


# Process-wide instance used by the UI/engine (tests inject their own).
_default: Calibration | None = None
_default_lock = threading.Lock()


def get_calibration() -> Calibration:
    global _default
    with _default_lock:
        if _default is None:
            _default = Calibration()
        return _default


def set_calibration(cal: Calibration) -> None:
    global _default
    with _default_lock:
        _default = cal

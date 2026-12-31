"""Locate ffmpeg/ffprobe and describe what the local build can do.

The old version ran ``shutil.which`` on every call (4+ times per encode job) and
believed the encoder *list*, which includes encoders that exist but cannot run
(e.g. ``h264_nvenc`` without an NVIDIA GPU). Here:

* paths are resolved once and cached,
* capabilities are inspected once per ffmpeg binary and cached,
* every child process is spawned without a console window on Windows,
* text decoding is explicit UTF-8 so non-ASCII paths work on any locale.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from .paths import app_data_dir, base_dir


class FFmpegNotFound(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
#  Process spawning
# --------------------------------------------------------------------------- #


def subprocess_flags() -> int:
    """Don't flash a console window for every ffmpeg/ffprobe child on Windows."""
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def popen_kwargs() -> dict:
    return {
        "creationflags": subprocess_flags(),
        "encoding": "utf-8",
        "errors": "replace",
        "stdin": subprocess.DEVNULL,
    }


# --------------------------------------------------------------------------- #
#  Discovery
# --------------------------------------------------------------------------- #


def _candidate_paths(name: str) -> list[Path]:
    exe = f"{name}.exe" if os.name == "nt" else name
    base = base_dir()
    roots = [base, base / "bin", base / "ffmpeg", base / "ffmpeg" / "bin"]
    cands = []
    for root in roots:
        cands.append(root / name)
        if exe != name:
            cands.append(root / exe)
    return cands


@lru_cache(maxsize=4)
def find_tool(name: str) -> str:
    for c in _candidate_paths(name):
        if c.is_file():
            return str(c)
    found = shutil.which(name)
    if found:
        return found
    for env in ("FFMPEG_DIR", "FFMPEG_HOME"):
        root = os.environ.get(env)
        if root:
            cand = Path(root) / (f"{name}.exe" if os.name == "nt" else name)
            if cand.is_file():
                return str(cand)
    raise FFmpegNotFound(
        f"Could not find '{name}'.\n\n"
        f"Install FFmpeg and make sure it is on PATH, or place '{name}' "
        f"(or '{name}.exe') inside a 'bin' folder next to the app."
    )


def find_ffmpeg() -> str:
    return find_tool("ffmpeg")


def find_ffprobe() -> str:
    return find_tool("ffprobe")


def clear_caches() -> None:
    """Forget resolved paths/capabilities (used after Settings changes)."""
    find_tool.cache_clear()
    capabilities.cache_clear()


# --------------------------------------------------------------------------- #
#  Runtime hardware probe (the encoder list lies, so we test for real)
# --------------------------------------------------------------------------- #

# Encoders that were listed but failed to initialise on this machine. Populated
# at runtime by probe_hw_encoders() / note_encoder_failure() and consulted by
# core.encoders.pick_encoder so one failed job does not fail the whole batch.
_FAILED_ENCODERS: set[str] = set()


def note_encoder_failure(name: str) -> None:
    if name:
        _FAILED_ENCODERS.add(name)


def encoder_failed(name: str) -> bool:
    return name in _FAILED_ENCODERS


def reset_encoder_failures() -> None:
    _FAILED_ENCODERS.clear()


def probe_hw_encoders(candidates: list[str] | None = None, timeout: float = 20.0) -> dict:
    """Actually try to open each hardware encoder on a 1-frame null encode.

    Returns ``{name: (usable: bool, reason: str)}``. Results are cached in the
    failures set, so this runs once per app session.
    """
    from .encoders import CODECS

    names = candidates or [n for codec in CODECS for n in codec.hw_encoders if has_encoder(n)]
    results: dict = {}
    try:
        ffmpeg = find_ffmpeg()
    except FFmpegNotFound:
        return dict.fromkeys(names, (False, "ffmpeg missing"))
    for name in names:
        if encoder_failed(name):
            results[name] = (False, "failed earlier this session")
            continue
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x144:r=5:d=0.4",
            "-frames:v",
            "2",
            "-c:v",
            name,
            "-f",
            "null",
            NULL_DEVICE,
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=subprocess_flags(),
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            results[name] = (False, str(exc))
            note_encoder_failure(name)
            continue
        ok = res.returncode == 0
        reason = "" if ok else (res.stderr or "").strip().splitlines()[-1:] or [""]
        if not ok:
            reason = (res.stderr or "").strip().splitlines()
            reason = reason[-1] if reason else "failed"
            note_encoder_failure(name)
        results[name] = (ok, reason if isinstance(reason, str) else "")
    return results


NULL_DEVICE = "nul" if os.name == "nt" else "/dev/null"


# --------------------------------------------------------------------------- #
#  Capabilities
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=2)
def capabilities(ffmpeg_path: str | None = None) -> dict:
    """Return ``{"encoders": {name: {"unavailable": bool, "desc": str}}, "hwaccels": set}``.

    First tries to run the bundled ``tools/check_env.py`` with the current
    interpreter (portable, no Qt needed); if that is unavailable the parse is
    done in-process with the very same parser.
    """
    ffmpeg = ffmpeg_path or find_ffmpeg()

    data = _run_check_env_script(ffmpeg)
    if data is None:
        data = _collect_inprocess(ffmpeg)

    encoders = {}
    for item in data.get("encoders", []):
        name = item.get("name")
        if not name:
            continue
        encoders[name] = {
            "unavailable": bool(item.get("external_unavailable")),
            "desc": item.get("desc", ""),
        }
    return {"encoders": encoders, "hwaccels": set(data.get("hwaccels", []))}


def _run_check_env_script(ffmpeg: str) -> dict | None:
    script = base_dir() / "tools" / "check_env.py"
    if not script.is_file():
        return None
    cache_file = app_data_dir() / "env_cache.json"
    try:
        stamp = f"{ffmpeg}|{os.path.getmtime(ffmpeg)}|{script.stat().st_mtime}"
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("stamp") == stamp:
                return cached.get("data")
    except (OSError, ValueError):
        pass
    try:
        res = subprocess.run(
            [sys.executable, str(script), ffmpeg],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            creationflags=subprocess_flags(),
            stdin=subprocess.DEVNULL,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        data = json.loads(res.stdout)
        try:
            cache_file.write_text(json.dumps({"stamp": stamp, "data": data}), encoding="utf-8")
        except OSError:
            pass
        return data
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _collect_inprocess(ffmpeg: str) -> dict:
    try:
        from tools.check_env import collect

        return collect(ffmpeg)
    except Exception:
        return {"encoders": [], "hwaccels": []}


def has_encoder(name: str) -> bool:
    info = capabilities()["encoders"].get(name)
    return bool(info) and not info["unavailable"]


def encoder_desc(name: str) -> str:
    return capabilities()["encoders"].get(name, {}).get("desc", "")


def available_hw_encoders(family: str | None = None) -> list[str]:
    """Usable hardware encoders, preferred order (NVIDIA > Intel > AMD)."""


def ffmpeg_version() -> str:
    try:
        res = subprocess.run(
            [find_ffmpeg(), "-hide_banner", "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=subprocess_flags(),
            stdin=subprocess.DEVNULL,
        )
        return res.stdout.splitlines()[0] if res.stdout else "unknown"
    except (OSError, subprocess.SubprocessError, FFmpegNotFound):
        return "unknown"

"""Filesystem helpers: app data dirs, safe unique names, atomic replace, disk space.

Everything here is pure ``pathlib``/``os``/``shutil`` -- no Qt, no ffmpeg -- so it
is easy to unit-test and safe to use from worker threads.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

APP_NAME = "VideoCompressor"
APP_DIRNAME = "VideoCompressor"


# --------------------------------------------------------------------------- #
#  Locations
# --------------------------------------------------------------------------- #


def base_dir() -> Path:
    """Folder the application lives in (works for both source and frozen exe)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def app_data_dir() -> Path:
    """Per-user writable folder for settings, logs and calibration data."""
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = root / APP_DIRNAME
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        path = Path(tempfile.gettempdir()) / APP_DIRNAME
        path.mkdir(parents=True, exist_ok=True)
    return path


def log_dir() -> Path:
    path = app_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    return app_data_dir() / "settings.json"


def calibration_path() -> Path:
    return app_data_dir() / "calibration.json"


def default_backup_dir(parent: Path | None = None) -> Path:
    """Backups live next to the videos, never in %TEMP% (Disk Cleanup eats those)."""
    root = Path(parent) if parent else Path.home()
    return root / "_compressor_backups"


# --------------------------------------------------------------------------- #
#  Scanning
# --------------------------------------------------------------------------- #

VIDEO_EXTS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".flv",
    ".wmv",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".ts",
    ".mts",
    ".m2ts",
    ".3gp",
    ".ogv",
    ".vob",
    ".divx",
}
AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}


def is_video_file(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix.lower() in VIDEO_EXTS and p.is_file()


def list_video_files(
    folder: str | Path, recursive: bool = False, exclude_dirs: tuple = ()
) -> list[str]:
    """Sorted list of video files in ``folder``.

    When ``recursive`` is true we walk the tree but skip our own output folders
    (``_compressor_backups`` and the configured output dir when it is outside).
    """
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(str(folder))
    skip = {p.lower() for p in exclude_dirs}
    skip.add("_compressor_backups")

    found: list[str] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d.lower() not in skip and not d.startswith(".")]
            for name in filenames:
                p = Path(dirpath) / name
                if is_video_file(p):
                    found.append(str(p))
    else:
        try:
            with os.scandir(root) as it:
                for entry in it:
                    if entry.is_file(follow_symlinks=False) and is_video_file(entry.path):
                        found.append(entry.path)
        except OSError as exc:
            raise NotADirectoryError(str(exc)) from exc
    found.sort(key=lambda s: Path(s).name.lower())
    return found


# --------------------------------------------------------------------------- #
#  Naming
# --------------------------------------------------------------------------- #


def unique_path(target: str | Path, label: str = "") -> Path:
    """Never overwrite: append `` (2)``, `` (3)`` ... if the name is taken."""
    p = Path(target)
    if label:
        p = p.with_name(f"{p.stem} {label}{p.suffix}")
    if not p.exists():
        return p
    for i in range(2, 10000):
        cand = p.with_name(f"{p.stem} ({i}){p.suffix}")
        if not cand.exists():
            return cand
    raise FileExistsError(str(p))


def file_signature(path: str | Path, chunk: int = 256 * 1024) -> str:
    """Cheap content fingerprint used to avoid duplicate backups.

    Hash of (size, first chunk, last chunk) -- deliberately fast: a real full
    hash of a 20 GB file would cost more than the encode itself.
    """
    p = Path(path)
    stat = p.stat()
    h = hashlib.blake2b(digest_size=12)
    h.update(str(stat.st_size).encode())
    with open(p, "rb") as fh:
        h.update(fh.read(chunk))
        if stat.st_size > chunk * 2:
            fh.seek(-chunk, os.SEEK_END)
            h.update(fh.read(chunk))
    return h.hexdigest()


def planned_output_path(source: str | Path, settings, action_name: str) -> Path:
    """Where an encode would write (used for free-space checks and previews)."""
    src = Path(source)
    out_dir = Path(settings.output_dir) if getattr(settings, "output_dir", "") else src.parent
    if action_name == "Replace":
        return src
    suffix = getattr(settings, "suffix_convert", "_converted")
    return out_dir / f"{src.stem}{suffix}{src.suffix}"


# --------------------------------------------------------------------------- #
#  Space / atomicity
# --------------------------------------------------------------------------- #


def free_space(path: str | Path) -> int:
    p = Path(path)
    probe = p if p.exists() else p.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(str(probe)).free


def ensure_space(path: str | Path, needed_bytes: int, margin: float = 1.10) -> tuple[bool, str]:
    try:
        free = free_space(path)
    except OSError as exc:
        return False, f"cannot check free space: {exc}"
    need = int(needed_bytes * margin)
    if free < need:
        from .models import human_size

        return False, (
            f"not enough free space in {Path(path).parent}: "
            f"need ~{human_size(need)}, have {human_size(free)}"
        )
    return True, ""


def fsync_file(path: str | Path) -> None:
    """Flush a file to disk so a crash right after cannot leave a truncated file."""
    try:
        with open(path, "rb+") as fh:
            os.fsync(fh.fileno())
    except (OSError, ValueError):
        pass


def fsync_dir(path: str | Path) -> None:
    """Flush the directory entry (POSIX only; Windows has no such API)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_move(src: str | Path, dst: str | Path) -> None:
    """Move ``src`` to ``dst`` atomically when on the same volume.

    ``os.replace`` is atomic per-volume. Across volumes it raises OSError; in
    that case we copy into ``dst.part`` next to the destination, fsync, then
    replace -- so ``dst`` never exists in a half-written state.
    """
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(str(src), str(dst))
        fsync_dir(dst.parent)
        return
    except OSError:
        pass
    part = dst.with_name(dst.name + ".part")
    shutil.copy2(str(src), str(part))
    fsync_file(part)
    os.replace(str(part), str(dst))
    fsync_dir(dst.parent)
    try:
        src.unlink()
    except OSError:
        pass


def atomic_copy_and_replace(new_file: str | Path, original: str | Path) -> Path:
    """Replace ``original`` with ``new_file`` keeping the original recoverable.

    Steps: original -> ``.orig.bak`` (atomic), new -> original (atomic), then the
    ``.bak`` is deleted. If the second step fails the backup is restored, so the
    original is never lost (the old code could delete the source and then fail).
    """
    original = Path(original)
    new_file = Path(new_file)
    bak = original.with_name(original.name + ".orig.bak")
    try:
        if bak.exists():
            bak.unlink()
    except OSError:
        pass
    atomic_move(original, bak)
    try:
        atomic_move(new_file, original)
    except Exception:
        try:
            atomic_move(bak, original)
        except Exception:
            pass
        raise
    try:
        bak.unlink()
    except OSError:
        pass
    return original


def remove_quietly(path: str | Path | None) -> None:
    if not path:
        return
    try:
        Path(path).unlink()
    except OSError:
        pass


def iter_temp_files(folder: str | Path) -> list[Path]:
    """Leftover partial encodes (``*.compressing*`` / ``*.part``) in a folder."""
    out = []
    try:
        for entry in Path(folder).iterdir():
            name = entry.name
            if entry.is_file() and (
                ".compressing" in name or name.endswith(".part") or name.endswith(".orig.bak")
            ):
                out.append(entry)
    except OSError:
        pass
    return out


def open_in_file_manager(path: str | Path) -> bool:
    """Reveal a file or open a folder in the OS file manager. Returns success."""
    import subprocess

    p = Path(path)
    if not p.exists():
        return False
    try:
        if os.name == "nt":
            if p.is_dir():
                os.startfile(str(p))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["explorer", "/select,", str(p)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p) if p.is_dir() else "-R", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p if p.is_dir() else p.parent)])
        return True
    except OSError:
        return False


def single_instance_lock(name: str = APP_DIRNAME) -> bool:
    """Best-effort single-instance guard.

    Returns True when this process owns the lock. Uses a lock file with the pid
    written inside; a stale lock (process not running) is reclaimed.
    """
    lock_path = app_data_dir() / f"{name}.lock"
    try:
        if lock_path.exists():
            try:
                pid = int(lock_path.read_text(encoding="utf-8").strip() or "0")
            except (OSError, ValueError):
                pid = 0
            if pid and _pid_alive(pid):
                return False
        lock_path.write_text(str(os.getpid()), encoding="utf-8")
        return True
    except OSError:
        return True  # never block startup because of a lock file


def release_instance_lock(name: str = APP_DIRNAME) -> None:
    lock_path = app_data_dir() / f"{name}.lock"
    try:
        if lock_path.exists() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink()
    except OSError:
        pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0 or pid > 0x7FFFFFFF:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            kernel32.CloseHandle(handle)
            return True
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

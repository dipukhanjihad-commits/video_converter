# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Video Compressor.

Build a self-contained executable:

    pip install -r requirements-dev.txt
    pyinstaller build.spec

Key points:

* ``tools/check_env.py`` is bundled as data because the app runs it with the
  user's interpreter to detect hardware encoders (see core/ffmpeg_utils.py).
* If ``bin/ffmpeg.exe`` and ``bin/ffprobe.exe`` exist next to this file they are
  embedded; otherwise the app uses FFmpeg from PATH at runtime.
* Qt is trimmed to the modules actually imported to keep the build small.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH)  # noqa: F821 - injected by PyInstaller
APP_NAME = "VideoCompressor"

datas = [(str(ROOT / "tools" / "check_env.py"), "tools")]

# Optional bundled binaries: bin/ffmpeg.exe + bin/ffprobe.exe
bin_dir = ROOT / "bin"
has_bundled_ffmpeg = False
if bin_dir.is_dir():
    for name in ("ffmpeg.exe", "ffprobe.exe", "ffmpeg", "ffprobe"):
        candidate = bin_dir / name
        if candidate.is_file():
            datas.append((str(candidate), "."))
            has_bundled_ffmpeg = True

hiddenimports = collect_submodules("core") + collect_submodules("ui")

excludes = [
    "tkinter", "unittest", "pydoc", "doctest", "test", "distutils", "setuptools",
    "pip", "xmlrpc", "pdb", "lib2to3",
    # Qt modules this app never imports. Note: core.* modules are deliberately
    # NOT excluded -- doing so installs a meta-path blocker that breaks the
    # project's own package at runtime.
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml", "PySide6.Qt3DCore",
    "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf",
    "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtBluetooth", "PySide6.QtNfc",
    "PySide6.QtPositioning", "PySide6.QtSerialPort", "PySide6.QtWebSockets",
    "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtNetworkAuth",
    "PySide6.QtTextToSpeech", "PySide6.QtSensors", "PySide6.QtSpatialAudio",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # GUI app: never flash a console window
    disable_windowed_traceback=False,
    icon=None,
    version=None,
)

if has_bundled_ffmpeg:
    print("[build.spec] embedding bin/ffmpeg.exe and bin/ffprobe.exe")
else:
    print("[build.spec] no bin/ffmpeg found: the app will use FFmpeg from PATH")

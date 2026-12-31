# Video Compressor

A batch video compressor with a PySide6 GUI that drives FFmpeg — built around one
rule: **never hand you a "compressed" file that is bigger than the original.**

![Screenshot](docs/screenshot.png)

## Why this exists

Most "make my videos smaller" tools pick a bitrate from a table and re-encode
everything. That silently grows files (static slideshows, already-optimised
downloads), produces files some players/phones can't decode (10-bit or 4:4:4
output, HDR metadata stripped), and offers "Replace" buttons that delete the
original before anyone checks the result.

This app:

* decides **per file** whether re-encoding can actually help and skips the ones
  where it cannot ("no size gain expected"),
* encodes with **constant quality (CRF)** by default — one pass, no guesswork about
  target sizes,
* always writes **8-bit yuv420p / H.264 or H.265 compatible** output unless you
  explicitly ask for 10-bit, and preserves HDR signalling,
* copies audio untouched when possible,
* verifies every output by **decoding it end-to-end** before it replaces anything,
* keeps a **verified backup outside `%TEMP%`** when replacing originals.

## Highlights

| Area | What you get |
|---|---|
| Codecs | H.265/HEVC, H.264, AV1 (SVT-AV1) |
| Speed | Hardware encoding (NVENC / Quick Sync / AMF / VideoToolbox) with automatic software fallback, **N parallel jobs** |
| Modes | Constant quality (CRF) or true two-pass target size (with VBV) |
| Sizing | Content-aware bitrate model, per-file "quality" override, `aq-mode=4` (measured ~25% smaller at no speed cost) |
| Audio | Keep original (copy), re-encode to AAC/Opus, remove, downmix, loudness normalisation |
| Safety | Decode-verified output, verified backups, atomic replace that restores the original if anything fails, free-space pre-check, stale-partial-file cleanup |
| Queue | Drag & drop, recursive scan, filters, sorting, per-row overrides, pause/resume/cancel, retry failed, ETA |
| Learning | Expected size/time are **re-calibrated from your own results**, per encoder and content type |
| Persistence | Settings, window layout and last folder survive restarts |
| Diagnostics | Rotating log file, in-app log with levels (including ffmpeg errors), "show the exact ffmpeg command" |

## Install

### 1. Python dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. FFmpeg

FFmpeg is not a Python package. Any of these work:

* **Windows:** `winget install Gyan.FFmpeg` (or download a build from
  <https://www.gyan.dev/ffmpeg/builds/>)
* **macOS:** `brew install ffmpeg`
* **Linux:** `sudo apt install ffmpeg`
* **Or** drop `ffmpeg`/`ffmpeg.exe` and `ffprobe`/`ffprobe.exe` into a `bin/`
  folder next to `main.py` (used first, so a portable checkout is self-contained)

The app tells you exactly what your build supports (encoders, hardware
acceleration) in **Settings → System**.

### 3. Run

```bash
python main.py
```

## Usage

1. **Browse…** a folder (or drop files/folders on the window). Scanning probes each
   file and, if enabled, detects its content type from a short sample.
2. Review the table. Green rows shrink, red rows would grow — those are pre-checked
   off automatically.
3. Adjust per row (**Content type**, **Target**, **Quality**, **Action**) or use
   **Apply to checked rows** for bulk changes.
4. **Start**. Watch progress per row and in the status bar; **Pause** lets running
   jobs finish, **Cancel** stops immediately (kills ffmpeg and removes partial files).
5. **Open output folder** / **Open backups** to find the results.

### Quality vs size

| Setting | Effect |
|---|---|
| Quality level (Maximum compression → High) | ±crf steps per file |
| Base CRF (Settings) | lower = better/bigger; 20–26 is the sweet spot for HEVC |
| Preset | slower = smaller at the same CRF (with steep time cost after `fast`) |
| Maximum compression | one slower preset + 10-bit when the source is 10-bit |

**Measured on this machine** (480p, 3 s test clip, x265): `aq-mode=4` → 272 KB →
230 KB (−16%) at identical speed; `ultrafast → medium` → ~0% size change.
That is why the app keeps `aq-mode=4` always on and does not silently jump to
`veryslow`.

### Replace vs Convert

* **Convert** writes `name_converted.mp4` next to the source (or into your output folder).
* **Replace** swaps the original: the result is decoded/verified first, the original
  is copied to a backup folder and verified, then the files are swapped atomically.
  If anything fails midway, the original is restored.

## How the estimates work

Expected size = predicted bitrate (content type × target resolution × CRF ×
encoder efficiency) × duration + audio + container overhead. Bitrate is capped at
the source's own bitrate (a re-encode cannot add detail). After each encode the
prediction is compared with reality and a correction factor is stored per
encoder/content type — the estimates converge on your machine and your content.

Target-size mode uses two passes with VBV and reports when a requested size is
below the quality floor.

## Configuration

Settings live in JSON under your app-data folder (**Help → Data folder**):

* Windows: `%APPDATA%\VideoCompressor\settings.json`
* macOS: `~/Library/Application Support/VideoCompressor/settings.json`
* Linux: `~/.config/VideoCompressor/settings.json`

Alongside it: `calibration.json` (learned estimates), `logs/video-compressor.log`
(rotating) and a `.lock` file used to prevent two instances from encoding at once.

## Building a standalone executable

```bash
pip install -r requirements-dev.txt
pyinstaller build.spec --noconfirm
```

`build.spec` bundles `tools/check_env.py` (hardware detection) and, when present,
`bin/ffmpeg.exe` + `bin/ffprobe.exe`. Without them the exe uses FFmpeg from `PATH`.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .        # lint
black --check .     # format
pytest -q           # 244 tests; real-encode tests skip if ffmpeg is missing
```

Layout:

```
main.py              entry point (logging, single-instance lock, teardown)
core/                no Qt: models, probe, estimator, encoder, planner, verify...
  models.py          rows, settings, enums, formatting, resolution ladder
  probe.py           ffprobe parsing (HDR, rotation, VFR, bit depth, bitrate)
  estimator.py       content-aware bitrate/time model + skip logic
  encoders.py        codec registry, hardware detection and fallback
  encoder.py         ffmpeg command construction and job execution
  planner.py         batch planning + parallel scheduler (pause/resume/cancel)
  verify.py          layered output verification (incl. full decode check)
  paths.py           atomic file operations, scanning, free space, locking
  calibration.py     learned correction factors
  analysis.py        content-type detection
  settings_store.py  JSON persistence
  applog.py          rotating file log + GUI ring buffer
ui/                  PySide6 widgets only
tools/check_env.py   ffmpeg capability report (also runs standalone)
tests/               unit + integration + headless GUI tests
```

`core` has no Qt imports, so everything except the widgets is testable headless.

## Limitations

* Target-size two-pass is approximate on very short clips (a few seconds).
* Content-type detection is heuristic (packet statistics + a few decoded samples).
* VAAPI encoding needs `libva` set up correctly; the app falls back to software if
  a hardware encoder cannot be opened.
* The queue is not saved between runs (settings and window layout are).

## License

MIT — see `LICENSE`.

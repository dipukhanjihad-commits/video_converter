"""Print a JSON description of the local ffmpeg build's capabilities.

This script is shipped with the application and executed with the user's own
Python interpreter (the same interpreter that runs the GUI) as a portable way of
classifying ffmpeg's ``-encoders`` output.

Why not ``ffmpeg -h encoder=X``?  That command exits successfully for encoders
that exist in the list but are *not usable* (e.g. ``h264_nvenc`` on a machine
without a GPU), so it is not a reliable capability test.  The encoder list marks
those with an ``S`` flag (external library unavailable) and actual encodes are
what ultimately decide; the Planner falls back to software automatically.

Output schema::

    {"ffmpeg": "...", "encoders": [{"name": "libx264", "desc": "...",
                                    "external_unavailable": false}],
     "hwaccels": ["cuda", ...]}

Run standalone for diagnostics:  python tools/check_env.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

_ENCODER_LINE = re.compile(r"^\s([VAS][F.S][S.][X.][B.][D.])\s+(\S+)\s+(.*)$")


def parse_encoders(text: str) -> list:
    out = []
    for line in text.splitlines():
        m = _ENCODER_LINE.match(line)
        if not m:
            continue
        flags, name, desc = m.groups()
        out.append(
            {
                "name": name,
                "desc": desc.strip(),
                "external_unavailable": "S" in flags,
            }
        )
    return out


def parse_hwaccels(text: str) -> list:
    names = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.endswith("Hardware acceleration methods:"):
            continue
        names.append(line)
    return names


def collect(ffmpeg: str) -> dict:
    enc = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    try:
        hw = subprocess.run(
            [ffmpeg, "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        ).stdout
    except Exception:  # pragma: no cover - very old ffmpeg
        hw = ""
    return {
        "ffmpeg": ffmpeg,
        "encoders": parse_encoders(enc.stdout),
        "hwaccels": parse_hwaccels(hw),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "usage: check_env.py <ffmpeg-path>"}))
        return 2
    try:
        data = collect(sys.argv[1])
    except Exception as exc:  # pragma: no cover - defensive
        print(json.dumps({"error": str(exc)}))
        return 1
    print(json.dumps(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())

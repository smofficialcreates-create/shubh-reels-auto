"""Renders the same Hinglish line in four candidate voices so the owner can listen and choose."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

from . import tts

LINE = ["Main Shubh hoon.", "Aapka inbox kabhi empty nahi hota, kyunki aap sab kuch ek jagah dump karte ho.",
        "Ye ek prompt try karo: apne notes ko three groups mein sort karo.", "Aap kya try karoge?"]
CANDIDATES = [   # name, voice, rate, pitch
    ("1-prabhat-young", "en-IN-PrabhatNeural", "+6%", "+18Hz"),
    ("2-prabhat-younger", "en-IN-PrabhatNeural", "+10%", "+30Hz"),
    ("3-madhur-hindi", "hi-IN-MadhurNeural", "+6%", "+12Hz"),
    ("4-neerja-indian-english-female", "en-IN-NeerjaNeural", "+6%", "+0Hz"),
]


def main() -> int:
    out = os.path.join("out", "voices")
    os.makedirs(out, exist_ok=True)
    ok = 0
    for name, voice, rate, pitch in CANDIDATES:
        try:
            nar = tts.synth_edge(LINE, voice, rate, pitch)
            raw = os.path.join(out, name + ".raw")
            (nar.audio * 32767).astype(np.int16).tofile(raw)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(nar.sr), "-ac", "1", "-i", raw,
                            os.path.join(out, name + ".mp3")], check=True)
            os.remove(raw)
            print(f"ok   {name}: {voice} rate {rate} pitch {pitch}")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {name}: {voice}: {type(e).__name__}: {str(e)[:150]}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

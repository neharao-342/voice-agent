"""Download the Piper TTS voice (about 60 MB, once).

    python scripts/setup_models.py                       # default: en_US-lessac-medium
    python scripts/setup_models.py en_US-lessac-low      # smaller / faster, 16 kHz
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "server" / "models" / "piper"

voice = sys.argv[1] if len(sys.argv) > 1 else "en_US-lessac-medium"
DEST.mkdir(parents=True, exist_ok=True)
print(f"Downloading Piper voice {voice} -> {DEST}")
try:
    import piper_tts  # noqa: F401
    module = "piper_tts.download_voices"     # piper-tts >= 1.9
except ImportError:
    module = "piper.download_voices"         # older piper-tts
subprocess.run([sys.executable, "-m", module, voice, "--download-dir", str(DEST)], check=True)
onnx = DEST / f"{voice}.onnx"
if not onnx.exists():
    sys.exit(f"download finished but {onnx} is missing")
print(f"OK: {onnx}")
if voice != "en_US-lessac-medium":
    print(f"Set TTS_VOICE={onnx} in .env to use it.")

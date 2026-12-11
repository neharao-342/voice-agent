"""All tunable settings in one place. Every value can be overridden with an
environment variable of the same name (e.g. VAD_START_THRESHOLD=0.6)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class VADConfig:
    # Probability needed to count a frame as speech (entering speech).
    start_threshold: float = field(default_factory=lambda: _f("VAD_START_THRESHOLD", 0.5))
    # Probability below which a frame counts as silence (leaving speech).
    # Lower than start_threshold = hysteresis, so speech doesn't flicker on/off.
    end_threshold: float = field(default_factory=lambda: _f("VAD_END_THRESHOLD", 0.35))
    # Speech must last this long before we fire speech_start (filters clicks/coughs).
    min_speech_ms: int = field(default_factory=lambda: _i("VAD_MIN_SPEECH_MS", 96))
    # Silence must last this long before we fire speech_end (end of the user's turn).
    min_silence_ms: int = field(default_factory=lambda: _i("VAD_MIN_SILENCE_MS", 320))
    # Audio kept from before speech_start so the first syllable isn't cut off.
    pre_roll_ms: int = field(default_factory=lambda: _i("VAD_PRE_ROLL_MS", 256))
    # Force-end very long utterances.
    max_utterance_s: float = field(default_factory=lambda: _f("VAD_MAX_UTTERANCE_S", 30.0))
    # Speculative end-of-turn: after this much silence we already START the reply pipeline
    # (speech_pause). If the user keeps talking it is cancelled (speech_resume); if silence
    # reaches min_silence_ms (speech_end) the already-running reply is released.
    speculative_ms: int = field(default_factory=lambda: _i("VAD_SPECULATIVE_MS", 128))


@dataclass(frozen=True)
class VisionConfig:
    # --- frame filter (which incoming frames become keyframes) ---
    # A frame is "new" if any 1/48th of the image changed by this many grey levels (0-255),
    # after removing global brightness. Raised automatically if the camera is noisy.
    change_threshold: float = field(default_factory=lambda: _f("VISION_CHANGE_THRESHOLD", 8.0))
    # ...or if overall brightness changed this much (e.g. a light switched on/off).
    bright_threshold: float = field(default_factory=lambda: _f("VISION_BRIGHT_THRESHOLD", 25.0))
    # The scene counts as "settled" when consecutive frames differ by less than this.
    settle_threshold: float = field(default_factory=lambda: _f("VISION_SETTLE_THRESHOLD", 6.0))
    # ...for this many frames in a row (2 = the hand has really stopped moving).
    settle_frames: int = field(default_factory=lambda: _i("VISION_SETTLE_FRAMES", 2))
    # Adaptive noise floor: thresholds are at least noise_mult x the camera's typical frame-to-frame noise.
    noise_mult: float = field(default_factory=lambda: _f("VISION_NOISE_MULT", 3.0))
    # If the scene keeps moving, keep the sharpest frame seen after this long anyway.
    max_settle_ms: int = field(default_factory=lambda: _i("VISION_MAX_SETTLE_MS", 800))
    min_interval_s: float = field(default_factory=lambda: _f("VISION_MIN_INTERVAL_S", 0.4))
    heartbeat_s: float = field(default_factory=lambda: _f("VISION_HEARTBEAT_S", 10.0))
    # --- prompt-ready encoding ---
    max_side: int = field(default_factory=lambda: _i("VISION_MAX_SIDE", 512))
    jpeg_quality: int = field(default_factory=lambda: _i("VISION_JPEG_QUALITY", 80))
    # --- per-turn selection ---
    buffer_size: int = field(default_factory=lambda: _i("VISION_BUFFER_SIZE", 8))
    max_images_per_turn: int = field(default_factory=lambda: _i("VISION_MAX_IMAGES", 3))
    lookback_s: float = field(default_factory=lambda: _f("VISION_LOOKBACK_S", 1.0))
    # Token estimate. Groq's qwen/qwen3.8-27b counts a fixed 2,048 tokens per image (Groq vision docs).
    # Set VISION_TOKENS_PER_IMAGE=0 to estimate from size instead: ceil(w/patch) * ceil(h/patch).
    # The real prompt-token count from the API is logged per turn to check this.
    tokens_per_image: int = field(default_factory=lambda: _i("VISION_TOKENS_PER_IMAGE", 2048))
    patch_px: int = field(default_factory=lambda: _i("VISION_PATCH_PX", 28))
    # --- adaptive capture rate (server tells the browser how many fps to send) ---
    fps_high: float = field(default_factory=lambda: _f("VISION_FPS_HIGH", 5.0))
    fps_low: float = field(default_factory=lambda: _f("VISION_FPS_LOW", 2.0))
    static_after_s: float = field(default_factory=lambda: _f("VISION_STATIC_AFTER_S", 3.0))
    # Save every received frame to logs/frames/<session>/ for offline evaluation.
    record_frames: bool = field(default_factory=lambda: os.getenv("RECORD_FRAMES", "0") == "1")


@dataclass(frozen=True)
class LLMConfig:
    # "groq" or "mock". Default: groq if GROQ_API_KEY is set, otherwise mock (pipeline test mode).
    provider: str = field(default_factory=lambda: os.getenv(
        "LLM_PROVIDER", "groq" if os.getenv("GROQ_API_KEY") else "mock"))
    api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""), repr=False)
    base_url: str = field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
    stt_model: str = field(default_factory=lambda: os.getenv("STT_MODEL", "whisper-large-v3-turbo"))
    stt_language: str = field(default_factory=lambda: os.getenv("STT_LANGUAGE", "en"))
    vlm_model: str = field(default_factory=lambda: os.getenv("VLM_MODEL", "qwen/qwen3.8-27b"))
    # "none" turns Qwen's thinking off (no hidden reasoning tokens before the answer). Empty = don't send.
    reasoning_effort: str = field(default_factory=lambda: os.getenv("VLM_REASONING_EFFORT", "none"))
    temperature: float = field(default_factory=lambda: _f("VLM_TEMPERATURE", 0.3))
    max_tokens: int = field(default_factory=lambda: _i("VLM_MAX_TOKENS", 150))
    history_turns: int = field(default_factory=lambda: _i("HISTORY_TURNS", 6))
    timeout_s: float = field(default_factory=lambda: _f("LLM_TIMEOUT_S", 15.0))
    keepalive_s: float = field(default_factory=lambda: _f("LLM_KEEPALIVE_S", 20.0))
    # mock provider latencies (for testing without an API key)
    mock_stt_ms: int = field(default_factory=lambda: _i("MOCK_STT_MS", 180))
    mock_ttft_ms: int = field(default_factory=lambda: _i("MOCK_TTFT_MS", 250))
    mock_tokens_per_s: float = field(default_factory=lambda: _f("MOCK_TOKENS_PER_S", 150))


@dataclass(frozen=True)
class TTSConfig:
    # "auto" = piper if the voice file exists, else espeak-ng if installed.
    engine: str = field(default_factory=lambda: os.getenv("TTS_ENGINE", "auto"))
    voice: Path = field(default_factory=lambda: Path(os.getenv(
        "TTS_VOICE", ROOT / "server" / "models" / "piper" / "en_US-lessac-medium.onnx")))
    length_scale: float = field(default_factory=lambda: _f("TTS_LENGTH_SCALE", 0.95))   # <1 = faster speech
    out_chunk_ms: int = field(default_factory=lambda: _i("TTS_OUT_CHUNK_MS", 100))      # WebSocket audio frame size
    # Text chunking for streaming: the FIRST chunk is cut early so audio starts ASAP.
    first_chunk_min_words: int = field(default_factory=lambda: _i("TTS_FIRST_MIN_WORDS", 3))
    first_chunk_max_words: int = field(default_factory=lambda: _i("TTS_FIRST_MAX_WORDS", 8))
    chunk_max_words: int = field(default_factory=lambda: _i("TTS_CHUNK_MAX_WORDS", 24))


@dataclass(frozen=True)
class BargeInConfig:
    enabled: bool = field(default_factory=lambda: os.getenv("BARGE_IN", "1") == "1")
    # While the agent is speaking, the user must produce this many ms of confident speech
    # (Silero probability >= threshold) to interrupt. Stricter than normal turn-taking.
    threshold: float = field(default_factory=lambda: _f("BARGE_THRESHOLD", 0.6))
    min_ms: int = field(default_factory=lambda: _i("BARGE_MIN_MS", 96))
    # Reference-based echo guard (server/app/echo.py): the server knows exactly which TTS audio is
    # playing, so it predicts the echo level in each mic frame (delay + leak gain estimated online by
    # correlating mic and reference loudness). A frame only counts toward a barge-in if it is louder
    # than echo_gain x predicted echo. Headphones / good echo cancellation -> learned leak ~0 -> easy
    # barge-in; loud speakers -> the user must be clearly louder than the echo.
    # echo_window_ms = largest echo delay searched (network + device + room). Off: BARGE_ECHO_GUARD=0.
    echo_guard: bool = field(default_factory=lambda: os.getenv("BARGE_ECHO_GUARD", "1") == "1")
    echo_gain: float = field(default_factory=lambda: _f("BARGE_ECHO_GAIN", 2.0))
    echo_coupling_prior: float = field(default_factory=lambda: _f("BARGE_ECHO_COUPLING_PRIOR", 0.5))
    echo_window_ms: int = field(default_factory=lambda: _i("BARGE_ECHO_WINDOW_MS", 480))
    # Absolute minimum mic level (RMS, 0..1) for a barge-in frame (~ -34 dBFS). Faint echo and
    # background voices stay below it; normal speech with the browser's auto-gain is well above.
    min_rms: float = field(default_factory=lambda: _f("BARGE_MIN_RMS", 0.02))


@dataclass(frozen=True)
class Settings:
    sample_rate: int = 16000
    frame_samples: int = 512                     # 32 ms at 16 kHz (Silero's frame size)
    vad_model_path: Path = field(
        default_factory=lambda: Path(os.getenv("VAD_MODEL_PATH", ROOT / "server" / "models" / "silero_vad.onnx")))
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("LOG_DIR", ROOT / "logs")))
    client_dir: Path = ROOT / "client"
    audio_queue_max: int = field(default_factory=lambda: _i("AUDIO_QUEUE_MAX", 256))   # ~8 s of audio
    out_queue_max: int = field(default_factory=lambda: _i("OUT_QUEUE_MAX", 1000))
    vad_prob_every_n_frames: int = 3             # send VAD probability to the UI ~10x/second
    stats_interval_s: float = 1.0
    # Save the images sent to the VLM for every turn to logs/turn_images/<session>/
    save_turn_images: bool = field(default_factory=lambda: os.getenv("SAVE_TURN_IMAGES", "0") == "1")
    vad: VADConfig = field(default_factory=VADConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    barge: BargeInConfig = field(default_factory=BargeInConfig)


settings = Settings()

"""
Central configuration for the Arabic Audio Segmentation pipeline.
Edit values here — or override per-run via CLI flags (see run.py --help).
"""

CONFIG = {
    # ── Model settings ────────────────────────────────────────────────
    # Options: "tiny", "base", "small", "medium", "large-v2" (best Arabic quality)
    "whisper_model": "medium",
    "language": "ar",

    # ── Segmentation constraints ──────────────────────────────────────
    "min_duration": 2.0,       # seconds — shorter segments are discarded
    "max_duration": 15.0,      # seconds — hard split if exceeded
    "target_duration": 7.0,    # seconds — preferred segment length
    "min_silence_ms": 300.0,   # ms inter-word gap to treat as a split candidate

    # ── Audio ─────────────────────────────────────────────────────────
    "sample_rate": 16_000,     # WhisperX requires 16 kHz

    # ── Dataset ───────────────────────────────────────────────────────
    "dataset_name": "HuggingPanda/Saudi_Podcasts_ASR",
    "dataset_split": "train",

    # ── Output ────────────────────────────────────────────────────────
    "output_dir": "outputs/segments",
    "csv_path": "outputs/segments_metadata.csv",

    # ── Speaker diarization (bonus) ───────────────────────────────────
    # Requires: pip install pyannote.audio
    # Get a free token at https://hf.co/settings/tokens
    # Accept pyannote terms at https://hf.co/pyannote/speaker-diarization-3.1
    "hf_token": "YOUR_HF_TOKEN_HERE",   # set to None to skip diarization
}

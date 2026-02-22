"""
Arabic Audio Segmentation Pipeline
====================================
Core processing logic: alignment → segmentation → diarization → export.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class WordToken:
    """A single word with its forced-alignment timestamps."""
    word: str
    start: float
    end: float


@dataclass
class Segment:
    """An output segment ready for export."""
    row_id: int
    seg_id: int
    start: float
    end: float
    duration: float
    transcription: str
    audio_path: str
    speaker: str = "SPEAKER_UNKNOWN"
    kept: bool = True
    discard_reason: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────────────────

ARABIC_SENT_ENDINGS = ("۔", "؟", "!", ".", "،", "؛")
ARABIC_CONNECTORS = {"و", "ف", "ثم", "لكن", "أو", "بل", "أم"}


def normalize_arabic(text: str) -> str:
    """Strip invisible Unicode chars and normalise whitespace."""
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def is_sentence_boundary(word: str) -> bool:
    return word.rstrip().endswith(ARABIC_SENT_ENDINGS)


# ─────────────────────────────────────────────────────────────────────────────
# Alignment
# ─────────────────────────────────────────────────────────────────────────────

def get_word_tokens(
    audio_array: np.ndarray,
    sr: int,
    asr_model,
    align_model,
    align_metadata,
    device: str,
    target_sr: int = 16_000,
    language: str = "ar",
) -> List[WordToken]:
    """
    Transcribe + forced-align one audio clip with WhisperX.
    Returns a list of WordToken objects with precise timestamps.
    """
    if sr != target_sr:
        audio_array = librosa.resample(audio_array.astype(np.float32),
                                       orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    audio_f32 = audio_array.astype(np.float32)

    # 1. Transcribe
    result = asr_model.transcribe(audio_f32, batch_size=16, language=language)

    # 2. Forced alignment → word timestamps
    import whisperx
    aligned = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio_f32,
        device,
        return_char_alignments=False,
    )

    tokens: List[WordToken] = []
    for seg in aligned.get("segments", []):
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                tokens.append(WordToken(
                    word=w["word"],
                    start=round(w["start"], 3),
                    end=round(w["end"], 3),
                ))
    return tokens


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation
# ─────────────────────────────────────────────────────────────────────────────

def find_split_points(
    tokens: List[WordToken],
    min_duration: float = 2.0,
    max_duration: float = 15.0,
    target_duration: float = 7.0,
    min_silence_ms: float = 300.0,
) -> List[float]:
    """
    Greedy algorithm that selects split timestamps between words.

    Priority order:
      1. Hard split when accumulating segment would exceed max_duration.
      2. Sentence boundary (Arabic punctuation) once segment ≥ 80% of target.
      3. Long pause (≥ min_silence_ms) once segment ≥ 80% of target.

    The exact cut is placed at the midpoint of the inter-word gap so neither
    adjacent audio clip is clipped.
    """
    if not tokens:
        return []

    min_gap = min_silence_ms / 1000.0
    near_target = target_duration * 0.8

    split_points: List[float] = [tokens[0].start]
    seg_start = tokens[0].start

    for i, tok in enumerate(tokens):
        current_dur = tok.end - seg_start
        next_gap = (tokens[i + 1].start - tok.end) if i + 1 < len(tokens) else 0.0

        must_split = current_dur >= max_duration
        want_split = (
            current_dur >= near_target
            and (is_sentence_boundary(tok.word) or next_gap >= min_gap)
        )

        if (must_split or want_split) and i + 1 < len(tokens):
            cut = tok.end + next_gap / 2
            split_points.append(round(cut, 3))
            seg_start = cut

    split_points.append(tokens[-1].end)
    return split_points


def tokens_in_range(
    tokens: List[WordToken], start: float, end: float
) -> List[WordToken]:
    """Words whose midpoint falls within [start, end]."""
    return [t for t in tokens if start <= (t.start + t.end) / 2 <= end]


def is_incomplete_utterance(
    text: str,
    seg_start: float,
    seg_end: float,
    clip_start: float,
    clip_end: float,
) -> Tuple[bool, str]:
    """
    Detect truncated boundary fragments that should be discarded.
    Returns (should_discard, reason).
    """
    text = text.strip()
    if not text:
        return True, "empty_transcription"

    words = text.split()
    at_clip_start = abs(seg_start - clip_start) < 0.15
    at_clip_end = abs(seg_end - clip_end) < 0.15

    # Too few words at a clip boundary → likely truncated
    if (at_clip_start or at_clip_end) and len(words) <= 2:
        return True, "too_few_words_at_boundary"

    # Starts mid-thought with a connector at the very beginning of the clip
    if at_clip_start and words[0] in ARABIC_CONNECTORS and len(words) < 5:
        return True, "starts_with_connector_at_boundary"

    return False, ""


# ─────────────────────────────────────────────────────────────────────────────
# Speaker diarization
# ─────────────────────────────────────────────────────────────────────────────

def run_diarization(
    audio_array: np.ndarray,
    sr: int,
    diarization_pipeline,
) -> List[Tuple[float, float, str]]:
    """
    Run pyannote diarization on one audio clip.
    Returns [(start, end, speaker_label), ...].
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
        sf.write(tmp_path, audio_array, sr)
    try:
        diarization = diarization_pipeline(tmp_path)
        return [
            (turn.start, turn.end, speaker)
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]
    finally:
        os.unlink(tmp_path)


def assign_speaker(
    turns: List[Tuple[float, float, str]],
    seg_start: float,
    seg_end: float,
) -> str:
    """Return the dominant speaker (most overlap) for a segment."""
    if not turns:
        return "SPEAKER_00"

    overlap: dict[str, float] = {}
    for t_start, t_end, speaker in turns:
        ov = max(0.0, min(seg_end, t_end) - max(seg_start, t_start))
        if ov > 0:
            overlap[speaker] = overlap.get(speaker, 0.0) + ov

    return max(overlap, key=overlap.get) if overlap else "SPEAKER_UNKNOWN"


# ─────────────────────────────────────────────────────────────────────────────
# Row processor
# ─────────────────────────────────────────────────────────────────────────────

def process_row(
    row_id: int,
    row: dict,
    asr_model,
    align_model,
    align_metadata,
    device: str,
    output_dir: str,
    diarization_pipeline=None,
    config: dict = None,
) -> List[Segment]:
    """
    Full pipeline for a single dataset row.

    Parameters
    ----------
    row_id                 : index in the dataset
    row                    : dataset row dict with 'audio' and 'transcription' keys
    asr_model              : loaded WhisperX model
    align_model            : loaded WhisperX alignment model
    align_metadata         : alignment model metadata
    device                 : 'cuda' or 'cpu'
    output_dir             : root directory for output audio clips
    diarization_pipeline   : optional pyannote pipeline (None = skip diarization)
    config                 : segmentation config dict (uses defaults if None)
    """
    if config is None:
        config = {}

    min_dur = config.get("min_duration", 2.0)
    max_dur = config.get("max_duration", 15.0)
    target_dur = config.get("target_duration", 7.0)
    min_silence_ms = config.get("min_silence_ms", 300.0)
    sample_rate = config.get("sample_rate", 16_000)
    language = config.get("language", "ar")

    audio_array = row["audio"]["array"].astype(np.float32)
    sr = row["audio"]["sampling_rate"]
    total_duration = len(audio_array) / sr

    # Resample once
    if sr != sample_rate:
        audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=sample_rate)
        sr = sample_rate

    segments: List[Segment] = []

    # ── Word-level alignment ──────────────────────────────────────────
    try:
        tokens = get_word_tokens(
            audio_array, sr, asr_model, align_model, align_metadata,
            device, target_sr=sample_rate, language=language,
        )
    except Exception as exc:
        logger.warning(f"Row {row_id}: alignment failed — {exc}")
        return segments

    if not tokens:
        logger.warning(f"Row {row_id}: no word tokens extracted, skipping.")
        return segments

    # ── Split points ──────────────────────────────────────────────────
    split_points = find_split_points(
        tokens,
        min_duration=min_dur,
        max_duration=max_dur,
        target_duration=target_dur,
        min_silence_ms=min_silence_ms,
    )

    # ── Speaker diarization ───────────────────────────────────────────
    speaker_turns: List[Tuple[float, float, str]] = []
    if diarization_pipeline is not None:
        try:
            speaker_turns = run_diarization(audio_array, sr, diarization_pipeline)
        except Exception as exc:
            logger.warning(f"Row {row_id}: diarization failed — {exc}")

    # ── Build + export segments ───────────────────────────────────────
    row_dir = Path(output_dir) / f"row_{row_id:05d}"
    row_dir.mkdir(parents=True, exist_ok=True)

    n_pairs = len(split_points) - 1
    for seg_id, (seg_start, seg_end) in enumerate(
        zip(split_points[:-1], split_points[1:])
    ):
        duration = round(seg_end - seg_start, 3)

        seg_tokens = tokens_in_range(tokens, seg_start, seg_end)
        seg_text = normalize_arabic(" ".join(t.word for t in seg_tokens))

        # Quality checks
        kept, discard_reason = True, ""
        if duration < min_dur:
            kept, discard_reason = False, f"too_short_{duration:.2f}s"
        elif duration > max_dur:
            kept, discard_reason = False, f"too_long_{duration:.2f}s"
        else:
            discard, reason = is_incomplete_utterance(
                seg_text, seg_start, seg_end, 0.0, total_duration
            )
            if discard:
                kept, discard_reason = False, reason

        speaker = assign_speaker(speaker_turns, seg_start, seg_end)

        audio_filename = f"row{row_id:05d}_seg{seg_id:03d}.wav"
        audio_path = str(row_dir / audio_filename)

        if kept:
            s = int(seg_start * sr)
            e = int(seg_end * sr)
            sf.write(audio_path, audio_array[s:e], sr, subtype="PCM_16")
        else:
            audio_path = ""

        segments.append(Segment(
            row_id=row_id,
            seg_id=seg_id,
            start=seg_start,
            end=seg_end,
            duration=duration,
            transcription=seg_text,
            audio_path=audio_path,
            speaker=speaker,
            kept=kept,
            discard_reason=discard_reason,
        ))

    return segments

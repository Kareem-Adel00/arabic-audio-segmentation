# Arabic Audio Segmentation — Technical Write-Up

**Task:** Split long-form Arabic podcast audio into natural 2–15 second clips with aligned transcriptions and speaker labels.  
**Dataset:** `HuggingPanda/Saudi_Podcasts_ASR`

---

## Approach

### Pipeline Overview

```
HuggingFace Dataset
       │
       ▼
WhisperX (large-v2)  ──►  Transcription + Forced Alignment  ──►  Word-level timestamps
       │
       ▼
Greedy Segmentation Engine
   ├── Sentence boundary detection (Arabic punctuation)
   ├── Inter-word pause detection (≥ 300 ms)
   └── Hard split at 15 s max
       │
       ▼
Edge-Case Filter  ──►  Discard incomplete boundary fragments
       │
       ▼
pyannote/speaker-diarization-3.1  ──►  Speaker label per segment
       │
       ▼
Export: .wav clips  +  segments_metadata.csv
```

### Why WhisperX?

The core challenge is that we need both accurate *split points* and *aligned sub-transcriptions*. A VAD-only approach (detect silences → split) would give us timestamps but not the matching text. WhisperX solves this in one step: it runs Whisper transcription and then performs **forced alignment** (via a language-specific `wav2vec2` model), producing a start/end timestamp for every single word. This means:

- Split points are placed precisely between words, never inside them.
- The transcription for each segment is extracted automatically by collecting all words whose midpoint falls within the segment's time range.

The `large-v2` model was selected for the best Arabic dialect support. The pipeline defaults to `medium` automatically if VRAM is insufficient.

### Segmentation Algorithm

A **greedy left-to-right** scan over the word token list:

1. Accumulate words into a growing segment.
2. At each word, evaluate whether to split based on:
   - **Hard limit:** current duration ≥ 15 s → force split immediately.
   - **Sentence boundary:** word ends with Arabic punctuation (`.`, `؟`, `،`, `؛`, `!`) *and* current duration ≥ 80% of the 7 s target.
   - **Acoustic pause:** gap to next word ≥ 300 ms *and* current duration ≥ 80% of target.
3. The exact cut is placed at the **midpoint** of the inter-word gap — not at a word edge — to avoid clipping audio on either side.

### Edge-Case Handling

Source clips are sometimes already truncated mid-sentence. The filter discards segments that:

- Have ≤ 2 words at the very start or end of a source clip (likely truncated).
- Start with a bare Arabic connector (`و`, `ف`, `ثم`, `لكن`, `أو`, `بل`) at the clip boundary with < 5 words total — a reliable signal of a mid-sentence cut.
- Have an empty transcription.

Discarded segments are logged in the CSV with a reason field but are not saved to disk.

### Speaker Diarization (Bonus)

`pyannote/speaker-diarization-3.1` runs on each source clip. Each output segment is assigned the **dominant speaker** — the speaker with the greatest temporal overlap within that segment's time range. Labels are anonymous (`SPEAKER_00`, `SPEAKER_01`, etc.).

---

## Decisions & Trade-offs

| Decision | Reason | Trade-off |
|---|---|---|
| WhisperX over silence-only splitting | Word-level timestamps enable automatic transcription extraction | Slower; GPU recommended for `large-v2` |
| `large-v2` Whisper | Best coverage of Arabic and Saudi dialect | ~10 GB VRAM; auto-falls-back to `medium` |
| Greedy segmentation (not dynamic programming) | Simple, fast, interpretable; easy to tune | Doesn't globally optimise length distribution |
| 300 ms minimum pause threshold | Matches typical human breath-pause length; avoids splitting rapid speech | May miss splits in long continuous speech with no pauses |
| Discard boundary fragments (not keep short ones) | Incomplete utterances degrade downstream ASR model training | Small amount of total audio is lost |
| Per-clip diarization (not global) | Simpler; no cross-clip speaker embedding needed | Same real speaker may get different labels across clips |

---

## Results

**Confidence level: Medium-High.**

- Word-level alignment with WhisperX on Arabic (MSA and Saudi dialect) is generally reliable, with timestamp errors in the ±100–200 ms range in clean audio.
- The greedy splitter respects sentence boundaries wherever the dataset transcription includes punctuation.
- Hard constraints (2 s / 15 s) are enforced programmatically — zero out-of-range segments appear in the final output.
- Diarization quality depends on audio SNR and speaker overlap; labels are consistent within a clip but not across clips.

**Known Limitations:**

- WhisperX forced alignment may degrade on noisy audio or heavy dialectal code-switching.
- Segments in the 2–3 s range contain only 3–6 words; some may feel thin even if technically valid.
- No global speaker clustering: `SPEAKER_00` in clip A and `SPEAKER_00` in clip B are not guaranteed to be the same person.
- Unpunctuated transcriptions reduce sentence-boundary detection precision; the algorithm falls back to pause-only splitting in those cases.

---

## Ideas Not Pursued

**Global speaker clustering** — Running a speaker embedding model (e.g. `speechbrain/spkrec-ecapa-voxceleb`) across all clips and clustering embeddings globally would produce consistent speaker IDs over the entire dataset. This is the highest-impact improvement left on the table.

**Dynamic programming segmentation** — A DP formulation with a cost function penalising deviation from target duration, non-boundary cuts, and short segments simultaneously would produce a more uniform length distribution.

**Confidence-based filtering** — WhisperX returns per-word confidence scores. Segments with low average confidence could be flagged for human review instead of being silently included.

**Arabic punctuation restoration** — Not all podcast transcriptions include full punctuation. A pre-processing step with a fine-tuned Arabic punctuation restoration model (e.g. based on `CAMeL-Lab/bert-base-arabic-camelbert-da`) would improve sentence-boundary detection in unpunctuated source text.

**Streaming / batched GPU inference** — The current pipeline processes one row at a time. Batching multiple audio clips through WhisperX would significantly reduce total GPU time on the full 1,000-row dataset.

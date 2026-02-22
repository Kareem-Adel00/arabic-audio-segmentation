# 🎙️ Arabic Audio Segmentation Pipeline

> Automatically split long-form Arabic podcast audio into clean, natural-sounding clips with word-aligned transcriptions.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2BCUDA-red)
![WhisperX](https://img.shields.io/badge/WhisperX-3.8-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Project Overview

This project was built as a take-home AI engineering task. The goal is to process a dataset of Arabic podcast recordings and segment each audio clip into shorter, natural-sounding chunks between **2 and 15 seconds**, each with a matching transcription.

**Dataset:** [`HuggingPanda/Saudi_Podcasts_ASR`](https://huggingface.co/datasets/HuggingPanda/Saudi_Podcasts_ASR)  
~1,009 rows · Each row contains a long Arabic audio clip + transcription

---

## ✅ Final Results (Full Dataset — 1,009 rows)

| Metric | Value |
|---|---|
| Total rows processed | 1,009 / 1,009 ✅ |
| Total segments generated | 5,473 |
| ✅ Kept | **4,533 (82.8%)** |
| ❌ Discarded | 940 (17.2%) |
| Duration range | 2.0s – 15.0s |
| Mean duration | 8.53s |
| Median duration | 8.06s |
| Total audio output | ~1.15 GB |
| Segments outside [2s, 15s] | **0** ✅ |

---

## 🏗️ Pipeline Architecture

```
HuggingFace Dataset (Saudi_Podcasts_ASR)
            │
            ▼
    Silero VAD (Voice Activity Detection)
            │
            ▼
    WhisperX medium (Arabic Transcription)
            │
            ▼
    Forced Alignment (wav2vec2-arabic)
    → Word-level timestamps
            │
            ▼
    Greedy Segmentation Engine
    ├── Sentence boundary detection (Arabic punctuation)
    ├── Inter-word pause detection (≥ 300ms)
    └── Hard split at 15s max
            │
            ▼
    Quality Filter
    ├── Discard: duration < 2s
    ├── Discard: duration > 15s
    └── Discard: too_few_words_at_boundary
            │
            ▼
    Export: .wav clips + segments_metadata.csv
```

---

## 🤔 Why These Tools?

### WhisperX — not vanilla Whisper
Standard Whisper gives segment-level timestamps only. **WhisperX adds forced alignment**, giving precise start/end times for every single word. This is critical for two reasons:
- We can cut audio exactly *between* words, never mid-word
- We can extract the matching transcription for each segment automatically by checking which words fall within its time range

### `medium` model — not `large-v2`
`large-v2` requires ~10GB VRAM. This project was developed on an RTX 3060 with 6GB VRAM, so `medium` was the only practical choice. It handles Arabic and Saudi dialect well enough for segmentation purposes.

### Silero VAD — not pyannote VAD
WhisperX supports both. During development, `pyannote VAD` caused a breaking API incompatibility between `pyannote.audio 3.1.0` and `PyTorch 2.6` (the `Inference.__init__()` signature changed). Silero VAD is lighter, requires no HuggingFace authentication, and works reliably across PyTorch versions.

### Greedy segmentation — not dynamic programming
A DP approach could globally optimize segment length distribution, but a greedy left-to-right scan is simpler to debug, fast enough for this dataset, and easily tunable via config parameters.

---

## ⚠️ Challenges Faced & How I Solved Them

This project involved several real-world dependency conflicts that required debugging across library versions.

### 1. whisperx silently replaced CUDA torch with CPU torch
**Problem:** `pip install -r requirements.txt` replaced `torch 2.6+cu124` with `torch 2.8+cpu` because whisperx pins `torch~=2.8.0`.  
**Fix:** Reinstalled torch with `--force-reinstall --no-deps` to keep CUDA support without letting whisperx override it.

### 2. PyTorch 2.6 changed `torch.load()` default — broke pyannote model loading
**Problem:** PyTorch 2.6 changed the default of `weights_only` from `False` to `True`. This broke loading of older pyannote checkpoints that contain omegaconf objects not on the safe list.  
**Fix:** Monkey-patched `torch.load` at startup to force `weights_only=False` for trusted local checkpoints.

### 3. `np.NaN` removed in NumPy 2.0
**Problem:** `pyannote.audio 3.1.0` uses `np.NaN` which was removed in NumPy 2.0, causing an `AttributeError` on import.  
**Fix:** Patched the installed `inference.py` to replace `np.NaN` → `np.nan`.

### 4. pyannote VAD `Inference` API mismatch
**Problem:** whisperx passed a `token` argument to `pyannote.audio 3.1.0`'s `Inference` class, which no longer accepts it in this version.  
**Fix:** Switched the VAD backend to **Silero** via `vad_method="silero"`.

### 5. `datasets 4.x` dropped built-in audio decoding
**Problem:** The latest `datasets` library removed built-in audio decoding and requires `torchcodec`, which depends on FFmpeg DLLs not present on Windows by default.  
**Fix:** Pinned `datasets<4.0.0` which uses `soundfile` for audio — no FFmpeg required.

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/Kareem-Adel00/arabic-audio-segmentation.git
cd arabic-audio-segmentation
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
```

### 3. Install PyTorch with CUDA
```bash
# For CUDA 12.4 (RTX 30xx / 40xx)
pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124

# CPU only
# pip install torch torchaudio
```

### 4. Install dependencies
```bash
pip install -r requirements.txt

# Re-pin torch after requirements (whisperx overrides it)
pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124 --force-reinstall --no-deps
```

### 5. Run
```bash
# Quick test (10 rows)
python run.py --max-rows 10

# Full dataset
python run.py
```

---

## 📁 Project Structure

```
arabic-audio-segmentation/
├── run.py                          # CLI entry point
├── requirements.txt
├── src/
│   ├── config.py                   # All tunable parameters
│   └── pipeline.py                 # Core pipeline logic
├── notebooks/
│   └── segmentation_notebook.ipynb
├── docs/
│   └── writeup.md
└── outputs/                        # Git-ignored — generated at runtime
    ├── segments/
    │   └── row_00000/
    │       ├── row00000_seg000.wav
    │       └── ...
    ├── segments_metadata.csv
    └── segments_metadata_kept_only.csv
```

---

## 📊 Output Format

`outputs/segments_metadata_kept_only.csv`:

| audio_path | transcription | duration | start_time | end_time | source_row_id |
|---|---|---|---|---|---|
| outputs/segments/row_00000/row00000_seg001.wav | وكانت هذه المرحلة من أصعب... | 4.23 | 2.15 | 6.38 | 0 |

---

## ⚙️ Configuration

All parameters in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `whisper_model` | `medium` | WhisperX model size |
| `min_duration` | `2.0s` | Discard shorter segments |
| `max_duration` | `15.0s` | Hard split if exceeded |
| `min_silence_ms` | `300ms` | Min pause to split on |
| `language` | `ar` | Audio language code |

---

## 🔮 Future Improvements

- **Speaker diarization** using pyannote (requires HuggingFace token)
- **Dynamic programming segmentation** for globally optimal length distribution
- **Arabic punctuation restoration** before alignment to improve sentence boundary detection
- **Batched inference** for faster GPU utilization

---

## 👤 Author

**Kareem Adel**  
[GitHub](https://github.com/Kareem-Adel00)

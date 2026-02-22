"""
run.py — Command-line entry point for the segmentation pipeline.

Usage examples
--------------
# Full run (all rows, GPU):
    python run.py

# Quick smoke-test (first 10 rows only):
    python run.py --max-rows 10

# CPU-only, smaller model:
    python run.py --device cpu --model medium

# Skip diarization:
    python run.py --no-diarization
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm

# Fix for PyTorch 2.6 weights_only default change
# Patch torch.load to work with older pyannote checkpoints on PyTorch 2.6
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False  # force override
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ── Local imports ─────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from src.config import CONFIG
from src.pipeline import process_row, Segment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Arabic podcast audio segmentation")
    p.add_argument("--max-rows", type=int, default=None,
                   help="Process only the first N rows (default: all)")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None,
                   help="Compute device (default: auto-detect)")
    p.add_argument("--model", default=None,
                   help="WhisperX model size (default: from config)")
    p.add_argument("--output-dir", default=None,
                   help="Output directory for audio clips")
    p.add_argument("--csv", default=None,
                   help="Output CSV path")
    p.add_argument("--no-diarization", action="store_true",
                   help="Skip speaker diarization even if HF token is set")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────

def load_models(device: str, model_name: str, language: str):
    import whisperx

    compute_type = "float16" if device == "cuda" else "int8"
    logger.info(f"Loading WhisperX '{model_name}' on {device} ({compute_type})...")
    asr_model = whisperx.load_model(
        model_name, device, compute_type=compute_type, language=language,
        vad_method="silero"
    )

    logger.info("Loading alignment model for Arabic...")
    align_model, align_metadata = whisperx.load_align_model(
        language_code=language, device=device
    )

    return asr_model, align_model, align_metadata


def load_diarization_pipeline(hf_token: str, device: str):
    from pyannote.audio import Pipeline

    logger.info("Loading pyannote diarization pipeline...")
    pipe = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    if device == "cuda":
        pipe = pipe.to(torch.device("cuda"))
    return pipe


# ─────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────

def segments_to_dataframe(all_segments: list[Segment]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "audio_path":     s.audio_path,
            "transcription":  s.transcription,
            "duration":       s.duration,
            "speaker":        s.speaker,
            "start_time":     s.start,
            "end_time":       s.end,
            "source_row_id":  s.row_id,
            "segment_id":     s.seg_id,
            "kept":           s.kept,
            "discard_reason": s.discard_reason,
        }
        for s in all_segments
    ])


def print_summary(df: pd.DataFrame) -> None:
    if len(df) == 0 or "kept" not in df.columns:
        print("No segments were generated.")
        return
    kept = df[df["kept"]]
    disc = df[~df["kept"]]
    print("\n" + "=" * 55)
    print("  PIPELINE SUMMARY")
    print("=" * 55)
    print(f"  Total segments generated : {len(df)}")
    print(f"  ✅  Kept                 : {len(kept)}")
    print(f"  ❌  Discarded            : {len(disc)}")
    if len(df):
        print(f"  Discard rate            : {len(disc)/len(df)*100:.1f}%")
    if len(kept):
        d = kept["duration"]
        print(f"\n  Duration stats (kept segments):")
        print(f"    min={d.min():.2f}s  mean={d.mean():.2f}s  "
              f"median={d.median():.2f}s  max={d.max():.2f}s")
        print(f"    Unique speakers : {kept['speaker'].nunique()}")
    if len(disc):
        print(f"\n  Discard reasons:")
        for reason, cnt in Counter(disc["discard_reason"]).most_common():
            print(f"    {reason:<42} : {cnt}")
    out_of_range = kept[
        (kept["duration"] < 2.0) | (kept["duration"] > 15.0)
    ] if len(kept) else kept
    print(f"\n  Segments outside [2s, 15s]: {len(out_of_range)}  ← should be 0")
    print("=" * 55 + "\n")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Merge CLI overrides into config
    cfg = dict(CONFIG)
    if args.device:
        cfg["_device_override"] = args.device
    if args.model:
        cfg["whisper_model"] = args.model
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.csv:
        cfg["csv_path"] = args.csv

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Prepare output directory
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["csv_path"]).parent.mkdir(parents=True, exist_ok=True)

    # Load models
    asr_model, align_model, align_metadata = load_models(
        device, cfg["whisper_model"], cfg["language"]
    )

    # Diarization (optional)
    diarization_pipeline = None
    use_diarization = (
        not args.no_diarization
        and cfg.get("hf_token")
        and cfg["hf_token"] != "YOUR_HF_TOKEN_HERE"
    )
    if use_diarization:
        try:
            diarization_pipeline = load_diarization_pipeline(cfg["hf_token"], device)
            logger.info("Speaker diarization ENABLED.")
        except Exception as exc:
            logger.warning(f"Could not load diarization pipeline: {exc}. Skipping.")
    else:
        logger.info("Speaker diarization DISABLED.")

    # Load dataset
    logger.info(f"Loading dataset '{cfg['dataset_name']}'...")
    dataset = load_dataset(
        cfg["dataset_name"], split=cfg["dataset_split"], trust_remote_code=True
    )
    n_rows = len(dataset) if args.max_rows is None else min(args.max_rows, len(dataset))
    logger.info(f"Processing {n_rows} / {len(dataset)} rows.")

    # Main loop
    all_segments: list[Segment] = []
    failed_rows: list[int] = []

    for row_id in tqdm(range(n_rows), desc="Segmenting", unit="row"):
        try:
            segs = process_row(
                row_id=row_id,
                row=dataset[row_id],
                asr_model=asr_model,
                align_model=align_model,
                align_metadata=align_metadata,
                device=device,
                output_dir=cfg["output_dir"],
                diarization_pipeline=diarization_pipeline,
                config=cfg,
            )
            all_segments.extend(segs)
        except Exception as exc:
            logger.error(f"Row {row_id} failed: {exc}")
            failed_rows.append(row_id)

    # Export
    df = segments_to_dataframe(all_segments)
    df.to_csv(cfg["csv_path"], index=False, encoding="utf-8-sig")
    logger.info(f"Full metadata saved → {cfg['csv_path']}")

    clean_path = cfg["csv_path"].replace(".csv", "_kept_only.csv")
    if "kept" in df.columns and df["kept"].any():
        df[df["kept"]].drop(columns=["kept", "discard_reason"]).to_csv(
        clean_path, index=False, encoding="utf-8-sig"
        )
        logger.info(f"Clean metadata saved → {clean_path}")
    else:
        logger.warning("No kept segments to save in clean CSV.")
        logger.info(f"Clean metadata saved → {clean_path}")

    if failed_rows:
        logger.warning(f"Failed rows ({len(failed_rows)}): {failed_rows}")

    print_summary(df)


if __name__ == "__main__":
    main()

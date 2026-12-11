"""Export an evaluation run and its WorldSpeech audio to a typed Parquet file."""

import argparse
import csv
import io
import math
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import yaml

if __package__:
    from .dataset import load_samples
else:
    from dataset import load_samples


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/eval_config.yaml"
DEFAULT_OUTPUT = "data/worldspeech_en_1000_prepared.parquet"
TARGET_SAMPLE_RATE = 16000

SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("language", pa.string()),
        pa.field(
            "audio",
            pa.struct(
                [
                    pa.field("bytes", pa.binary()),
                    pa.field("path", pa.string()),
                ]
            ),
        ),
        pa.field("groundtruth_transcript", pa.string()),
        pa.field("groundtruth_transcript_normalized", pa.string()),
        pa.field("prediction_baseline", pa.string()),
        pa.field("prediction_entity_context", pa.string()),
        pa.field("entities_spacy_reference", pa.string()),
        pa.field("wer_baseline", pa.float64()),
        pa.field("wer_entity_context", pa.float64()),
        pa.field("audio_quality_dnsmos_ovr", pa.float64()),
        pa.field("duration_sec", pa.float64()),
    ]
)


def _resolve_path(path: str) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else REPO_ROOT / resolved


def _read_predictions(path: Path) -> Dict[str, Dict[str, str]]:
    required_columns = {
        "wav_path",
        "label",
        "entities",
        "pred_without_context",
        "wer_without_context",
        "pred_with_context",
        "wer_with_context",
    }
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain columns {sorted(required_columns)}")
        predictions_by_id = {}
        for row in reader:
            sample_id = row["wav_path"]
            if not sample_id or sample_id in predictions_by_id:
                raise ValueError(f"Missing or duplicate prediction ID: {sample_id!r}")
            predictions_by_id[sample_id] = row
    return predictions_by_id


def _wav_bytes(audio: np.ndarray, sample_id: str) -> bytes:
    if audio.ndim != 1:
        raise ValueError(f"Sample {sample_id} is not mono audio")
    wav_buffer = io.BytesIO()
    sf.write(
        wav_buffer,
        audio,
        TARGET_SAMPLE_RATE,
        format="WAV",
        subtype="PCM_16",
    )
    return wav_buffer.getvalue()


def _export(config_path: Path, output_path: Path) -> None:
    os.chdir(REPO_ROOT)
    with config_path.open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration file {config_path} must contain a YAML mapping")

    samples = load_samples(cfg)
    predictions_path = _resolve_path(cfg["output"]["predictions_csv"])
    predictions_by_id = _read_predictions(predictions_path)
    sample_ids = {sample["id"] for sample in samples}
    if sample_ids != set(predictions_by_id):
        raise ValueError(
            "Prediction IDs do not match the evaluation samples "
            f"(samples={len(sample_ids)}, predictions={len(predictions_by_id)})"
        )

    rows = []
    for sample in samples:
        if sample["sampling_rate"] != TARGET_SAMPLE_RATE:
            raise ValueError(f"Sample {sample['id']} is not at 16 kHz")
        audio = np.asarray(sample["audio"], dtype=np.float32)
        quality = float(sample["quality"])
        duration = float(sample["duration"])
        if not math.isfinite(quality) or not math.isfinite(duration):
            raise ValueError(f"Sample {sample['id']} has invalid quality or duration")

        prediction = predictions_by_id[sample["id"]]
        rows.append(
            {
                "id": sample["id"],
                "language": cfg["dataset"]["subset"],
                "audio": {
                    "bytes": _wav_bytes(audio, sample["id"]),
                    "path": f"{sample['id']}.wav",
                },
                "groundtruth_transcript": sample["reference"],
                "groundtruth_transcript_normalized": prediction["label"],
                "prediction_baseline": prediction["pred_without_context"],
                "prediction_entity_context": prediction["pred_with_context"],
                "entities_spacy_reference": prediction["entities"] or "",
                "wer_baseline": float(prediction["wer_without_context"]),
                "wer_entity_context": float(prediction["wer_with_context"]),
                "audio_quality_dnsmos_ovr": quality,
                "duration_sec": duration,
            }
        )

    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)
    exported = pq.read_table(output_path)
    if exported.num_rows != len(samples) or exported.schema != SCHEMA:
        raise ValueError(
            f"Parquet verification failed: rows={exported.num_rows}, "
            f"schema={exported.schema}"
        )

    non_empty_entities = sum(bool(row["entities_spacy_reference"]) for row in rows)
    preview = dict(rows[0])
    preview["audio"] = {
        "path": preview["audio"]["path"],
        "bytes": f"<{len(preview['audio']['bytes'])} bytes omitted>",
    }
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Rows: {exported.num_rows}")
    print(f"Columns: {exported.column_names}")
    print(f"File size: {size_mb:.2f} MB")
    print(f"Non-empty entities_spacy_reference: {non_empty_entities}")
    print(f"Sample row preview (audio bytes omitted): {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to YAML config")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output Parquet path",
    )
    args = parser.parse_args()
    _export(_resolve_path(args.config), _resolve_path(args.output))


if __name__ == "__main__":
    main()

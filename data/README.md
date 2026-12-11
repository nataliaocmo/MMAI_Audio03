# WorldSpeech evaluation data

## Provenance

The source is [`disco-eth/WorldSpeech`](https://huggingface.co/datasets/disco-eth/WorldSpeech),
subset `en_us`, test split. The dataset is licensed under CC BY-NC 4.0; retain
attribution and observe its non-commercial terms. Exported audio is mono,
resampled to 16 kHz, and stored as PCM-16 WAV bytes.

## Selection procedure

Rows are filtered for a non-empty `human_transcript`, `dnsmos_ovr >= 3.0`, and
duration from 3 through 15 seconds inclusive. Applied to the `en_us` test split,
these filters yield 2,894 valid samples. `worldspeech_en_1000_prepared.parquet`
is a reproducible seeded random subset for fast iteration: the first 1,000
passing items after the seed-42 streaming shuffle are frozen in
`data/sample_ids.json`. The separate `configs/eval_config_full.yaml` evaluates
the entire 2,894-item filtered pool; its sample IDs are in
`data/sample_ids_full.json`. Comparing these runs supports a
statistical-stability check without changing the frozen 1,000-sample results.

## Column glossary

| Column | Type | Definition |
|---|---|---|
| `id` | string | WorldSpeech `segment_id` identifying the source clip. |
| `language` | string | Language/subset code, e.g. `en_us`. |
| `audio` | struct `{bytes: binary, path: string}` | Mono 16 kHz PCM-16 WAV; `path` is `<id>.wav`. |
| `groundtruth_transcript` | string | Raw, cased and punctuated `human_transcript` from WorldSpeech. |
| `groundtruth_transcript_normalized` | string | Lowercase normalized reference from `predictions.csv`, used for WER computation. |
| `prediction_baseline` | string | Normalized Qwen3-ASR prediction without entity context. |
| `prediction_entity_context` | string | Normalized Qwen3-ASR prediction with spaCy entity pre-conditioning. |
| `entities_spacy_reference` | string | spaCy NER entities extracted from the raw ground-truth transcript; `""` means none were found (present in 759/1,000 rows of the frozen subset). |
| `wer_baseline` | float64 | Per-row WER for the baseline prediction against the normalized reference. |
| `wer_entity_context` | float64 | Per-row WER for the entity-context prediction against the normalized reference. |
| `audio_quality_dnsmos_ovr` | float64 | Microsoft DNSMOS overall **perceptual waveform audio quality** score on a 1–5 scale, independent of transcripts; this is **not WER**. |
| `duration_sec` | float64 | Clip duration in seconds. |

`src/export_parquet.py` joins each dataset sample to the corresponding run's
`predictions.csv` by ID. It writes Parquet through PyArrow and encodes audio
with SoundFile, avoiding the `torchcodec` dependency of the `datasets.Audio`
export path on CUDA 12.6 pods. The default export is the 1,000-item Parquet;
pass `--config configs/eval_config_full.yaml --output
data/worldspeech_en_full_prepared.parquet` to export the full-filtered run.

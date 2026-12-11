# Prepared evaluation dataset: `worldspeech_en_1000_prepared.parquet`

## Source

- Dataset: [`disco-eth/WorldSpeech`](https://huggingface.co/datasets/disco-eth/WorldSpeech)
  (DISCO group, ETH Zürich; arXiv 2605.09167; NeurIPS 2026)
- Subset: `en_us` (US House floor debates), **test split**
- Audio: 24 kHz source, resampled to mono 16 kHz on export
- License: CC BY-NC 4.0 (per dataset card; non-commercial use, attribution required)

## How the 1,000 items were selected

The 1,000 items are **not** the result of filtering leaving exactly 1,000 rows.
Selection was a two-stage process:

1. **Filter** the full `en_us` test split (transcript present, DNSMOS-ovr ≥ 3.0,
   duration 3–15 s) → **~7,949 candidate rows**.
2. **Sample** 1,000 items from that pool with a seeded shuffle
   (`seed = 42`, streaming shuffle buffer 10,000; first 1,000 passing rows taken).

The selected IDs are frozen in `data/sample_ids.json` so that every later run
(baseline evaluation, entity pre-conditioning, finetuning comparison) uses
**exactly the same items**. The export script validates this manifest and fails
if the loaded samples or prediction rows deviate from it.

## Column dictionary

| Column | Type | Meaning |
|---|---|---|
| `id` | string | WorldSpeech `segment_id` of the source row |
| `language` | string | Constant `en_us` |
| `audio` | audio | Mono waveform, 16 kHz, float32 |
| `groundtruth_transcript` | string | Human reference transcript (`human_transcript`), **cased and punctuated as published** |
| `groundtruth_transcript_normalized` | string | Reference after Lab-6 normalization (lowercase, punctuation removed, whitespace collapsed) — this is the text the WER is computed against |
| `prediction_baseline` | string | Qwen3-ASR-1.7B output **without** entity context (Lab-6 normalized) |
| `prediction_entity_context` | string | Qwen3-ASR-1.7B output **with** entity pre-conditioning prompt (Lab-6 normalized) |
| `entities_spacy_reference` | string | Named entities extracted with spaCy (`en_core_web_sm`) from `groundtruth_transcript`, comma-separated, source order, unique. **Empty = spaCy found no person/location/organization in this transcript** (241 of 1,000 rows) |
| `wer_baseline` | float32 | Word error rate of `prediction_baseline` vs. `groundtruth_transcript_normalized` |
| `wer_entity_context` | float32 | Word error rate of `prediction_entity_context` vs. `groundtruth_transcript_normalized` |
| `audio_quality_dnsmos_ovr` | float32 | DNSMOS "overall" perceptual **audio quality** score, 1–5 scale (Microsoft DNS Challenge estimator), computed from the waveform only. **This is not WER** — it measures signal quality (noise/clarity), independent of any transcript. All rows ≥ 3.0 by filter |
| `duration_sec` | float32 | Audio duration in seconds (3–15 s by filter) |

## Notes

- `prediction_*` and `groundtruth_transcript_normalized` are Lab-6 normalized
  (lowercase, punctuation removed) because that is the comparison basis for
  WER; `groundtruth_transcript` is the raw published text (cased, punctuated)
  and is the basis for the spaCy NER extraction.
- Reproducibility: seed 42; frozen ID manifest `data/sample_ids.json`;
  export code `src/export_parquet.py`; baseline results
  `results/step2_baseline/baseline_en_qwen3_asr/`.

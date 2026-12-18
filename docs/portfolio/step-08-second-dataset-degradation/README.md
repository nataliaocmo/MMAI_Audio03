# Step 8 — Second dataset: measure degradation on other data

## Requirement
Use the second dataset for measuring degradation of the model performance on other data.

## Status
⏳ Pending.

## Suggested dataset (from Step 1 review)
- **FLEURS** (google/fleurs, e.g. en_us) is a good candidate for domain-shift/degradation check:
  - not in Granite Speech training data (per review)
  - clean, multilingual
  - limitation: transcripts are lowercase/unpunctuated (note in report)

Alternative depending on course guidance: MLS/VoxPopuli/Common Voice/GigaSpeech/EuroSpeech (see docs/data_review.md).

## What to do
1. Pick the second dataset and document the reason (domain shift, license, transcript style).
2. Create a config (same metric/normalization) for baseline and fine-tuned model.
3. Evaluate **before fine-tuning** (baseline model) on the second dataset.
4. Evaluate **after fine-tuning** (fine-tuned/merged model) on the same second-dataset manifest.
5. Report degradation/change relative to WorldSpeech results.

## Suggested output layout
- configs/eval_<second_dataset>_baseline.yaml
- configs/eval_<second_dataset>_finetuned.yaml
- data/sample_ids_<second_dataset>.json
- 
esults/step8_degradation/<dataset>_baseline/...
- 
esults/step8_degradation/<dataset>_finetuned/...

## Important
- Keep metric/normalization consistent with Lab6 (src/metrics.py).
- Document transcript-format differences (casing/punctuation) because they affect WER/CER comparability.

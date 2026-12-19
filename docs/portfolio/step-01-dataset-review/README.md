# Step 1 — Review existing multilingual datasets for ASR (and TTS)

## Requirement
Review existing multilingual datasets for ASR (and TTS), e.g. MLS and VoxPopuli.

## Status
✅ Done.

## What was done
- Compared candidate datasets for ASR/TTS suitability, transcript quality, language coverage, metadata, licenses, and entity density.
- Selected **WorldSpeech** (disco-eth/WorldSpeech, en_us) as the primary evaluation dataset because it provides cased/punctuated human transcripts (needed for NER) and per-row quality metadata (DNSMOS, duration, etc.), enabling reproducible filtering before audio download.
- Kept MLS/VoxPopuli/FLEURS/Common Voice/etc. as comparison/context datasets.

## Evidence
- Main report: docs/data_review.md
- Metadata scan script: scripts/scan_metadata.py
- Exploration notebook: 
otebooks/01_worldspeech.eda.ipynb

## Decision carried forward
- Dataset: disco-eth/WorldSpeech
- Subset/split used for baseline: en_us / 	est
- Filters: non-empty human_transcript, dnsmos_ovr >= 3.0, duration 3–15s
- Frozen manifests: data/sample_ids.json (1k), data/sample_ids_full.json (2,894)

## Open / next
- Step 8 still requires a **second dataset** for degradation measurement (candidate noted in data review: FLEURS).

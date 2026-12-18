# Step 4 — Named Entity Recognition on text data

## Requirement
Use spaCy or a similar framework to perform Named Entity Recognition on the text data.

## Status
✅ Done (integrated into evaluation pipeline).

## What was done
- Used **spaCy** for NER over transcript text.
- Model loading is implemented in src/model.py:
  - prefers en_core_web_trf
  - fallback: en_core_web_sm
- Entity extraction is implemented in src/model.py (extract_entities): unique entities in source order, comma-separated; returns None when no entities are found.

## How it is used
- In baseline evaluation (src/evaluate.py), entities are extracted from the reference transcript and:
  - stored in the entities column of predictions.csv
  - passed as ASR context prompt for the "with context" condition

## Evidence
- Code: src/model.py
- Usage: src/evaluate.py
- Outputs containing entities: 
esults/step2_baseline/baseline_en_qwen3_asr/predictions.csv (entities column)

## Notes / limitation
- Current NER is run on **reference transcripts** (oracle). This is intentional for controlled evaluation but not a deployable inference setup.
- For a non-oracle setup, NER would need to come from a hypothesis/side channel; that can be discussed as future work.

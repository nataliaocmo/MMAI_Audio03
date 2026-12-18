# Step 5 — Evaluate ALM with entity pre-conditioning

## Requirement
Evaluate the ALM on the same test data, preconditioned on the extracted entities.

## Status
✅ Done (EN, oracle entity pre-conditioning).

## What was done
- For each sample, ran two conditions with the same model and same audio:
  1. **No context** (prompt=None)
  2. **With context** (prompt="Entity1, Entity2, ...") where entities are extracted by spaCy from the reference transcript
- Used the same frozen manifests and Lab6+jiwer metric for both conditions.

## Results (EN)
Source: metrics summaries in 
esults/step2_baseline/.

| Scope | N | WER no ctx | WER +ctx | CER no ctx | CER +ctx |
|---|---:|---:|---:|---:|---:|
| Frozen 1k | 1000 | 12.70% | 12.32% | 8.12% | 7.85% |
| Full filtered test pool | 2894 | 13.37% | 13.05% | 8.85% | 8.65% |

## Evidence
- Evaluator: src/evaluate.py
- Model/prompting: src/model.py (pply_transcription_request(..., prompt=..., language=...))
- Metrics: src/metrics.py
- Results: 
esults/step2_baseline/baseline_en_qwen3_asr/metrics_summary.json, 
esults/step2_baseline/baseline_en_qwen3_asr_full/metrics_summary.json
- Report: docs/evaluation_reports.md

## Important caveat
- Context is **oracle** (entities come from reference text). This measures potential benefit of entity pre-conditioning, not real-world NER quality.

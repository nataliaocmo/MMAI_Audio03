# Step 7 — Analyze differences pre/post training (with/without named entities)

## Requirement
Analyze the differences in evaluation pre-/post training with and without named entities.

## Status
⏳ Pending (depends on Step 6 training + evaluation outputs).

## What to compare (same contract)
Use the same frozen test manifests and same metric (Lab6 + jiwer WER/CER):

| Condition | Pre-training (baseline) | Post-training (fine-tuned) |
|---|---|---|
| No context | 
esults/step2_baseline/baseline_en_qwen3_asr*/metrics_summary.json -> without_context | 
esults/finetune/finetuned_en_qwen3_asr*/metrics_summary.json -> without_context |
| With oracle entity context | baseline with_context | fine-tuned with_context |

## Recommended analysis
1. **Overall deltas**: WER/CER change pre->post for both conditions (1k and full).
2. **Context gain**: (
o_context - with_context) before vs after fine-tuning.
3. **Entity-bearing subset**: use entities column in predictions CSV; compare samples with vs without entities.
4. **Per-sample transitions**: improved/degraded/unchanged counts (reuse/adapt scripts/analyze_errors.py).
5. **Error categories**: person/place/org name errors, formatting/punctuation artifacts after normalization, regressions caused by over-conditioning.
6. **Qualitative examples**: a small table of representative utterances (reference, pred no-ctx, pred+ctx, before/after).

## Commands (after Step 6 outputs exist)
`ash
# baseline already exists
python scripts/analyze_errors.py

# TODO: run/adapt analysis for fine-tuned predictions, e.g.
# python scripts/analyze_errors.py --input results/finetune/finetuned_en_qwen3_asr/predictions.csv --output results/finetune/error_analysis_finetuned.json
# (script currently uses fixed paths; update/extend it when Step 6 results are available)
`

## Deliverable to add
- A short report section/table in docs/evaluation_reports.md (or a new report) summarizing pre/post gains and entity-specific effects.

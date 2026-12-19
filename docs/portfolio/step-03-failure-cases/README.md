# Step 3 — Identify failure cases (names, places, etc.)

## Requirement
Identify failure cases, especially those related to names of people, places and so on.

## Status
✅ Done (for EN baseline).

## What was done
- Analyzed per-sample baseline predictions (predictions.csv) for the 1k EN run.
- Quantified where entity context helped/hurt and inspected entity-related failures.
- Used oracle named entities (from reference) as the context signal to isolate entity-name errors.

## Key findings (1k EN baseline)
Source: 
esults/step2_baseline/error_analysis.json and docs/evaluation_reports.md.

- Overall (N=1000): 88 improved, 45 degraded, 867 unchanged (paired WER delta mean -0.00386).
- Samples with detected entities (N=759): 88 improved, 45 degraded, 626 unchanged; delta mean -0.00508.
- Samples without detected entities (N=241): unchanged (as expected).
- Context effect is concentrated in entity-bearing utterances; it helps some name/entity cases but can also introduce small degradations.

## Evidence
- Analysis script: scripts/analyze_errors.py
- Analysis output: 
esults/step2_baseline/error_analysis.json
- Per-sample predictions: 
esults/step2_baseline/baseline_en_qwen3_asr/predictions.csv
- Written analysis: docs/evaluation_reports.md (§3, §5)

## Reproduce analysis
`ash
python scripts/analyze_errors.py
`

## Next
- After fine-tuning (Step 6), repeat the same failure-case analysis on post-training predictions (Step 7).
- Add qualitative examples (people/place/organization names) in the final report.

# Step 2 — Pick a dataset and evaluate ALM performance (EN/DE)

## Requirement
Pick a dataset as a basis and evaluate the performance of an ALM in EN/DE.

## Status
🟡 Partially done.
- ✅ EN baseline evaluated on WorldSpeech en_us test.
- ⏳ DE evaluation not run yet.

## What was done (EN)
- Selected dataset: WorldSpeech en_us (test split) based on Step 1.
- Evaluated ALM: Qwen/Qwen3-ASR-1.7B (project config name: Qwen/Qwen3-ASR-1.7B-hf).
- Used frozen manifests and identical filters for reproducibility.
- Ran two EN scopes:
  - 1,000-sample frozen subset
  - full filtered pool (2,894 samples)

### EN baseline results (no context / oracle entity context)
Source: 
esults/step2_baseline/baseline_en_qwen3_asr/metrics_summary.json and ..._full/metrics_summary.json.

| Scope | N | WER no ctx | WER +ctx (oracle) | CER no ctx | CER +ctx | Perfect no ctx | Perfect +ctx |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen 1k | 1000 | 12.70% | 12.32% | 8.12% | 7.85% | 222 | 235 |
| Full filtered test pool | 2894 | 13.37% | 13.05% | 8.85% | 8.65% | 623 | 674 |

## Evidence
- Configs: configs/eval_config.yaml, configs/eval_config_full.yaml
- Code: src/evaluate.py, src/dataset.py, src/model.py, src/metrics.py
- Results: 
esults/step2_baseline/baseline_en_qwen3_asr/, 
esults/step2_baseline/baseline_en_qwen3_asr_full/
- Report: docs/evaluation_reports.md

## How to reproduce (EN)
`ash
# smoke test (no manifest overwrite)
python src/evaluate.py --config configs/eval_config.yaml --max-samples 10

# frozen 1k
python src/evaluate.py --config configs/eval_config.yaml

# full filtered pool
python src/evaluate.py --config configs/eval_config_full.yaml
`

## Missing for full Step 2 completion
- Run the same baseline evaluation for **DE** (pick/configure a DE dataset/subset, create frozen manifest, evaluate no-context baseline; optionally entity-context too for consistency).
- Add DE config/results/report section.

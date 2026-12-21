# Audio-03: NER for ASR (WorldSpeech + Qwen3-ASR)

Portfolio exam (Alternative 2) project: evaluate and fine-tune an ASR/ALM with named-entity pre-conditioning.

- **Dataset (baseline):** disco-eth/WorldSpeech (en_us, test) with frozen manifests
- **Model:** Qwen/Qwen3-ASR-1.7B (Hugging Face)
- **NER:** spaCy (en_core_web_trf, fallback en_core_web_sm)
- **Metric:** Lab 6 normalization + jiwer WER/CER
- **Conditions:** no context vs oracle entity-context pre-conditioning

## Start here (portfolio organization)

The project is organized by the 9 required portfolio steps:

- docs/portfolio/README.md — step-by-step index (status + evidence links)
- docs/data_review.md — Step 1 dataset review
- docs/evaluation_reports.md — Steps 2/3/5 baseline + failure-case analysis
- docs/portfolio/step-06-finetuning-preconditioned/README.md — Step 6 fine-tuning (class method + commands)

## Repository layout

```text
configs/                  # evaluation + training configs
data/                     # frozen sample IDs / manifests (no audio committed)
docs/
  data_review.md          # Step 1
  evaluation_reports.md   # subset report (N = 1,000)
  evaluation_report_full_pool.md # main report: full filtered pool (N = 2,894)
  portfolio/              # step-by-step portfolio documentation (Steps 1-9)
notebooks/                # exploration notebooks
results/                  # metrics/predictions/reports + submission PDFs
scripts/                  # scan, analysis, rendering, data prep, fine-tuning scripts
src/                      # dataset/model/metrics/evaluation pipeline
```

## Setup

There are **two dependency sets** because qwen-asr (fine-tuning) pins 	ransformers==4.57.6, while this repo's baseline eval code uses 	ransformers>=5.13.0.

### A) Baseline evaluation env (existing)
`ash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_trf
`

### B) Fine-tuning env (dedicated GPU env/venv recommended)
`ash
python -m pip install -r requirements-train.txt
python -m spacy download en_core_web_trf
`

Install en_core_web_sm as fallback if needed. Do not install 	orch/torchaudio via pip on cluster images that already provide CUDA-matched builds. Do not commit HF tokens.

## Baseline evaluation (Steps 2/5)

Smoke test (no manifest overwrite):

`ash
python src/evaluate.py --config configs/eval_config.yaml --max-samples 10
`

Frozen 1,000-sample evaluation:

`ash
python src/evaluate.py --config configs/eval_config.yaml
`

Full filtered pool (2,894 samples):

`ash
python src/evaluate.py --config configs/eval_config_full.yaml
`

The evaluation is documented in
[`docs/evaluation_report_full_pool.md`](docs/evaluation_report_full_pool.md)
(main report, full filtered pool) and
[`docs/evaluation_reports.md`](docs/evaluation_reports.md)
(frozen subset run and subset-vs-pool comparison).

The evaluator uses the Lab 6 normalizer (lowercase, remove punctuation, and
collapse whitespace) with `jiwer` WER/CER. Main outputs:

`	ext
results/step2_baseline/baseline_en_qwen3_asr/metrics_summary.json
results/step2_baseline/baseline_en_qwen3_asr/predictions.csv
results/step2_baseline/baseline_en_qwen3_asr_full/metrics_summary.json
results/step2_baseline/baseline_en_qwen3_asr_full/predictions.csv
`

## Fine-tuning (Step 6, prepared)

Fine-tuning scripts/config are prepared (class Lab 7 / Qwen3-ASR SFT style, LoRA + entity pre-conditioning). Run in a GPU env:

`ash
python scripts/prepare_train_manifest.py --config configs/train_lora.yaml --dry-run   # sanity check
python scripts/prepare_train_manifest.py --config configs/train_lora.yaml
python scripts/prepare_finetune_data.py --config configs/train_lora.yaml --split train
python scripts/prepare_finetune_data.py --config configs/train_lora.yaml --split dev
python scripts/finetune_qwen3_asr_lora.py --config configs/train_lora.yaml
`

See full smoke-test + evaluation commands in docs/portfolio/step-06-finetuning-preconditioned/README.md.

## Dataset metadata scan

`ash
python scripts/scan_metadata.py --split test --shards 3
`

## Reproducibility notes

- Frozen test IDs: data/sample_ids.json (1k), data/sample_ids_full.json (2,894). Do not use for training.
- --max-samples uses a temporary manifest and does not overwrite frozen IDs.
- “With context” is oracle entity pre-conditioning (entities extracted from reference transcript).

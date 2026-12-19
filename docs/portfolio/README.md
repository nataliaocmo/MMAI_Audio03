# Portfolio Exam – Alternative 2: NER for ASR

This folder organizes the project by the 9 required portfolio steps. It links to the actual artifacts already in the repo (configs, scripts, results, docs) so the project can be followed in order.

## Status overview

| Step | Requirement | Status | Main evidence |
|---|---|---|---|
| 1 | Review existing multilingual datasets for ASR (and TTS), e.g. MLS and VoxPopuli | ✅ Done | `docs/data_review.md` |
| 2 | Pick a dataset as a basis and evaluate the performance of an ALM in EN/DE | 🟡 Partially done (EN done, DE pending) | `configs/eval_config.yaml`, `configs/eval_config_full.yaml`, `results/step2_baseline/baseline_en_qwen3_asr/metrics_summary.json`, `results/step2_baseline/baseline_en_qwen3_asr_full/metrics_summary.json`, `docs/evaluation_reports.md` |
| 3 | Identify failure cases, especially those related to names of people, places and so on | ✅ Done | `scripts/analyze_errors.py`, `results/step2_baseline/error_analysis.json`, `docs/evaluation_reports.md` (§3) |
| 4 | Use spaCy or a similar framework to perform Named Entity Recognition on the text data | ✅ Done (integrated in pipeline) | `src/model.py` (`load_spacy_model`, `extract_entities`), entity columns in `results/step2_baseline/*/predictions.csv` |
| 5 | Evaluate the ALM on the same test data, preconditioned on the extracted entities | ✅ Done (oracle entities from reference) | `src/evaluate.py`, `results/step2_baseline/baseline_en_qwen3_asr/metrics_summary.json` (`without_context` vs `with_context`), `docs/evaluation_reports.md` (§2) |
| 6 | Finetune the model on the dataset with pre-conditioning | 🟡 Prepared (scripts/config ready; training run pending on GPU env) | `configs/train_lora.yaml`, `scripts/prepare_train_manifest.py`, `scripts/prepare_finetune_data.py`, `scripts/finetune_qwen3_asr_lora.py`, `scripts/merge_lora_adapter.py`, `requirements-train.txt` |
| 7 | Analyze the differences in evaluation pre-/post training with and without named entities | ⏳ Pending (after Step 6 run) | To be produced in `results/finetune/...` + report update |
| 8 | Use the second dataset for measuring degradation of the model performance on other data | ⏳ Pending | Dataset choice to document; evaluation to run |
| 9 | Write down your personal learning experience from lecture and practical training (4x) | ⏳ Pending (personal) | `docs/portfolio/step-09-learning-experience/README.md` (template) |

## How to read this project

- **Project overview / quick commands:** `README.md` (repo root)
- **Dataset decision (Step 1):** `docs/data_review.md`
- **Baseline + entity-preconditioned evaluation (Steps 2-5):** `docs/evaluation_reports.md`
- **Fine-tuning plan/scripts (Step 6):** `docs/portfolio/step-06-finetuning-preconditioned/README.md`
- **Frozen evaluation contract (must remain comparable):**
  - 1k test IDs: `data/sample_ids.json`
  - full 2,894 test IDs: `data/sample_ids_full.json`
  - filters: `dnsmos_ovr >= 3.0`, duration 3–15s, non-empty transcript, `en_us` test, seed 42
  - metric: Lab6 normalization + `jiwer` WER/CER (`src/metrics.py`)

## Dependency note

Use two environments because `qwen-asr` pins `transformers==4.57.6`, while the original baseline evaluation path uses `transformers>=5.13.0`:

- **Baseline/evaluation env:** `requirements.txt`
- **Fine-tuning env:** `requirements-train.txt`

## Repository layout (actual)

```text
configs/                  # eval + training configs
data/                     # frozen manifests (IDs only; no audio committed)
docs/                     # reports and portfolio organization
  portfolio/              # this step-by-step index
notebooks/                # exploration notebooks
results/step2_baseline/   # baseline evaluation outputs
scripts/                  # scan / prep / finetune / analysis scripts
src/                      # dataset/model/metrics/evaluate pipeline
```

## Notes
- The baseline “with context” condition is **oracle** (entities extracted from the reference transcript). This is useful for measuring upper-bound context benefit but is optimistic for deployment.
- Step 6 training must **not** use frozen test IDs (`data/sample_ids.json`, `data/sample_ids_full.json`).

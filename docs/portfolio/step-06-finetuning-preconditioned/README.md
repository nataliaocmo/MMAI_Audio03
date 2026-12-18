# Step 6 — Finetune the model with pre-conditioning

## Requirement
Finetune the model on the dataset with pre-conditioning.

## Status
🟡 Prepared / ready to run (not executed in this local shell).

## What was done so far
- Located class fine-tuning material:
  - C:\NATALIA\9\MULTIMODAL AI\LECTURES\lab_07.pdf (Lab 7: Finetuning of Speech Recognition Models)
  - C:\NATALIA\9\MULTIMODAL AI\LECTURES\MM-AI-08 - Finetuning an ALM.pdf
  - Class repo referenced by lab: https://github.com/jwirth-iisys/mmai_07
- Mapped class method (data prep -> LoRA fine-tune -> evaluation) to this project’s Qwen3-ASR + entity-preconditioning setup.
- Implemented training pipeline scripts/config in-repo.

## Class method (summary)
- Build JSONL training manifest with audio/prompt/target text.
- Fine-tune with LoRA/PEFT; mask prompt tokens (labels = -100) and train on target.
- Evaluate fine-tuned model.

## Project adaptation (important)
- Base model: Qwen/Qwen3-ASR-1.7B (same family as baseline).
- Training data source: WorldSpeech en_us train (not test).
- **No test leakage:** train/dev manifests exclude frozen test IDs (data/sample_ids.json, data/sample_ids_full.json).
- Pre-conditioning is preserved:
  - prompt = oracle entity string ("Entity1, Entity2, ...") or empty ("")
  - mixed mode (context_prob=0.5) teaches model both conditions
- Target format (Qwen3-ASR SFT): language English<asr_text>...

## Files created for this step
- configs/train_lora.yaml — training config
- scripts/prepare_train_manifest.py — frozen train/dev manifest builder (metadata scan, no audio decode)
- scripts/prepare_finetune_data.py — builds 16k WAVs + JSONL for Qwen3-ASR fine-tuning
- scripts/finetune_qwen3_asr_lora.py — LoRA fine-tuning script (Qwen3-ASR adapted)
- scripts/merge_lora_adapter.py — merge adapter into standalone HF model for evaluation
- src/model.py (small update) — can evaluate local PEFT adapter dirs
- 
equirements.txt — includes qwen-asr, peft (plus existing deps)

## Run commands (GPU/course env, from repo root)

### 0. Install deps (dedicated fine-tuning env)
Use a separate env/venv from the baseline-eval env (qwen-asr pins 	ransformers==4.57.6).
`ash
python -m pip install -r requirements-train.txt
python -m spacy download en_core_web_trf
`

### 1. Smoke test (recommended first)
`ash
python -m py_compile scripts/prepare_train_manifest.py scripts/prepare_finetune_data.py scripts/finetune_qwen3_asr_lora.py scripts/merge_lora_adapter.py src/model.py
python scripts/prepare_train_manifest.py --config configs/train_lora.yaml --dry-run
`

Create a small smoke config (32 train / 8 dev / 1 epoch):
`ash
python - <<'PY'
import yaml, pathlib
cfg = yaml.safe_load(pathlib.Path('configs/train_lora.yaml').read_text(encoding='utf-8'))
cfg['dataset']['max_train_samples'] = 32
cfg['dataset']['max_dev_samples'] = 8
cfg['dataset']['train_manifest'] = 'data/sample_ids_train_smoke.json'
cfg['dataset']['dev_manifest'] = 'data/sample_ids_dev_smoke.json'
cfg['training']['output_dir'] = 'results/finetune/qwen3_asr_lora_smoke'
cfg['training']['num_train_epochs'] = 1
cfg['training']['per_device_train_batch_size'] = 1
cfg['training']['gradient_accumulation_steps'] = 1
cfg['training']['logging_steps'] = 1
pathlib.Path('configs/train_lora_smoke.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
print('wrote configs/train_lora_smoke.yaml')
PY
`

Run smoke pipeline:
`ash
python scripts/prepare_train_manifest.py --config configs/train_lora_smoke.yaml
python scripts/prepare_finetune_data.py --config configs/train_lora_smoke.yaml --split train --limit 32
python scripts/prepare_finetune_data.py --config configs/train_lora_smoke.yaml --split dev --limit 8
python scripts/finetune_qwen3_asr_lora.py --config configs/train_lora_smoke.yaml
`

Smoke eval (10 frozen test samples, no manifest overwrite):
`ash
python - <<'PY'
import yaml, pathlib
cfg = yaml.safe_load(pathlib.Path('configs/eval_config.yaml').read_text(encoding='utf-8'))
cfg['model']['name'] = 'results/finetune/qwen3_asr_lora_smoke/final'
cfg['output']['output_dir'] = 'results/finetune/qwen3_asr_lora_smoke/eval_smoke_10'
cfg['output']['predictions_csv'] = 'results/finetune/qwen3_asr_lora_smoke/eval_smoke_10/predictions.csv'
cfg['output']['summary_json'] = 'results/finetune/qwen3_asr_lora_smoke/eval_smoke_10/metrics_summary.json'
pathlib.Path('configs/eval_smoke_ft.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
print('wrote configs/eval_smoke_ft.yaml')
PY
python src/evaluate.py --config configs/eval_smoke_ft.yaml --max-samples 10
`

### 2. Real fine-tuning
`ash
python scripts/prepare_train_manifest.py --config configs/train_lora.yaml
python scripts/prepare_finetune_data.py --config configs/train_lora.yaml --split train
python scripts/prepare_finetune_data.py --config configs/train_lora.yaml --split dev
python scripts/finetune_qwen3_asr_lora.py --config configs/train_lora.yaml
`

### 3. Merge adapter + evaluate on frozen test manifests
`ash
python scripts/merge_lora_adapter.py --base_model Qwen/Qwen3-ASR-1.7B --adapter_dir results/finetune/qwen3_asr_lora/final --out_dir results/finetune/qwen3_asr_lora/merged
`

Create fine-tuned eval configs and run:
`ash
python - <<'PY'
import yaml, pathlib
for name, out in [('configs/eval_config.yaml','configs/eval_config_ft.yaml'),
                  ('configs/eval_config_full.yaml','configs/eval_config_full_ft.yaml')]:
    cfg = yaml.safe_load(pathlib.Path(name).read_text(encoding='utf-8'))
    cfg['model']['name'] = 'results/finetune/qwen3_asr_lora/merged'
    base = pathlib.Path(cfg['output']['output_dir'])
    ft = pathlib.Path('results/finetune') / base.name.replace('baseline_en_qwen3_asr', 'finetuned_en_qwen3_asr')
    cfg['output']['output_dir'] = str(ft)
    cfg['output']['predictions_csv'] = str(ft / 'predictions.csv')
    cfg['output']['summary_json'] = str(ft / 'metrics_summary.json')
    pathlib.Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    print('wrote', out)
PY

python src/evaluate.py --config configs/eval_config_ft.yaml
python src/evaluate.py --config configs/eval_config_full_ft.yaml
`

## Expected outputs
- data/sample_ids_train.json, data/sample_ids_dev.json
- data/finetune/en_us/train/train.jsonl, data/finetune/en_us/dev/dev.jsonl
- 
esults/finetune/qwen3_asr_lora/ (checkpoints + inal/)
- 
esults/finetune/qwen3_asr_lora/merged/ (merged model)
- 
esults/finetune/finetuned_en_qwen3_asr*/metrics_summary.json + predictions

## Dependency/conflict note (important)

- qwen-asr currently pins 	ransformers==4.57.6.
- This repo's baseline evaluator (src/model.py) was written for the 	ransformers>=5.13.0 / AutoModelForMultimodalLM path.
- Therefore use **two envs** (recommended):
  - **Fine-tuning env:** 
equirements-train.txt (qwen-asr, 	ransformers==4.57.6, peft, ...)
  - **Baseline eval env:** 
equirements.txt (	ransformers>=5.13.0, ...)
- src/model.py now includes a fallback to load via qwen-asr when AutoModelForMultimodalLM is unavailable, so merged/adaptor evaluation can also work in the fine-tuning env. If anything fails, use the baseline eval env for evaluation and the training env for training.

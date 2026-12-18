#!/usr/bin/env python
"""LoRA fine-tuning for Qwen3-ASR (project-adapted).

Based on the official Qwen3-ASR finetuning script:
  https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/qwen3_asr_sft.py
and adapted to this project's class-style pipeline:
  - JSONL prepared by scripts/prepare_finetune_data.py
  - fields: audio (wav path), text ("language English<asr_text>..."), prompt (entity context or "")
  - optional LoRA via PEFT (like Lab 7 / MM-AI-08 class fine-tuning)

Run (GPU env, from repo root):
  python scripts/finetune_qwen3_asr_lora.py --config configs/train_lora.yaml

Or pass args directly (see --help).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import torch
import yaml
from datasets import load_dataset
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments

REPO_ROOT = Path(__file__).resolve().parents[1]


def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    if not hasattr(model, "thinker") or not hasattr(model.thinker, "forward"):
        raise RuntimeError("Cannot patch forward: model has no .thinker.forward.")
    def forward(self, input_ids=None, attention_mask=None, input_features=None,
                feature_attention_mask=None, labels=None, **kwargs):
        return self.thinker.forward(
            input_ids=input_ids, attention_mask=attention_mask,
            input_features=input_features, feature_attention_mask=feature_attention_mask,
            labels=labels, **kwargs,
        )
    cls.forward = forward
    cls._forward_patched = True


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    if not output_dir or not os.path.isdir(output_dir):
        return None
    best_step, best_path = None, None
    for name in os.listdir(output_dir):
        m = _CKPT_RE.match(name)
        if not m:
            continue
        step = int(m.group(1))
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and (best_step is None or step > best_step):
            best_step, best_path = step, path
    return best_path


def load_audio(path: str, sr: int = 16000):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


def build_prefix_messages(prompt: str, audio_array):
    # prompt = entity context (system message). Empty means no context.
    return [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": audio_array}]},
    ]


def make_preprocess_fn_prefix_only(processor):
    def _preprocess(ex: Dict[str, Any]) -> Dict[str, Any]:
        prompt = ex.get("prompt", "") or ""
        prefix_msgs = build_prefix_messages(prompt, None)
        prefix_text = processor.apply_chat_template(
            [prefix_msgs], add_generation_prompt=True, tokenize=False
        )[0]
        return {
            "prompt": prompt,
            "audio": ex["audio"],
            "target": ex["text"],
            "prefix_text": prefix_text,
        }
    return _preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
        audios = [load_audio(p, sr=self.sampling_rate) for p in audio_paths]

        full_inputs = self.processor(text=full_texts, audio=audios, return_tensors="pt",
                                    padding=True, truncation=False)
        prefix_inputs = self.processor(text=prefix_texts, audio=audios, return_tensors="pt",
                                       padding=True, truncation=False)

        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        for i, pl in enumerate(prefix_lens):
            labels[i, :pl] = -100
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        full_inputs["labels"] = labels
        return full_inputs


class CastFloatInputsTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=model_dtype)
        return inputs


def copy_required_hf_files_for_qwen_asr(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    for fn in [
        "config.json", "generation_config.json", "preprocessor_config.json",
        "processor_config.json", "tokenizer_config.json", "tokenizer.json",
        "special_tokens_map.json", "chat_template.json", "merges.txt", "vocab.json",
    ]:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, fn))


class MakeEveryCheckpointInferableCallback(TrainerCallback):
    def __init__(self, base_model_path: str):
        self.base_model_path = base_model_path

    def on_save(self, args: TrainingArguments, state, control, **kwargs):
        if args.process_index != 0:
            return control
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            ckpt_dir = kwargs.get("checkpoint", ckpt_dir)
        copy_required_hf_files_for_qwen_asr(self.base_model_path, ckpt_dir)
        return control


def _make_inputs_require_grad(module, input, output):
    """Keep embeddings in the autograd graph for PEFT + gradient checkpointing."""
    if hasattr(output, "requires_grad_"):
        output.requires_grad_(True)


def apply_lora(model, lora_cfg: dict):
    from peft import LoraConfig, get_peft_model

    use_gradient_checkpointing = bool(lora_cfg.get("gradient_checkpointing", False))
    config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=lora_cfg.get("bias", "none"),
        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
    )
    model = get_peft_model(model, config)

    if use_gradient_checkpointing:
        # With reentrant checkpointing, no input requires grad => loss loses grad_fn.
        # Enable input grads so LoRA + gradient checkpointing works correctly.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        elif hasattr(model, "model") and hasattr(model.model, "enable_input_require_grads"):
            model.model.enable_input_require_grads()
        else:
            try:
                embeddings = model.get_input_embeddings()
                embeddings.register_forward_hook(_make_inputs_require_grad)
            except Exception as exc:
                print(f"Warning: could not enable input grads for checkpointing: {exc}")

    model.print_trainable_parameters()
    return model


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR LoRA Finetuning (project)")
    p.add_argument("--config", default="configs/train_lora.yaml")
    p.add_argument("--model_path", default=None)
    p.add_argument("--train_file", default=None)
    p.add_argument("--eval_file", default=None)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--resume_from", default="")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--no_lora", action="store_true")
    p.add_argument(
        "--no_gradient_checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (useful if LoRA checkpointing causes grad errors or for small smoke tests).",
    )
    return p.parse_args()


def main():
    cli = parse_args()
    cfg = yaml.safe_load((REPO_ROOT / cli.config).read_text(encoding="utf-8")) if cli.config else {}

    model_path = cli.model_path or cfg.get("model", {}).get("name", "Qwen/Qwen3-ASR-1.7B")
    dataset_cfg = cfg.get("dataset", {})
    split_name = dataset_cfg.get("subset", "en_us")
    train_file = cli.train_file or str(REPO_ROOT / "data" / "finetune" / split_name / "train" / "train.jsonl")
    eval_file = cli.eval_file or str(REPO_ROOT / "data" / "finetune" / split_name / "dev" / "dev.jsonl")
    if not os.path.exists(eval_file):
        eval_file = ""
    out_dir = cli.output_dir or str(REPO_ROOT / cfg.get("training", {}).get("output_dir", "results/finetune/qwen3_asr_lora"))
    sr = int(cfg.get("audio", {}).get("sr", 16000))

    if not os.path.exists(train_file):
        raise FileNotFoundError(
            f"Train JSONL not found: {train_file}. Run scripts/prepare_finetune_data.py first."
        )

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    asr_wrapper = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map=None,
    )
    model = asr_wrapper.model
    processor = asr_wrapper.processor

    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.config.use_cache = False

    lora_cfg = cfg.get("lora", {})
    use_lora = bool(lora_cfg.get("enabled", True)) and not cli.no_lora
    if use_lora:
        model = apply_lora(model, {**lora_cfg, **cfg.get("training", {})})
    else:
        print("LoRA disabled: full-parameter fine-tuning.")

    raw_ds = load_dataset("json", data_files={"train": train_file, **({"validation": eval_file} if eval_file else {})})
    ds = raw_ds.map(make_preprocess_fn_prefix_only(processor), num_proc=1)
    keep = {"prompt", "audio", "target", "prefix_text"}
    for split in ds.keys():
        drop = [c for c in ds[split].column_names if c not in keep]
        if drop:
            ds[split] = ds[split].remove_columns(drop)

    collator = DataCollatorForQwen3ASRFinetuning(processor=processor, sampling_rate=sr)
    t = dict(cfg.get("training", {}))
    if cli.no_gradient_checkpointing:
        t["gradient_checkpointing"] = False
    use_gradient_checkpointing = bool(t.get("gradient_checkpointing", True))
    training_args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=int(t.get("per_device_train_batch_size", 2)),
        per_device_eval_batch_size=int(t.get("per_device_eval_batch_size", 2)),
        gradient_accumulation_steps=int(t.get("gradient_accumulation_steps", 8)),
        learning_rate=float(t.get("learning_rate", 2e-4)),
        num_train_epochs=float(t.get("num_train_epochs", 2)),
        warmup_ratio=float(t.get("warmup_ratio", 0.1)),
        lr_scheduler_type=t.get("lr_scheduler_type", "linear"),
        logging_steps=int(t.get("logging_steps", 10)),
        save_strategy=t.get("save_strategy", "epoch"),
        eval_strategy=t.get("evaluation_strategy", "epoch") if eval_file else "no",
        save_total_limit=int(t.get("save_total_limit", 2)),
        save_safetensors=True,
        bf16=bool(t.get("bf16", use_bf16)) and use_bf16,
        fp16=bool(t.get("fp16", False)) and not use_bf16,
        gradient_checkpointing=use_gradient_checkpointing,
        **(
            {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
            if use_gradient_checkpointing
            else {}
        ),
        dataloader_num_workers=int(t.get("dataloader_num_workers", 2)),
        remove_unused_columns=False,
        report_to=t.get("report_to", []),
        ddp_find_unused_parameters=False,
    )

    trainer = CastFloatInputsTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        data_collator=collator,
        processing_class=processor.tokenizer,
        callbacks=[MakeEveryCheckpointInferableCallback(base_model_path=model_path)],
    )

    resume_from = (cli.resume_from or "").strip()
    if not resume_from and cli.resume == 1:
        resume_from = find_latest_checkpoint(out_dir) or ""
    trainer.train(resume_from_checkpoint=resume_from or None)

    # Save final adapter/model + processor
    final_dir = os.path.join(out_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)
    copy_required_hf_files_for_qwen_asr(model_path, final_dir)
    print(f"Saved final model to {final_dir}")


if __name__ == "__main__":
    main()
